"""Does the network matter, or only its inputs? A tabular ablation on real data.

Logistic regression and gradient boosting are trained per cell on exactly what
AfriFlood-Net sees for a basin:

- the same training issue days (the same random 1/stride sample, seed 0);
- the same Sentinel-1 labels, on observed cells only;
- the same issue-time inputs, with the seasonal channels left out as in the
  served nets, plus a 5x5 neighbourhood mean of the last 3 days of rain (a
  pixel model has no convolution to see its surroundings);
- with ``history``, the same six history channels, the climatology of a
  training sample leaving its own year out.

Each is fitted with and without history. All forecasts are scored on the
development test period (every 3rd issue day, as in the model card), on the
same observed cells, with a paired block bootstrap of AfriFlood-Net minus each
tabular model. The frozen 2026 blind year is never used here.

One classifier is fitted per lead; probabilities are then made non-decreasing
across leads, as the network's hazard head guarantees by construction.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from afriflood.datasets.cube import (
    HORIZONS,
    FloodCube,
    build_inputs,
    channel_slices,
    window_labels,
)
from afriflood.service.audit import paired_bootstrap
from afriflood.service.baselines import Baselines, history_channels
from afriflood.service.model import ForecastModel, _scores, split_days
from afriflood.service.store import Basin

K = len(HORIZONS)
BLOCK = 30  # days per bootstrap block, as in the audit and the blind test


def features(cube: FloodCube, day: int, clim_month: np.ndarray | None) -> np.ndarray:
    """``(H*W, F)`` per-cell features known at issue time."""
    from scipy.ndimage import uniform_filter

    s = channel_slices()
    x = build_inputs(cube, 0, day)
    keep = np.ones(len(x), bool)
    keep[s["season"]] = False  # the served nets do not read the season either
    ctx = uniform_filter(x[s["rain_past"]][-3:], size=(1, 5, 5))
    parts = [x[keep], ctx]
    if clim_month is not None:
        parts.append(history_channels(cube, day, clim_month))
    f = np.concatenate(parts)
    return f.reshape(f.shape[0], -1).T


def _make(kind: str, seed: int):
    if kind == "gbdt":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.06,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=seed,
        )
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))


class Tabular:
    """Per-lead pixel classifiers on :func:`features`."""

    def __init__(self, kind: str, history: bool, seed: int = 0):
        self.kind, self.history, self.seed = kind, history, seed
        self.name = f"{kind}{'+history' if history else ''}"

    def fit(self, X: np.ndarray, Y: np.ndarray, M: np.ndarray) -> Tabular:
        self.models: list = []
        for k in range(K):
            sel = M[:, k]
            y = Y[sel, k]
            if y.size == 0 or y.min() == y.max():  # one class: a constant forecast
                self.models.append(float(y.mean()) if y.size else 0.0)
            else:
                self.models.append(_make(self.kind, self.seed).fit(X[sel], y))
        return self

    def predict(self, f: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        p = np.stack(
            [
                np.full(len(f), m) if isinstance(m, float) else m.predict_proba(f)[:, 1]
                for m in self.models
            ]
        )
        p = np.maximum.accumulate(p, axis=0)  # monotone in lead, like the hazard head
        return p.reshape(K, *shape)


def _training_rows(
    cube: FloodCube,
    basin: Basin,
    days: list[int],
    loo: dict[int, np.ndarray],
    max_rows: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sampled observed cells: features with history (the last 6 columns),
    labels and observation masks per lead."""
    rng = np.random.default_rng(seed)
    per_day = max(1, max_rows // max(len(days), 1))
    Xs, Ys, Ms = [], [], []
    for d in days:
        dt = basin.date_of(d)
        f = features(cube, d, loo[dt.year][dt.month - 1])
        lab = window_labels(cube, 0, d)
        y = lab["y_obs"].reshape(K, -1).T > 0
        m = lab["m_obs"].reshape(K, -1).T > 0
        cand = np.flatnonzero(m.any(1))
        if cand.size == 0:
            continue
        pick = rng.choice(cand, min(per_day, cand.size), replace=False)
        Xs.append(f[pick])
        Ys.append(y[pick])
        Ms.append(m[pick])
    if not Xs:
        raise ValueError(f"{basin.id}: no observed cell on any training day")
    return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ms)


def ablation_basin(
    basin: Basin,
    model_dir: Path,
    stride: int = 4,
    max_rows: int = 600_000,
    n_boot: int = 200,
    log=print,
) -> dict:
    """Fit the four tabular variants, score them with AfriFlood-Net and the two
    references on the development test period, write ``ablation.json``."""
    t0 = time.time()
    model = ForecastModel.load(model_dir / "model.pt")
    cube = basin.cube(model.sensor)
    per = split_days(basin)
    rng = np.random.default_rng(0)  # the same day sample as train_basin
    tr = [int(d) for d in per["train"] if rng.random() < 1 / stride]
    ref = Baselines.fit(cube, per["train"], [basin.date_of(d) for d in per["train"]])
    clim = ref.climatology()
    loo = {y: ref.climatology(exclude_year=y) for y in ref.pos}
    log(f"  {basin.id}: building {len(tr)} training days…")
    X, Y, M = _training_rows(cube, basin, tr, loo, max_rows, seed=0)
    n_hist = history_channels(cube, tr[0], clim[0]).shape[0]
    log(f"  {len(X):,} cells, {int(Y[M].sum()):,} observed flood windows")
    variants = []
    for kind in ("logistic", "gbdt"):
        for hist in (False, True):
            v = Tabular(kind, hist)
            cols = slice(None) if hist else slice(0, X.shape[1] - n_hist)
            t = time.time()
            v.fit(X[:, cols], Y, M)
            log(f"  fitted {v.name} in {time.time() - t:.0f}s")
            variants.append(v)
    del X, Y, M

    days = per["test"][::3]
    names = ["model", "climatology", "persistence"] + [v.name for v in variants]
    ps = {n: [[] for _ in range(K)] for n in names}
    ys = [[] for _ in range(K)]
    blocks = [[] for _ in range(K)]
    H, W = cube.shape
    for d in days:
        d = int(d)
        month = basin.date_of(d).month - 1
        fc = {"model": model.predict(basin, d)["mean"]}
        fc |= ref.predict(cube, d, month)
        f_hist = features(cube, d, clim[month])
        f_none = f_hist[:, : f_hist.shape[1] - n_hist]
        for v in variants:
            fc[v.name] = v.predict(f_hist if v.history else f_none, (H, W))
        lab = window_labels(cube, 0, d)
        for k in range(K):
            m = lab["m_obs"][k] > 0
            ys[k].append(lab["y_obs"][k][m])
            blocks[k].append(np.full(int(m.sum()), d // BLOCK))
            for n in names:
                ps[n][k].append(fc[n][k][m])
    out: dict = {
        "basin": basin.id,
        "period": [
            basin.date_of(int(days[0])).isoformat(),
            basin.date_of(int(days[-1])).isoformat(),
        ],
        "issue_days": int(len(days)),
        "train_days": len(tr),
        "note": "Development test period; the 2026 blind year is not used.",
        "horizons": {},
    }
    for k, h in enumerate(HORIZONS):
        y = np.concatenate(ys[k]).astype(np.float64)
        if y.sum() == 0:
            continue
        preds = {n: np.concatenate(ps[n][k]).astype(np.float64) for n in names}
        boot = paired_bootstrap(
            {"model": preds["model"]} | {v.name: preds[v.name] for v in variants},
            y,
            np.concatenate(blocks[k]),
            n_boot=n_boot,
        )
        out["horizons"][f"{h}d"] = {
            "n": int(len(y)),
            "positives": int(y.sum()),
            "base_rate": float(y.mean()),
            "scores": {n: _scores(preds[n], y) for n in names},
            "bootstrap": boot,
        }
        log(
            f"  {h}d PR-AUC: "
            + ", ".join(f"{n} {_scores(preds[n], y)['pr_auc']:.3f}" for n in names)
        )
    out["seconds"] = round(time.time() - t0, 1)
    out["computed_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    (model_dir / "ablation.json").write_text(json.dumps(out, indent=2))
    return out


class TabularForecaster:
    """A fitted GBDT+history model served like :class:`ForecastModel`.

    It reads the training-period climatology for its history inputs, as the
    network does. ``lower`` and ``upper`` equal ``mean``: one model, no ensemble.
    Saved with joblib so the blind test can fingerprint the file."""

    def __init__(self, tab: Tabular, clim: np.ndarray, sensor: str = "s1"):
        self.tab, self.clim, self.sensor = tab, clim, sensor

    def predict(
        self, basin: Basin, day: int, cube: FloodCube | None = None
    ) -> dict[str, np.ndarray]:
        cube = basin.cube(self.sensor) if cube is None else cube
        f = features(cube, day, self.clim[basin.date_of(day).month - 1])
        p = self.tab.predict(f, cube.shape).astype(np.float32)
        return {"mean": p, "lower": p, "upper": p}

    def save(self, path: Path) -> None:
        import joblib

        tmp = path.with_name(f".{path.name}.tmp")
        joblib.dump(self, tmp)
        tmp.replace(path)

    @staticmethod
    def load(path: Path) -> TabularForecaster:
        import joblib

        return joblib.load(path)


def train_gbdt(
    basin: Basin,
    model_dir: Path,
    stride: int = 4,
    max_rows: int = 600_000,
    log=print,
) -> Path:
    """Fit GBDT+history exactly as in :func:`ablation_basin` and save it as
    ``gbdt.joblib`` next to the network, ready to be frozen."""
    t0 = time.time()
    sensor = json.loads((model_dir / "card.json").read_text())["sensor"]
    cube = basin.cube(sensor)
    per = split_days(basin)
    rng = np.random.default_rng(0)  # the same day sample as train_basin
    tr = [int(d) for d in per["train"] if rng.random() < 1 / stride]
    ref = Baselines.fit(cube, per["train"], [basin.date_of(d) for d in per["train"]])
    loo = {y: ref.climatology(exclude_year=y) for y in ref.pos}
    log(f"  {basin.id}: building {len(tr)} training days…")
    X, Y, M = _training_rows(cube, basin, tr, loo, max_rows, seed=0)
    tab = Tabular("gbdt", True).fit(X, Y, M)
    out = model_dir / "gbdt.joblib"
    TabularForecaster(tab, ref.climatology(), sensor).save(out)
    log(f"  {basin.id}: {len(X):,} cells, saved {out} ({time.time() - t0:.0f}s)")
    return out
