"""Selective prediction: can a forecast tell when not to trust itself?

Post-hoc analysis of the frozen 2026 models (no model is refitted). For every
observed cell-window at the 3-day lead it records the forecast, its squared
error and five reliability signals known at issue time:

- ``entropy``: binary entropy of the calibrated probability (total uncertainty);
- ``mi``: mutual information between the seeds' raw probabilities (their
  disagreement, i.e. epistemic uncertainty);
- ``age``: days since the cell's last Sentinel-1 image (30 if none);
- ``rain_miss``: share of the last 7 days with no rain estimate at the cell;
- ``rain_pct``: rank of the basin's 30-day rain among the training days
  (how unusual the weather is).

A depth-3 decision tree fitted on the years before 2026 (2023-10 to 2025-12,
never used to fit the models) maps the signals to the expected error; on 2026
the cells are kept in order of that expected error and the risk-coverage curve
is compared with single-signal rankings. Idea from SHRUG-FM
(Gonzalez-Calabuig et al., CVPR Workshops 2026).

    python scripts/selective.py collect --basin benoue
    python scripts/selective.py analyse --out docs/results_selective_2026
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

H3 = 1  # index of the 3-day lead in HORIZONS
RUNS = Path("runs/selective")
MANIFESTS = ["docs/blind_test_2026_ext.json", "docs/blind_test_2026_ems.json"]
SIGNALS = ["entropy", "mi", "age", "rain_miss", "rain_pct"]
FIT_STRIDE = 3  # every third issue day of the pre-2026 period


def _entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def collect(basin_id: str, store_args) -> None:
    import torch

    from afriflood.datasets.cube import build_inputs, window_labels
    from afriflood.datasets.real import build_real_cube
    from afriflood.service.baselines import _last, history_channels
    from afriflood.service.blind import CubeBasin, combined_raw, eligible_days
    from afriflood.service.calibrate import apply_calibration
    from afriflood.service.model import ForecastModel

    manifest = next(
        m
        for m in (json.loads(Path(f).read_text()) for f in MANIFESTS)
        if basin_id in m["basins"]
    )
    entry, year = manifest["basins"][basin_id], int(manifest["year"])
    raw = combined_raw(
        Path("data/raw/ee") / basin_id, Path("data/raw/ee_2026") / basin_id, year
    )
    lab = entry["labels"]
    cube = build_real_cube(
        raw,
        sensor=entry["sensor"],
        min_obs_frac=lab["min_obs_frac"],
        min_excess=lab["min_excess"],
        hand_max=lab["hand_max"],
        unreliable_months=tuple(lab["unreliable_months"] or ()),
        region_name=basin_id,
    )
    basin = CubeBasin(basin_id, cube, raw["start"])
    mdir = Path("models") / basin_id
    card = json.loads((mdir / "card.json").read_text())
    model = ForecastModel.load(mdir / "model.pt")

    def idx(s: str) -> int:
        return (date.fromisoformat(s) - raw["start"]).days

    # basin-mean 30-day rain, ranked against the training days
    rain = cube.rain_obs[0]
    daily = np.nanmean(rain.reshape(rain.shape[0], -1), axis=1)
    r30 = np.convolve(np.nan_to_num(daily), np.ones(30), "full")[: len(daily)]
    tr = np.arange(
        max(idx(card["train_period"][0]), 30), idx(card["train_period"][1]) + 1
    )
    ref = np.sort(r30[tr])

    eval_days = eligible_days(raw, cube, entry["sensor"], year)
    t0, t1 = idx(card["test_period"][0]), idx(card["test_period"][1])
    fit_days = np.arange(t0, t1 + 1, FIT_STRIDE)
    rec = torch.from_numpy(np.asarray(cube.receiver[0], np.int64))[None]
    out = {}
    for split, days in (("fit", fit_days), ("eval", eval_days)):
        rows = {k: [] for k in ["p", "y", *SIGNALS, "day"]}
        for d in days:
            d = int(d)
            lbl = window_labels(cube, 0, d)
            m = lbl["m_obs"][H3] > 0
            if not m.any():
                continue
            x = build_inputs(cube, 0, d)
            if model.clim is not None:
                mo = basin.date_of(d).month - 1
                x = np.concatenate([x, history_channels(cube, d, model.clim[mo])])
            x = torch.from_numpy(x)[None]
            with torch.no_grad():
                ps = np.stack(
                    [torch.sigmoid(net(x, rec) / t)[0].numpy() for net, t in model.nets]
                )
            mean = (
                apply_calibration(model.calib, ps)["mean"]
                if model.calib is not None
                else ps.mean(0)
            )
            raw3 = ps[:, H3]
            mi = _entropy(raw3.mean(0)) - _entropy(raw3).mean(0)
            _, age = _last(cube, d)
            miss = np.isnan(rain[d - 6 : d + 1]).mean(0)
            n = int(m.sum())
            rows["p"].append(mean[H3][m])
            rows["y"].append(lbl["y_obs"][H3][m])
            rows["entropy"].append(_entropy(mean[H3][m]))
            rows["mi"].append(mi[m])
            rows["age"].append(age[m])
            rows["rain_miss"].append(miss[m])
            rows["rain_pct"].append(np.full(n, np.searchsorted(ref, r30[d]) / len(ref)))
            rows["day"].append(np.full(n, d, np.int32))
        for k, v in rows.items():
            out[f"{split}_{k}"] = np.concatenate(v).astype(
                np.int32 if k == "day" else np.float32
            )
        print(
            f"{basin_id} {split}: {len(days)} days, {len(out[f'{split}_y'])} cell-windows",
            flush=True,
        )
    RUNS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUNS / f"{basin_id}.npz", **out)


def risk_coverage(loss: np.ndarray, score: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Mean loss of the kept cells when the lowest-``score`` share is kept."""
    order = np.argsort(score, kind="stable")
    cum = np.cumsum(loss[order]) / np.arange(1, len(loss) + 1)
    return cum[np.maximum((grid * len(loss)).astype(int) - 1, 0)]


def analyse(out: Path, seed: int = 0) -> None:
    from sklearn.tree import DecisionTreeRegressor, export_text

    data = {f.stem: dict(np.load(f)) for f in sorted(RUNS.glob("*.npz"))}
    rng = np.random.default_rng(seed)
    # fit: pooled pre-2026 cells, each basin weighted equally
    Xs, ys, ws = [], [], []
    for d in data.values():
        n = len(d["fit_y"])
        take = rng.choice(n, min(n, 200_000), replace=False)
        Xs.append(np.stack([d[f"fit_{s}"][take] for s in SIGNALS], 1))
        ys.append((d["fit_p"][take] - d["fit_y"][take]) ** 2)
        ws.append(np.full(len(take), 1 / len(take)))
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=2000, random_state=seed)
    tree.fit(np.concatenate(Xs), np.concatenate(ys), sample_weight=np.concatenate(ws))
    rules = export_text(tree, feature_names=SIGNALS, decimals=3)

    grid = np.linspace(0.02, 1.0, 50)
    rankers = ["random", "entropy", "mi", "age", "tree", "oracle"]
    res = {"signals": SIGNALS, "tree": rules, "grid": grid.tolist(), "basins": {}}
    pooled = {r: [] for r in rankers}
    for b, d in data.items():
        X = np.stack([d[f"eval_{s}"] for s in SIGNALS], 1)
        loss = (d["eval_p"] - d["eval_y"]) ** 2
        scores = {
            "random": rng.random(len(loss)),
            "entropy": d["eval_entropy"],
            "mi": d["eval_mi"],
            "age": d["eval_age"] + 1e-3 * d["eval_entropy"],  # ties broken by entropy
            "tree": tree.predict(X) + 1e-3 * d["eval_entropy"],  # ties by entropy
            "oracle": loss,
        }
        curves = {r: risk_coverage(loss, s, grid) for r, s in scores.items()}
        res["basins"][b] = {
            "n": int(len(loss)),
            "positives": int(d["eval_y"].sum()),
            "risk_full": float(loss.mean()),
            **{
                r: {
                    "aurc": float(np.trapezoid(c, grid) / (grid[-1] - grid[0])),
                    "risk@0.5": float(c[np.argmin(abs(grid - 0.5))]),
                    "risk@0.8": float(c[np.argmin(abs(grid - 0.8))]),
                    "curve": c.tolist(),
                }
                for r, c in curves.items()
            },
        }
        for r in rankers:  # basin-normalised curve: risk / full-coverage risk
            pooled[r].append(curves[r] / loss.mean())
    res["mean_relative_curve"] = {r: np.mean(v, 0).tolist() for r, v in pooled.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(rules)
    print(f"{'basin':15s} {'n':>8s} " + " ".join(f"{r:>8s}" for r in rankers))
    for b, r in res["basins"].items():
        rel = [r[k]["risk@0.8"] / r["risk_full"] for k in rankers]
        print(f"{b:15s} {r['n']:8d} " + " ".join(f"{v:8.3f}" for v in rel))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--basin", required=True)
    a = sub.add_parser("analyse")
    a.add_argument("--out", default="docs/results_selective_2026")
    args = ap.parse_args()
    if args.cmd == "collect":
        collect(args.basin, args)
    else:
        analyse(Path(args.out))


if __name__ == "__main__":
    main()
