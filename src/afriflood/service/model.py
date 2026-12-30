"""Train, save, load and run a per-basin forecast model for the web app.

The model is AfriFlood-Net trained with observation-aware (masked) loss on one
sensor's labels (Sentinel-1 by default), with a chronological split:
first 70% of issue days train, next 10% validate (early stopping, temperature),
last 20% test. Several seeds form an ensemble whose spread is reported as the
interval, labelled ``experimental`` (no coverage validation yet).

By default the nets also read each cell's history: its last satellite image in
the past 30 days (flooded / dry, and how old) and its flood climatology for the
issue month, from the training years. Without them the model lost to both
simple references (climatology, persistence) on every real basin.

No issue-time rainfall forecast archive is wired in yet, so the model forecasts
from past rainfall, terrain and that history only: on historical dates this is
a *hindcast*, never an official warning.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from afriflood import __version__, metrics
from afriflood.datasets.cube import (
    HORIZONS,
    MAX_LEAD,
    FloodCube,
    FloodTileDataset,
    build_inputs,
    window_labels,
)
from afriflood.models.hazard import AfriFloodNet
from afriflood.service.baselines import N_HISTORY, Baselines, history_channels
from afriflood.service.calibrate import apply_calibration, calibrate_model
from afriflood.service.store import Basin
from afriflood.training import TrainConfig, Trainer


@dataclass
class ModelCard:
    basin: str
    sensor: str
    seeds: list[int]
    epochs: int
    train_period: list[str]
    val_period: list[str]
    test_period: list[str]
    test_metrics: dict
    temperatures: list[float]
    trained_at: str
    train_seconds: float
    library_version: str
    history_inputs: bool = True
    calibration: str | None = None
    note: str = (
        "Hindcast on historical dates from past rainfall, terrain, the last "
        "satellite image and each cell's flood climatology; scored against "
        "observed (masked) labels of one sensor. Research output, not an "
        "official warning."
    )


# Off by default: fitted on the single validation year it did not carry over to
# the test years (Lower Shire 1-day Brier skill 0.375 -> 0.298, Bénoué
# over-corrected); see README "Is the uncertainty honest?".
CALIBRATION = (
    "isotonic map fitted on the validation period; range = 95% block-bootstrap "
    "band of that map, widened by the ensemble spread"
)


def split_days(basin: Basin) -> dict[str, np.ndarray]:
    """Chronological 70/10/20 split of issue days with MAX_LEAD gaps."""
    days = basin.cube().valid_issue_days()
    n = len(days)
    a, b = days[int(0.7 * n)], days[int(0.8 * n)]
    return {
        "train": days[days < a - MAX_LEAD],
        "val": days[(days >= a) & (days < b - MAX_LEAD)],
        "test": days[days >= b],
    }


def _span(basin: Basin, d: np.ndarray) -> list[str]:
    return [basin.date_of(d[0]).isoformat(), basin.date_of(d[-1]).isoformat()]


def train_basin(
    basin: Basin,
    out_dir: Path,
    sensor: str = "s1",
    seeds: tuple[int, ...] = (0,),
    epochs: int = 5,
    stride: int = 4,
    history: bool = True,
    calibrate: bool = False,
    log=print,
) -> ModelCard:
    """Train the ensemble for one basin and write ``model.pt`` + ``card.json``.

    ``history`` adds the per-cell last observed state and flood climatology as
    inputs (:func:`~afriflood.service.baselines.history_channels`); the
    climatology a training sample sees leaves its own year out.
    """
    t0 = time.time()
    cube = basin.cube(sensor)
    per = split_days(basin)
    # a random 1/stride of the days: a fixed stride aliases with the satellite
    # revisit (Sentinel-1: 12 days) and would never show some lead times a pass
    rng = np.random.default_rng(0)
    tr = [(0, int(d)) for d in per["train"] if rng.random() < 1 / stride]
    va = [(0, int(d)) for d in per["val"] if rng.random() < 1 / stride]
    ref = Baselines.fit(cube, per["train"], [basin.date_of(d) for d in per["train"]])
    clim = ref.climatology() if history else None
    if history:
        loo = {y: ref.climatology(exclude_year=y) for y in ref.pos}
        train_ds = HistoryDataset(cube, tr, basin, loo, clim)
        val_ds = HistoryDataset(cube, va, basin, {}, clim)
    else:
        train_ds, val_ds = FloodTileDataset(cube, tr), FloodTileDataset(cube, va)
    states, temps = [], []
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{sensor}-e{epochs}-k{stride}-h{int(history)}"
    for seed in seeds:
        # each finished member is checkpointed: an interrupted run resumes here
        ck = out_dir / f".member-{tag}-s{seed}.pt"
        if ck.exists():
            saved = torch.load(ck, map_location="cpu", weights_only=True)
            states.append(saved["state"])
            temps.append(float(saved["temperature"]))
            log(f"  seed {seed}: resumed from checkpoint")
            continue
        torch.manual_seed(seed)
        net = AfriFloodNet(history_channels=N_HISTORY if history else 0)
        cfg = TrainConfig(epochs=epochs, seed=seed, label_policy="observed", patience=2)
        t = Trainer(net, cfg).fit(train_ds, val_ds, log=log)
        states.append({k: v.cpu() for k, v in t.model.state_dict().items()})
        temps.append(float(t.temperature))
        torch.save({"state": states[-1], "temperature": temps[-1]}, ck)
        log(f"  seed {seed}: temperature {t.temperature:.3f}")
    model = ForecastModel(states, temps, sensor=sensor, clim=clim)
    if calibrate:
        log("  recalibrating on the validation period…")
        calibrate_model(model, basin, per["val"])
    test_metrics = evaluate(model, basin, per["test"][::3], ref=ref)
    card = ModelCard(
        basin=basin.id,
        sensor=sensor,
        seeds=list(seeds),
        epochs=epochs,
        train_period=_span(basin, per["train"]),
        val_period=_span(basin, per["val"]),
        test_period=_span(basin, per["test"]),
        test_metrics=test_metrics,
        temperatures=temps,
        trained_at=datetime.now(UTC).isoformat(timespec="seconds"),
        train_seconds=round(time.time() - t0, 1),
        library_version=__version__,
        history_inputs=history,
        calibration=CALIBRATION if calibrate else None,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / "model.pt")
    (out_dir / "card.json").write_text(json.dumps(asdict(card), indent=2))
    for ck in out_dir.glob(".member-*.pt"):  # the ensemble file now holds them all
        ck.unlink()
    return card


def _scores(p: np.ndarray, y: np.ndarray) -> dict:
    base = float(y.mean())
    bs = metrics.brier(p, y)
    return {
        "pr_auc": float(metrics.average_precision(p, y)),
        "roc_auc": float(metrics.roc_auc(p, y)),
        "brier": float(bs),
        "brier_skill_vs_base_rate": float(1 - bs / (base * (1 - base))),
    }


def evaluate(
    model: ForecastModel,
    basin: Basin,
    days: np.ndarray,
    train_days: np.ndarray | None = None,
    ref: Baselines | None = None,
) -> dict:
    """Scores per horizon on observed labels, for the model and, when
    ``train_days`` (or a fitted ``ref``) are given, for climatology and
    persistence fitted on the training days.

    Every forecast is scored on exactly the same observed cells.
    """
    cube = basin.cube(model.sensor)
    month = lambda d: basin.date_of(int(d)).month - 1  # noqa: E731
    if ref is None and train_days is not None and len(train_days):
        ref = Baselines.fit(cube, train_days, [basin.date_of(d) for d in train_days])
    names = ["model"] + ([] if ref is None else ["climatology", "persistence"])
    ps = {n: [[] for _ in HORIZONS] for n in names}
    ys = [[] for _ in HORIZONS]
    for d in days:
        fc = {"model": model.predict(basin, int(d))["mean"]}
        if ref is not None:
            fc |= ref.predict(cube, int(d), month(d))
        lab = window_labels(cube, 0, int(d))
        for k in range(len(HORIZONS)):
            m = lab["m_obs"][k] > 0
            ys[k].append(lab["y_obs"][k][m])
            for n in names:
                ps[n][k].append(fc[n][k][m])
    out = {}
    for k, h in enumerate(HORIZONS):
        y = np.concatenate(ys[k])
        if len(y) == 0 or y.sum() == 0:
            out[f"{h}d"] = {"n": int(len(y)), "positives": int(y.sum())}
            continue
        p = np.concatenate(ps["model"][k])
        row = {
            "n": int(len(y)),
            "positives": int(y.sum()),
            "base_rate": float(y.mean()),
        }
        row |= _scores(p, y)
        if ref is not None:
            row["baselines"] = {
                n: _scores(np.concatenate(ps[n][k]), y)
                for n in ("climatology", "persistence")
            }
            bc = row["baselines"]["climatology"]["brier"]
            row["brier_skill_vs_climatology"] = float(1 - row["brier"] / bc)
        out[f"{h}d"] = row
    return out


def recalibrate(basin: Basin, model_dir: Path, log=print) -> dict:
    """Fit the validation-period calibration of a trained model, save it, rescore."""
    model = ForecastModel.load(model_dir / "model.pt")
    t0 = time.time()
    calibrate_model(model, basin, split_days(basin)["val"])
    model.save(model_dir / "model.pt")
    log(f"calibrated {basin.id} in {time.time() - t0:.0f}s")
    card = json.loads((model_dir / "card.json").read_text())
    card["calibration"] = CALIBRATION
    (model_dir / "card.json").write_text(json.dumps(card, indent=2))
    return rescore(basin, model_dir, log=log)


def rescore(basin: Basin, model_dir: Path, log=print) -> dict:
    """Recompute ``card.json`` test metrics (with baselines) for a trained model."""
    card = json.loads((model_dir / "card.json").read_text())
    model = ForecastModel.load(model_dir / "model.pt")
    per = split_days(basin)
    t0 = time.time()
    card["test_metrics"] = evaluate(model, basin, per["test"][::3], per["train"])
    card["scored_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    card["library_version"] = __version__
    tmp = model_dir / ".card.json.tmp"
    tmp.write_text(json.dumps(card, indent=2))
    tmp.replace(model_dir / "card.json")
    log(f"rescored {basin.id} in {time.time() - t0:.0f}s")
    return card


class HistoryDataset(FloodTileDataset):
    """Standard inputs plus :func:`history_channels`; ``clim_by_year`` gives the
    leave-that-year-out climatology for training samples, ``clim`` the rest."""

    def __init__(self, cube, index, basin: Basin, clim_by_year: dict, clim):
        super().__init__(cube, index)
        self.basin, self.clim_by_year, self.clim = basin, clim_by_year, clim

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        item = super().__getitem__(i)
        day = self.index[i][1]
        dt = self.basin.date_of(day)
        clim = self.clim_by_year.get(dt.year, self.clim)
        h = history_channels(self.cube, day, clim[dt.month - 1])
        item["x"] = torch.cat([item["x"], torch.from_numpy(h)])
        return item


class ForecastModel:
    """An ensemble of AfriFlood-Net weights with per-member temperatures.

    With ``clim`` (``(12, 3, H, W)`` training-period flood climatology) the nets
    also read :func:`history_channels`."""

    def __init__(
        self,
        states: list[dict],
        temperatures: list[float],
        sensor: str = "s1",
        clim: np.ndarray | None = None,
        calib: np.ndarray | None = None,
    ):
        self.sensor = sensor
        self.clim = clim
        self.calib = calib  # (3 horizons, [map, lower, upper], GRID), see calibrate
        self.states, self.temperatures = states, temperatures
        self.nets = []
        for st, t in zip(states, temperatures, strict=True):
            net = AfriFloodNet(history_channels=0 if clim is None else N_HISTORY)
            net.load_state_dict(st)
            net.eval()
            self.nets.append((net, t))

    def checkpoint(self) -> dict:
        ck = {"states": self.states, "temperatures": self.temperatures}
        ck["sensor"] = self.sensor
        if self.clim is not None:
            ck["clim"] = torch.from_numpy(self.clim)
        if self.calib is not None:
            ck["calib"] = torch.from_numpy(self.calib)
        return ck

    def save(self, path: Path) -> None:
        tmp = path.with_name(f".{path.name}.tmp")
        torch.save(self.checkpoint(), tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> ForecastModel:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        clim = ck["clim"].numpy() if "clim" in ck else None
        calib = ck["calib"].numpy() if "calib" in ck else None
        return cls(
            ck["states"], ck["temperatures"], ck.get("sensor", "s1"), clim, calib
        )

    @torch.no_grad()
    def predict(
        self,
        basin: Basin,
        day: int,
        cube: FloodCube | None = None,
        raw: bool = False,
    ) -> dict[str, np.ndarray]:
        """``mean``, ``lower``, ``upper`` probabilities, each ``(3, H, W)``.

        Recalibrated when the model has a calibration (``raw=True`` skips it);
        ``lower``/``upper`` are then the calibration band widened by the members'
        spread, otherwise the members' min-max. ``cube`` overrides the basin's
        data (the leakage audit passes one that ends on the issue day)."""
        cube = basin.cube(self.sensor) if cube is None else cube
        x = build_inputs(cube, 0, day)
        if self.clim is not None:
            m = basin.date_of(day).month - 1
            x = np.concatenate([x, history_channels(cube, day, self.clim[m])])
        x = torch.from_numpy(x)[None]
        rec = torch.from_numpy(np.asarray(cube.receiver[0], np.int64))[None]
        ps = np.stack(
            [torch.sigmoid(net(x, rec) / t)[0].numpy() for net, t in self.nets]
        )
        if self.calib is not None and not raw:
            return apply_calibration(self.calib, ps)
        return {"mean": ps.mean(0), "lower": ps.min(0), "upper": ps.max(0)}
