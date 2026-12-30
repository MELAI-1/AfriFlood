"""Train, save, load and run a per-basin forecast model for the web app.

The model is AfriFlood-Net trained with observation-aware (masked) loss on one
sensor's labels (Sentinel-1 by default), with a chronological split:
first 70% of issue days train, next 10% validate (early stopping, temperature),
last 20% test. Several seeds form an ensemble whose spread is reported as the
interval, labelled ``experimental`` (no coverage validation yet).

No issue-time rainfall forecast archive is wired in yet, so the model forecasts
from past rainfall, terrain and recent observations only: on historical dates
this is a *hindcast*, never an official warning.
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
    FloodTileDataset,
    build_inputs,
    window_labels,
)
from afriflood.models.hazard import AfriFloodNet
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
    note: str = (
        "Hindcast on historical dates from past rainfall, terrain and recent "
        "observations; scored against observed (masked) labels of one sensor. "
        "Research output, not an official warning."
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
    log=print,
) -> ModelCard:
    """Train the ensemble for one basin and write ``model.pt`` + ``card.json``."""
    t0 = time.time()
    cube = basin.cube(sensor)
    per = split_days(basin)
    tr = [(0, int(d)) for d in per["train"][::stride]]
    va = [(0, int(d)) for d in per["val"][::stride]]
    states, temps = [], []
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        # each finished member is checkpointed: an interrupted run resumes here
        ck = out_dir / f".member-{sensor}-s{seed}-e{epochs}-k{stride}.pt"
        if ck.exists():
            saved = torch.load(ck, map_location="cpu", weights_only=True)
            states.append(saved["state"])
            temps.append(float(saved["temperature"]))
            log(f"  seed {seed}: resumed from checkpoint")
            continue
        torch.manual_seed(seed)
        net = AfriFloodNet()
        cfg = TrainConfig(epochs=epochs, seed=seed, label_policy="observed", patience=2)
        t = Trainer(net, cfg).fit(
            FloodTileDataset(cube, tr), FloodTileDataset(cube, va), log=log
        )
        states.append({k: v.cpu() for k, v in t.model.state_dict().items()})
        temps.append(float(t.temperature))
        torch.save({"state": states[-1], "temperature": temps[-1]}, ck)
        log(f"  seed {seed}: temperature {t.temperature:.3f}")
    model = ForecastModel(states, temps, sensor=sensor)
    test_metrics = evaluate(model, basin, per["test"][::3])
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
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / ".model.pt.tmp"
    torch.save({"states": states, "temperatures": temps, "sensor": sensor}, tmp)
    tmp.replace(out_dir / "model.pt")
    (out_dir / "card.json").write_text(json.dumps(asdict(card), indent=2))
    for ck in out_dir.glob(".member-*.pt"):  # the ensemble file now holds them all
        ck.unlink()
    return card


def evaluate(model: ForecastModel, basin: Basin, days: np.ndarray) -> dict:
    """PR-AUC, Brier and climatological base rate on observed labels, per horizon."""
    cube = basin.cube(model.sensor)
    ps, ys = [[] for _ in HORIZONS], [[] for _ in HORIZONS]
    for d in days:
        p = model.predict(basin, int(d))["mean"]
        lab = window_labels(cube, 0, int(d))
        for k in range(len(HORIZONS)):
            m = lab["m_obs"][k] > 0
            ps[k].append(p[k][m])
            ys[k].append(lab["y_obs"][k][m])
    out = {}
    for k, h in enumerate(HORIZONS):
        p, y = np.concatenate(ps[k]), np.concatenate(ys[k])
        if len(y) == 0 or y.sum() == 0:
            out[f"{h}d"] = {"n": int(len(y)), "positives": int(y.sum())}
            continue
        base = float(y.mean())
        out[f"{h}d"] = {
            "n": int(len(y)),
            "positives": int(y.sum()),
            "base_rate": base,
            "pr_auc": float(metrics.average_precision(p, y)),
            "roc_auc": float(metrics.roc_auc(p, y)),
            "brier": float(metrics.brier(p, y)),
            "brier_skill_vs_base_rate": float(
                1 - metrics.brier(p, y) / (base * (1 - base))
            ),
        }
    return out


class ForecastModel:
    """An ensemble of AfriFlood-Net weights with per-member temperatures."""

    def __init__(
        self, states: list[dict], temperatures: list[float], sensor: str = "s1"
    ):
        self.sensor = sensor
        self.nets = []
        for st, t in zip(states, temperatures, strict=True):
            net = AfriFloodNet()
            net.load_state_dict(st)
            net.eval()
            self.nets.append((net, t))

    @classmethod
    def load(cls, path: Path) -> ForecastModel:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        return cls(ck["states"], ck["temperatures"], ck.get("sensor", "s1"))

    @torch.no_grad()
    def predict(self, basin: Basin, day: int) -> dict[str, np.ndarray]:
        """``mean``, ``lower``, ``upper`` probabilities, each ``(3, H, W)``."""
        cube = basin.cube(self.sensor)
        x = torch.from_numpy(build_inputs(cube, 0, day))[None]
        rec = torch.from_numpy(np.asarray(cube.receiver[0], np.int64))[None]
        ps = np.stack(
            [torch.sigmoid(net(x, rec) / t)[0].numpy() for net, t in self.nets]
        )
        return {"mean": ps.mean(0), "lower": ps.min(0), "upper": ps.max(0)}
