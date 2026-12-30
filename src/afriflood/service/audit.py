"""Audit a trained basin model: can it see the future, and is its uncertainty honest?

``afriflood audit --basin X`` writes ``models/X/audit.json`` with three parts.

1. **Future blindness.** For sampled test issue days the model is run on a copy
   of the data that *ends on the issue day* (every array cut after it). The
   forecasts must be identical to the normal run: if any input read a later
   day, they would differ (or fail).
2. **Calibration and ensemble spread.** Reliability of the ensemble-mean
   probability (binned forecast vs observed frequency, ECE), whether the
   observed frequency falls inside the ensemble's [lower, upper] range, and
   whether the cells where members disagree most are the ones it gets wrong.
3. **Score uncertainty.** PR-AUC and Brier skill with 95 % intervals from a
   bootstrap over 30-day blocks of issue dates (consecutive days are correlated,
   so single days or cells are not resampled), paired across forecasts so the
   model-minus-reference difference gets its own interval.

Everything is computed on the test period and on observed cells only, like the
model card.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from afriflood import metrics
from afriflood.datasets.cube import HORIZONS, FloodCube, window_labels
from afriflood.service.baselines import Baselines
from afriflood.service.model import ForecastModel, split_days
from afriflood.service.store import Basin

BLOCK_DAYS = 30


def cut_after(cube: FloodCube, day: int) -> FloodCube:
    """A view of ``cube`` whose time axis ends on ``day`` (inclusive)."""
    end = day + 1
    return replace(
        cube,
        rain_obs=cube.rain_obs[:, :end],
        rain_fcst=cube.rain_fcst[:, :end],
        flood=cube.flood[:, :end],
        obs_mask=cube.obs_mask[:, :end],
    )


def future_blindness(model: ForecastModel, basin: Basin, days: np.ndarray) -> dict:
    cube = basin.cube(model.sensor)
    worst = 0.0
    for d in days:
        full = model.predict(basin, int(d))
        cut = model.predict(basin, int(d), cube=cut_after(cube, int(d)))
        for k in ("mean", "lower", "upper"):
            worst = max(worst, float(np.abs(full[k] - cut[k]).max()))
    return {
        "issue_days_checked": len(days),
        "max_abs_difference": worst,
        "passed": worst == 0.0,
    }


def _pr_bss(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    base = y.mean()
    if base in (0, 1):
        return float("nan"), float("nan")
    bss = 1 - metrics.brier(p, y) / (base * (1 - base))
    return float(metrics.average_precision(p, y)), float(bss)


def paired_bootstrap(
    preds: dict[str, np.ndarray],
    y: np.ndarray,
    blocks: np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
) -> dict:
    """95 % block-bootstrap intervals of PR-AUC and Brier skill per forecast, and
    of ``model`` minus each reference (same resamples for all forecasts)."""
    uniq, inv = np.unique(blocks, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(inv))]
    rng = np.random.default_rng(seed)
    names = list(preds)
    draws = {n: [] for n in names}
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([order[starts[b] : starts[b + 1]] for b in pick])
        for n in names:
            draws[n].append(_pr_bss(preds[n][idx], y[idx]))
    out = {}

    for n in names:
        d = np.array(draws[n])
        pr, bss = _pr_bss(preds[n], y)
        out[n] = {
            "pr_auc": pr,
            "pr_auc_ci": ci(d[:, 0]),
            "bss": bss,
            "bss_ci": ci(d[:, 1]),
        }
    m = np.array(draws["model"])
    for n in names[1:]:
        diff = m - np.array(draws[n])
        out[f"model_minus_{n}"] = {
            "pr_auc_ci": ci(diff[:, 0]),
            "bss_ci": ci(diff[:, 1]),
            "pr_auc_better_in": float(np.nanmean(diff[:, 0] > 0)),
            "bss_better_in": float(np.nanmean(diff[:, 1] > 0)),
        }
    out["n_blocks"] = int(len(uniq))
    return out


def ci(a) -> list[float]:
    return [float(np.nanquantile(a, 0.025)), float(np.nanquantile(a, 0.975))]


def calibration(p, lo, hi, y, bins: int = 10) -> dict:
    """Reliability of the mean probability and of the ensemble range."""
    edges = np.unique(np.r_[0, np.quantile(p[p > 0.01], np.linspace(0, 1, bins)), 1])
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        s = idx == b
        if s.sum() < 50:
            continue
        f = float(y[s].mean())
        rows.append(
            {
                "mean_pred": float(p[s].mean()),
                "observed": f,
                "mean_lower": float(lo[s].mean()),
                "mean_upper": float(hi[s].mean()),
                "inside_range": bool(lo[s].mean() <= f <= hi[s].mean()),
                "count": int(s.sum()),
            }
        )
    width = hi - lo
    terc = np.quantile(width, [1 / 3, 2 / 3])
    spread = []
    for name, s in (
        ("low", width <= terc[0]),
        ("mid", (width > terc[0]) & (width <= terc[1])),
        ("high", width > terc[1]),
    ):
        if s.sum():
            spread.append(
                {
                    "ensemble_width": name,
                    "mean_width": float(width[s].mean()),
                    "brier": float(metrics.brier(p[s], y[s])),
                    "count": int(s.sum()),
                }
            )
    return {
        "ece": float(metrics.ece(p, y)),
        "reliability": rows,
        "bins_inside_ensemble_range": f"{sum(r['inside_range'] for r in rows)}/{len(rows)}",
        "spread_vs_error": spread,
    }


def assess(
    model: ForecastModel,
    basin,
    days: np.ndarray,
    ref: Baselines,
    n_blind: int = 12,
    n_boot: int = 200,
    log=print,
) -> dict:
    """Look-ahead check, calibration and paired score intervals on ``days``.

    ``basin`` needs ``cube(sensor)`` and ``date_of(day)``; ``ref`` holds the
    reference forecasts fitted on the training period."""
    cube = basin.cube(model.sensor)
    log("future blindness…")
    pick = np.unique(np.linspace(0, len(days) - 1, n_blind).astype(int))
    blind = future_blindness(model, basin, days[pick])
    verdict = "PASS" if blind["passed"] else "FAIL"
    log(f"  max difference {blind['max_abs_difference']:.2e} -> {verdict}")
    k = len(HORIZONS)
    names = ("model", "lower", "upper", "climatology", "persistence", "y", "block")
    acc = {n: [[] for _ in range(k)] for n in names}
    for d in days:
        d = int(d)
        fc = model.predict(basin, d)
        rf = ref.predict(cube, d, basin.date_of(d).month - 1)
        lab = window_labels(cube, 0, d)
        for i in range(k):
            m = lab["m_obs"][i] > 0
            acc["model"][i].append(fc["mean"][i][m])
            acc["lower"][i].append(fc["lower"][i][m])
            acc["upper"][i].append(fc["upper"][i][m])
            acc["climatology"][i].append(rf["climatology"][i][m])
            acc["persistence"][i].append(rf["persistence"][i][m])
            acc["y"][i].append(lab["y_obs"][i][m])
            acc["block"][i].append(np.full(int(m.sum()), d // BLOCK_DAYS))
    out = {
        "issue_days": len(days),
        "period": [
            basin.date_of(days[0]).isoformat(),
            basin.date_of(days[-1]).isoformat(),
        ],
        "future_blindness": blind,
        "horizons": {},
    }
    for i, h in enumerate(HORIZONS):
        cat = {n: np.concatenate(v[i]) for n, v in acc.items()}
        y = cat["y"]
        if y.sum() == 0:
            out["horizons"][f"{h}d"] = {"n": int(len(y)), "positives": 0}
            continue
        log(f"{h}-day: calibration and bootstrap…")
        out["horizons"][f"{h}d"] = {
            "n": int(len(y)),
            "positives": int(y.sum()),
            "base_rate": float(y.mean()),
            "calibration": calibration(cat["model"], cat["lower"], cat["upper"], y),
            "scores": paired_bootstrap(
                {n: cat[n] for n in ("model", "climatology", "persistence")},
                y,
                cat["block"],
                n_boot=n_boot,
            ),
        }
    return out


def audit_basin(
    basin: Basin, model_dir: Path, n_blind: int = 12, n_boot: int = 200, log=print
) -> dict:
    t0 = time.time()
    model = ForecastModel.load(model_dir / "model.pt")
    cube = basin.cube(model.sensor)
    per = split_days(basin)
    ref = Baselines.fit(cube, per["train"], [basin.date_of(d) for d in per["train"]])
    out = {
        "basin": basin.id,
        "audited_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    out |= assess(model, basin, per["test"][::3], ref, n_blind, n_boot, log)
    out["test_period"] = out.pop("period")
    out["seconds"] = round(time.time() - t0, 1)
    (model_dir / "audit.json").write_text(json.dumps(out, indent=2))
    return out
