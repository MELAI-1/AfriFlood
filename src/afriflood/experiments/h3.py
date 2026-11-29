"""H3: do optical (S2) labels teach models to under-forecast heavy-rain floods?

Pre-registered in ``docs/preregistration.md`` (H3, with clarifications in
deviation D2). Same model and inputs, trained once on Sentinel-1 labels and once
on Sentinel-2 labels (both observation-aware), on the real Bénoué cube:

- split: train 2015–2021, validation 2022, test 2023–2025 (``MAX_LEAD`` gaps);
- evaluation: June–October issue days, cells/windows S1 observes (7-day window);
- statistic: R = mean p_S2 / mean p_S1 (7-day probability) per 3-day CHIRPS
  stratum; H3 is supported iff the 95% week-block bootstrap CI of
  R(>=20 mm) - R(<1 mm) lies below 0.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch

from afriflood import metrics
from afriflood.baselines import PixelModel
from afriflood.datasets.cube import (
    HORIZONS,
    MAX_LEAD,
    N_CHANNELS,
    FloodCube,
    FloodTileDataset,
    build_inputs,
    channel_slices,
    window_labels,
)
from afriflood.experiments.label_bias import RAIN_BINS, RAIN_LABELS
from afriflood.models.hazard import AfriFloodNet
from afriflood.training import TrainConfig, Trainer

# Inputs common to both label sources: CHIRPS, static layers (+ drainage graph).
# ``recent_obs`` is built from the label sensor itself, ``season`` is dropped by
# the committed AfriFlood-Net defaults (D1); both are excluded for both models.
DROP = ("season", "recent_obs")
WET_MONTHS = (6, 7, 8, 9, 10)
H7 = HORIZONS.index(7)


def _day(start: date, d: date) -> int:
    return (d - start).days


def periods(cube: FloodCube, start: date) -> dict[str, np.ndarray]:
    """Issue days: train 2015–2021, val 2022, test 2023–2025, no window overlap."""
    days = cube.valid_issue_days()
    a, b = _day(start, date(2022, 1, 1)), _day(start, date(2023, 1, 1))
    return {
        "train": days[days < a - MAX_LEAD],
        "val": days[(days >= a) & (days < b - MAX_LEAD)],
        "test": days[days >= b],
    }


def keep_channels() -> np.ndarray:
    s = channel_slices()
    keep = np.ones(N_CHANNELS, bool)
    for g in DROP:
        keep[s[g]] = False
    return keep


class SharedInputLogistic(PixelModel):
    """The library's logistic baseline restricted to the shared inputs."""

    KEEP = keep_channels()

    def __init__(self, max_samples: int = 200_000, seed: int = 0):
        super().__init__("logreg", max_samples=max_samples, seed=seed)

    @staticmethod
    def features(cube, region, day):
        f = PixelModel.features(cube, region, day)
        keep = np.r_[SharedInputLogistic.KEEP, np.ones(f.shape[1] - N_CHANNELS, bool)]
        return f[:, keep]


def fit_models(cube: FloodCube, per: dict, method: str, seeds, train_cfg, log):
    """Fitted predictors ``(region, day) -> (3, H, W)`` probabilities."""
    tr = [(0, int(d)) for d in per["train"]]
    va = [(0, int(d)) for d in per["val"]]
    if method == "logistic":
        m = SharedInputLogistic().fit(cube, FloodTileDataset(cube, tr), "observed")
        return {0: lambda d, m=m: m.predict(cube, 0, d)}
    out = {}
    rec = cube.receiver[0]
    for seed in seeds:
        torch.manual_seed(seed)
        net = AfriFloodNet(drop_groups=DROP)
        cfg = TrainConfig(**{**train_cfg, "label_policy": "observed", "seed": seed})
        t = Trainer(net, cfg).fit(
            FloodTileDataset(cube, tr), FloodTileDataset(cube, va), log=log
        )
        log(f"  seed {seed}: temperature={t.temperature:.3f}")
        out[seed] = lambda d, t=t: t.predict_proba(build_inputs(cube, 0, d), rec)
    return out


def eval_index(cube_s1: FloodCube, start: date, test_days: np.ndarray):
    """Wet-season test days, with S1 7-day labels/mask, rain stratum and week id."""
    months = np.array([(start + timedelta(days=int(d))).month for d in test_days])
    days = test_days[np.isin(months, WET_MONTHS)]
    r = np.nan_to_num(cube_s1.rain_obs[0], nan=0.0)
    rows = []
    for d in days:
        lab = window_labels(cube_s1, 0, int(d))
        m = lab["m_obs"][H7] > 0
        rain3 = r[d - 2 : d + 1].sum(0)
        rows.append(
            {
                "day": int(d),
                "mask": m,
                "y": lab["y_obs"][H7][m],
                "stratum": np.digitize(rain3[m], RAIN_BINS[1:-1]),
                "week": (int(d) - int(days[0])) // 7,
            }
        )
    return rows


def ratio_stats(p1, p2, stratum, week, n_boot: int, seed: int) -> dict:
    """R per stratum and the week-block bootstrap CI of R(>=20) - R(<1)."""
    S = len(RAIN_LABELS)
    weeks, inv = np.unique(week, return_inverse=True)
    W = len(weeks)
    idx = inv * S + stratum
    sums1 = np.bincount(idx, p1, W * S).reshape(W, S)
    sums2 = np.bincount(idx, p2, W * S).reshape(W, S)
    cnt = np.bincount(idx, None, W * S).reshape(W, S)

    def R(w):
        a, b = sums2[w].sum(0), sums1[w].sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return a / b

    point = R(np.arange(W))
    rng = np.random.default_rng(seed)
    boots = np.array([R(rng.integers(0, W, W)) for _ in range(n_boot)])
    diff = boots[:, -1] - boots[:, 0]
    diff = diff[np.isfinite(diff)]
    lo, hi = np.quantile(diff, [0.025, 0.975])
    ci = np.nanquantile(boots, [0.025, 0.975], axis=0)
    return {
        "R": {
            lab: {
                "R": float(point[i]),
                "lo": float(ci[0, i]),
                "hi": float(ci[1, i]),
                "n": int(cnt[:, i].sum()),
                "mean_p_s1": float(sums1[:, i].sum() / max(cnt[:, i].sum(), 1)),
                "mean_p_s2": float(sums2[:, i].sum() / max(cnt[:, i].sum(), 1)),
            }
            for i, lab in enumerate(RAIN_LABELS)
        },
        "diff_heavy_minus_dry": float(point[-1] - point[0]),
        "diff_ci": [float(lo), float(hi)],
        "n_weeks": int(W),
        "supported": bool(hi < 0 and point[-1] < 1 and point[-1] < point[0]),
    }


def run_h3(
    s1_path: str | Path,
    s2_path: str | Path,
    out: str | Path,
    seeds=(0, 1, 2),
    train_cfg: dict | None = None,
    n_boot: int = 2000,
    methods=("logistic", "afrifloodnet"),
    log=print,
) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cubes = {"s1": FloodCube.load(s1_path), "s2": FloodCube.load(s2_path)}
    meta = json.loads(Path(s1_path).with_suffix(".json").read_text())
    start = date.fromisoformat(meta["start_date"])
    for k in ("rain_obs", "static", "receiver"):
        assert np.array_equal(
            getattr(cubes["s1"], k), getattr(cubes["s2"], k), equal_nan=True
        ), f"{k} differs between S1 and S2 cubes"
    per = periods(cubes["s1"], start)
    log(f"issue days: { {k: len(v) for k, v in per.items()} }")
    ev = eval_index(cubes["s1"], start, per["test"])
    y = np.concatenate([e["y"] for e in ev])
    stratum = np.concatenate([e["stratum"] for e in ev])
    week = np.concatenate([np.full(e["y"].size, e["week"]) for e in ev])
    log(
        f"eval: {len(ev)} wet-season test days, {y.size} S1-observed cell-windows, "
        f"S1 flood rate {y.mean():.4f}"
    )
    train_cfg = {
        "epochs": 10,
        "batch_size": 8,
        "lr": 2e-3,
        "patience": 3,
        "num_threads": 12,
        **(train_cfg or {}),
    }

    results = {"n_eval": int(y.size), "s1_rate_by_stratum": {}, "methods": {}}
    for i, lab in enumerate(RAIN_LABELS):
        k = stratum == i
        results["s1_rate_by_stratum"][lab] = {
            "n": int(k.sum()),
            "rate": float(y[k].mean()) if k.any() else None,
        }
    for method in methods:
        preds = {}
        for s in ("s1", "s2"):
            log(f"\n== {method}, {s.upper()} labels")
            fitted = fit_models(cubes[s], per, method, seeds, train_cfg, log)
            preds[s] = {
                seed: np.concatenate([f(e["day"])[H7][e["mask"]] for e in ev])
                for seed, f in fitted.items()
            }
        np.savez_compressed(
            out / f"preds_{method}.npz",
            **{f"{s}_{k}": v for s in preds for k, v in preds[s].items()},
        )
        res = {}
        members = list(preds["s1"])
        variants = {"ensemble": members} | (
            {f"seed{k}": [k] for k in members} if len(members) > 1 else {}
        )
        for name, ks in variants.items():
            p1 = np.mean([preds["s1"][k] for k in ks], 0)
            p2 = np.mean([preds["s2"][k] for k in ks], 0)
            r = ratio_stats(p1, p2, stratum, week, n_boot, seed=0)
            r["pr_auc_vs_s1"] = {
                "s1_trained": metrics.average_precision(p1, y),
                "s2_trained": metrics.average_precision(p2, y),
            }
            res[name] = r
        results["methods"][method] = res
        log(json.dumps({method: res["ensemble"]}, indent=1))
        (out / "h3.json").write_text(json.dumps(results, indent=2))
    (out / "h3.md").write_text(markdown(results))
    return results


def markdown(res: dict) -> str:
    L = [
        "# H3 — S2- vs S1-trained models on the Bénoué (real data)",
        "",
        f"Wet-season (Jun–Oct) test issue days 2023–2025, {res['n_eval']:,} "
        "S1-observed (cell, 7-day window) pairs. R = mean P_S2 / mean P_S1 "
        "(7-day probability).",
        "",
        "| 3-day CHIRPS | n | S1 flood rate |",
        "|---|---|---|",
    ]
    for lab, v in res["s1_rate_by_stratum"].items():
        rate = "—" if v["rate"] is None else f"{v['rate']:.4f}"
        L.append(f"| {lab} | {v['n']:,} | {rate} |")
    for m, r in res["methods"].items():
        e = r["ensemble"]
        L += [
            "",
            f"## {m}" + (" (mean of seeds)" if len(r) > 1 else ""),
            "",
            "| 3-day CHIRPS | mean P (S1-trained) | mean P (S2-trained) | R [95% CI] |",
            "|---|---|---|---|",
        ]
        for lab, v in e["R"].items():
            L.append(
                f"| {lab} | {v['mean_p_s1']:.4f} | {v['mean_p_s2']:.4f} | "
                f"{v['R']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] |"
            )
        lo, hi = e["diff_ci"]
        L += [
            "",
            f"R(>=20 mm) − R(<1 mm) = **{e['diff_heavy_minus_dry']:+.3f}** "
            f"[95% CI {lo:+.3f}, {hi:+.3f}], {e['n_weeks']} week blocks → "
            f"**{'supported' if e['supported'] else 'not supported'}**.",
            "",
            f"PR-AUC vs S1 labels: S1-trained {e['pr_auc_vs_s1']['s1_trained']:.3f}, "
            f"S2-trained {e['pr_auc_vs_s1']['s2_trained']:.3f}.",
        ]
        seeds = [k for k in r if k != "ensemble"]
        if seeds:
            L += [
                "",
                "| seed | R(<1) | R(>=20) | diff [95% CI] | supported |",
                "|---|---|---|---|---|",
            ]
            for k in seeds:
                v = r[k]
                L.append(
                    f"| {k} | {v['R']['<1 mm']['R']:.3f} | {v['R']['>=20 mm']['R']:.3f} | "
                    f"{v['diff_heavy_minus_dry']:+.3f} [{v['diff_ci'][0]:+.3f}, "
                    f"{v['diff_ci'][1]:+.3f}] | {v['supported']} |"
                )
    return "\n".join(L) + "\n"
