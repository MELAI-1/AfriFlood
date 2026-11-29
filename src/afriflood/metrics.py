"""Probabilistic forecast metrics for rare binary events, with block bootstrap CIs.

Pure NumPy (no scikit-learn dependency) so the core library stays light.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from afriflood.calibration import expected_calibration_error


def _check(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p, np.float64).ravel()
    y = np.asarray(y, np.float64).ravel()
    if p.shape != y.shape:
        raise ValueError("probabilities and labels must have the same shape")
    return p, y


def average_precision(p: np.ndarray, y: np.ndarray) -> float:
    """Area under the precision-recall curve (step-wise, as in scikit-learn)."""
    p, y = _check(p, y)
    n_pos = y.sum()
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    p, y = p[order], y[order]
    # treat tied scores as one threshold
    distinct = np.r_[np.where(np.diff(p))[0], y.size - 1]
    tps = np.cumsum(y)[distinct]
    fps = (distinct + 1) - tps
    precision = tps / (tps + fps)
    recall = tps / n_pos
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def roc_auc(p: np.ndarray, y: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney U statistic with average ranks for ties."""
    p, y = _check(p, y)
    n_pos = y.sum()
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty_like(p)
    sp = p[order]
    # average ranks for ties
    _, first, counts = np.unique(sp, return_index=True, return_counts=True)
    avg = first + (counts + 1) / 2.0
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    p, y = _check(p, y)
    return float(np.mean((p - y) ** 2))


def brier_skill(p: np.ndarray, y: np.ndarray, reference: float | None = None) -> float:
    """1 - BS / BS_ref where the reference is the climatological base rate."""
    p, y = _check(p, y)
    ref = y.mean() if reference is None else reference
    bs_ref = np.mean((ref - y) ** 2)
    return float(1 - brier(p, y) / bs_ref) if bs_ref > 0 else float("nan")


def log_loss(p: np.ndarray, y: np.ndarray, eps: float = 1e-7) -> float:
    p, y = _check(p, y)
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    p, y = _check(p, y)
    return expected_calibration_error(np.clip(p, 0, 1), y, bins=bins)


def csi_at_best(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Critical success index at its best threshold (report alongside the threshold).

    For honest reporting, choose the threshold on validation data and use
    :func:`contingency` on test data; this helper is for diagnostics.
    """
    p, y = _check(p, y)
    best, thr = 0.0, 0.5
    for t in np.quantile(p, np.linspace(0.5, 0.999, 60)):
        c = contingency(p, y, t)
        if c["csi"] > best:
            best, thr = c["csi"], float(t)
    return best, thr


def contingency(p: np.ndarray, y: np.ndarray, threshold: float) -> dict[str, float]:
    p, y = _check(p, y)
    pred = p >= threshold
    hits = float(np.sum(pred & (y == 1)))
    fa = float(np.sum(pred & (y == 0)))
    miss = float(np.sum(~pred & (y == 1)))
    return {
        "threshold": float(threshold),
        "pod": hits / (hits + miss) if hits + miss else float("nan"),
        "far": fa / (hits + fa) if hits + fa else float("nan"),
        "csi": hits / (hits + fa + miss) if hits + fa + miss else float("nan"),
    }


def reliability_curve(
    p: np.ndarray, y: np.ndarray, bins: int = 15, strategy: str = "quantile"
) -> dict[str, np.ndarray]:
    """Binned mean forecast vs observed frequency, with counts."""
    p, y = _check(p, y)
    distinct = np.unique(p)
    if distinct.size <= bins:  # discrete forecasts (climatology, persistence)
        edges = np.r_[distinct, np.inf]
    elif strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    else:
        edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    n = np.bincount(idx, minlength=len(edges) - 1)
    sp = np.bincount(idx, weights=p, minlength=len(edges) - 1)
    sy = np.bincount(idx, weights=y, minlength=len(edges) - 1)
    keep = n > 0
    return {
        "mean_pred": sp[keep] / n[keep],
        "frac_pos": sy[keep] / n[keep],
        "count": n[keep],
    }


METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "pr_auc": average_precision,
    "roc_auc": roc_auc,
    "brier": brier,
    "bss": brier_skill,
    "log_loss": log_loss,
    "ece": ece,
    "mean_pred": lambda p, y: float(np.mean(p)),  # vs base_rate: under/over-forecast
}


def block_bootstrap(
    metric: Callable[[np.ndarray, np.ndarray], float],
    p: np.ndarray,
    y: np.ndarray,
    blocks: np.ndarray,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile CI resampling *blocks* (e.g. region x week x
    spatial tile), not pixels, so spatially/temporally correlated samples are not
    treated as independent."""
    p, y = _check(p, y)
    blocks = np.asarray(blocks).ravel()
    point = metric(p, y)
    uniq, inv = np.unique(blocks, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(inv))]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([order[starts[b] : starts[b + 1]] for b in pick])
        stats.append(metric(p[idx], y[idx]))
    stats = np.asarray(stats)
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return point, float("nan"), float("nan")
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)
