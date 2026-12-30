"""Recalibrate a basin model and give it an honest uncertainty range.

Both are fitted on the **validation period only** (never the test period).

- **Recalibration.** Per horizon, an isotonic (monotone) map from the ensemble
  mean probability to the observed flood frequency. Monotone, so the ranking of
  cells (and PR-AUC) is kept; only the probability values move.
- **Uncertainty range.** The map is refitted on block-bootstrap resamples of
  the validation days (30-day blocks, since consecutive days are correlated);
  the 2.5-97.5 % band of the refits says how well the validation data pin the
  probability down. The reported range is the wider of that band and the
  spread of the recalibrated ensemble members.

What this cannot capture: a test year unlike the validation year (an
exceptional flood season, a change in the satellite record). ``afriflood
audit`` measures how well the range covers on the test period.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

from afriflood.datasets.cube import HORIZONS, window_labels

GRID = np.linspace(0.0, 1.0, 201) ** 2  # dense at small probabilities
N_BINS = 300
BLOCK_DAYS = 30


def _fit_map(n: np.ndarray, pos: np.ndarray, sp: np.ndarray) -> np.ndarray:
    """Isotonic map from binned (count, positives, sum of p) to GRID values."""
    keep = n > 0
    x, y, w = sp[keep] / n[keep], pos[keep] / n[keep], n[keep]
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(x, y, sample_weight=w)
    return iso.predict(np.clip(GRID, x.min(), x.max())).astype(np.float32)


def fit_calibration(
    p: np.ndarray, y: np.ndarray, blocks: np.ndarray, n_boot: int = 200, seed: int = 0
) -> np.ndarray:
    """``(3, len(GRID))``: the calibration map and its 2.5 / 97.5 % bootstrap band."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, N_BINS + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    ub, blk = np.unique(blocks, return_inverse=True)
    nb, nk = len(ub), len(edges) - 1
    # per (block, bin) sums, so a bootstrap resample is a cheap weighted sum
    flat = blk * nk + b
    N = np.bincount(flat, minlength=nb * nk).reshape(nb, nk)
    P = np.bincount(flat, weights=y, minlength=nb * nk).reshape(nb, nk)
    S = np.bincount(flat, weights=p, minlength=nb * nk).reshape(nb, nk)
    main = _fit_map(N.sum(0), P.sum(0), S.sum(0))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, nb, nb), minlength=nb)[:, None]
        boots.append(_fit_map((N * w).sum(0), (P * w).sum(0), (S * w).sum(0)))
    lo, hi = np.quantile(np.stack(boots), [0.025, 0.975], axis=0)
    return np.stack([main, np.minimum(lo, main), np.maximum(hi, main)])


def apply_calibration(calib: np.ndarray, members: np.ndarray) -> dict[str, np.ndarray]:
    """``members`` ``(M, 3, H, W)`` raw probabilities -> calibrated mean and range.

    ``calib`` is ``(len(HORIZONS), 3, len(GRID))``."""
    mean = members.mean(0)
    out = {k: np.empty_like(mean) for k in ("mean", "lower", "upper")}
    for i in range(len(HORIZONS)):
        f, lo, hi = calib[i]
        cal_m = np.interp(members[:, i], GRID, f)
        out["mean"][i] = np.interp(mean[i], GRID, f)
        out["lower"][i] = np.minimum(np.interp(mean[i], GRID, lo), cal_m.min(0))
        out["upper"][i] = np.maximum(np.interp(mean[i], GRID, hi), cal_m.max(0))
    for k in out:  # P(flood within h days) cannot fall as h grows
        out[k] = np.maximum.accumulate(out[k], axis=0)
    return out


def collect_validation(model, basin, days: np.ndarray):
    """Raw ensemble-mean probabilities, labels and 30-day block ids on observed
    cells of the given (validation) days, per horizon."""
    cube = basin.cube(model.sensor)
    k = len(HORIZONS)
    P, Y, B = ([[] for _ in range(k)] for _ in range(3))
    for d in days:
        d = int(d)
        mean = model.predict(basin, d, raw=True)["mean"]
        lab = window_labels(cube, 0, d)
        for i in range(k):
            m = lab["m_obs"][i] > 0
            P[i].append(mean[i][m])
            Y[i].append(lab["y_obs"][i][m])
            B[i].append(np.full(int(m.sum()), d // BLOCK_DAYS))
    return [
        (np.concatenate(P[i]), np.concatenate(Y[i]), np.concatenate(B[i]))
        for i in range(k)
    ]


def calibrate_model(model, basin, val_days: np.ndarray, n_boot: int = 200) -> None:
    """Fit ``model.calib`` in place from the validation days."""
    data = collect_validation(model, basin, val_days)
    model.calib = np.stack(
        [fit_calibration(p, y, b, n_boot=n_boot) for p, y, b in data]
    ).astype(np.float32)
