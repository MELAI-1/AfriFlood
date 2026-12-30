"""Validation-period recalibration and its uncertainty band."""

import numpy as np

from afriflood.service.calibrate import GRID, apply_calibration, fit_calibration


def _data(n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    p_true = rng.beta(0.3, 6, n)
    y = (rng.random(n) < p_true).astype(np.float32)
    p_raw = p_true**1.6  # a model that under-forecasts mid-range risks
    blocks = np.repeat(np.arange(n // 2000), 2000)
    return p_raw, p_true, y, blocks


def test_isotonic_map_corrects_under_forecasting() -> None:
    p_raw, p_true, y, blocks = _data()
    cal = fit_calibration(p_raw, y, blocks, n_boot=30)
    f, lo, hi = cal
    assert np.all(np.diff(f) >= 0) and np.all(lo <= f) and np.all(f <= hi)
    for q in (0.05, 0.2):
        raw = q**1.6
        assert abs(np.interp(raw, GRID, f) - q) < 0.03  # back near the truth
    assert np.interp(0.3**1.6, GRID, hi) > np.interp(0.3**1.6, GRID, lo)


def test_apply_keeps_ranking_range_and_lead_monotonicity() -> None:
    p_raw, _, y, blocks = _data(seed=1)
    cal = np.stack([fit_calibration(p_raw, y, blocks, n_boot=10)] * 3)
    rng = np.random.default_rng(2)
    members = np.sort(rng.random((3, 3, 8, 8)) ** 3, axis=1)  # p1 <= p3 <= p7
    out = apply_calibration(cal, members)
    assert np.all(out["lower"] <= out["mean"] + 1e-7)
    assert np.all(out["mean"] <= out["upper"] + 1e-7)
    assert np.all(np.diff(out["mean"], axis=0) >= 0)
    m = members.mean(0)[1].ravel()
    order = np.argsort(m)
    assert np.all(np.diff(out["mean"][1].ravel()[order]) >= -1e-7)  # ranking kept
