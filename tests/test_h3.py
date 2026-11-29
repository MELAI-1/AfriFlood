"""H3 statistic: ratio of mean predictions per rain stratum, week-block bootstrap."""

import numpy as np

from afriflood.experiments.h3 import keep_channels, ratio_stats
from afriflood.datasets.cube import channel_slices


def test_ratio_detects_rain_dependent_deficit():
    rng = np.random.default_rng(0)
    n = 20_000
    stratum = rng.integers(0, 4, n)
    week = rng.integers(0, 40, n)
    p1 = rng.uniform(0.05, 0.2, n)
    p2 = p1 * np.array([1.0, 0.9, 0.7, 0.4])[stratum]
    r = ratio_stats(p1, p2, stratum, week, n_boot=300, seed=0)
    assert abs(r["R"]["<1 mm"]["R"] - 1.0) < 1e-9
    assert abs(r["R"][">=20 mm"]["R"] - 0.4) < 1e-9
    assert r["diff_ci"][1] < 0 and r["supported"]


def test_no_effect_not_supported():
    rng = np.random.default_rng(1)
    n = 20_000
    stratum, week = rng.integers(0, 4, n), rng.integers(0, 40, n)
    p1 = rng.uniform(0.05, 0.2, n)
    r = ratio_stats(p1, p1 * 0.8, stratum, week, n_boot=300, seed=0)
    assert not r["supported"]


def test_shared_inputs_drop_sensor_channels():
    keep, s = keep_channels(), channel_slices()
    assert not keep[s["recent_obs"]].any() and not keep[s["season"]].any()
    assert keep[s["rain_past"]].all() and keep[s["static"]].all()
