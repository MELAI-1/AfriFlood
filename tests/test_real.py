"""Real-data cube assembly on a tiny synthetic Earth Engine extraction."""

from __future__ import annotations

import json

import numpy as np

from afriflood.datasets import FloodCube, FloodTileDataset
from afriflood.datasets.real import (
    build_real_cube,
    drainage_graph,
    height_above_drainage,
    load_raw,
    upstream_cells,
)
from afriflood.experiments.label_bias import compare_sensors


def _valley(H=12, W=10):
    yy, xx = np.mgrid[:H, :W]
    dem = (
        100 + 5 * np.abs(xx - W // 2) + 0.5 * yy
    )  # river along the middle, flows north
    acc = np.where(xx == W // 2, 1000.0 * (H - yy), 1.0)
    return dem.astype(np.float32), acc.astype(np.float32)


def _fake_raw(tmp_path, H=12, W=10):
    rng = np.random.default_rng(0)
    dem, acc = _valley(H, W)
    np.savez(
        tmp_path / "static.npz",
        elevation=dem,
        cond_dem_min=dem,
        flow_acc_max=acc,
        permanent_water=np.zeros((H, W), np.float32),
        water_occurrence=np.zeros((H, W), np.float32),
        built_up=np.zeros((H, W), np.float32),
    )
    for y in (2020, 2021):
        n = 366 if y == 2020 else 365
        days = np.array([f"{y}-01-01"]).astype("datetime64[D]") + np.arange(n)
        parts = {
            "rain": rng.gamma(0.5, 4, (n, H, W)).astype(np.float32),
            "rain_days": days.astype(str),
        }
        for s, step in (("s1", 6), ("s2", 5)):
            d = days[::step]
            parts[f"{s}_water"] = (rng.random((len(d), H, W)) < 0.1).astype(np.float16)
            parts[f"{s}_obs"] = (rng.random((len(d), H, W)) < 0.7).astype(np.float16)
            parts[f"{s}_days"] = d.astype(str)
        np.savez(tmp_path / f"{y}.npz", **parts)
    (tmp_path / "manifest.json").write_text(json.dumps({"region": "toy"}))
    return tmp_path


def test_drainage_follows_river_without_cycles():
    dem, acc = _valley()
    rx = drainage_graph(dem, acc)
    up = upstream_cells(rx)  # raises on cycles
    H, W = dem.shape
    assert up.reshape(H, W)[0, W // 2] == up.max()  # outlet at the north edge
    hand = height_above_drainage(dem, rx, min_upstream=5)
    assert (
        np.all(hand[:-5, W // 2] == 0) and hand[:, 0].min() > 0
    )  # headwater cells are not channel


def test_build_real_cube_roundtrip(tmp_path):
    raw_dir = _fake_raw(tmp_path)
    cube = build_real_cube(raw_dir, sensor="s1", max_false_alarm=None)
    assert (
        not cube.has_oracle and cube.n_days == 731 and cube.receiver.shape == (1, 120)
    )
    assert cube.obs_mask[0, ::6].any() and not cube.obs_mask[0, 1::6].any()
    cube.save(tmp_path / "c.npz")
    c2 = FloodCube.load(tmp_path / "c.npz")
    item = FloodTileDataset(c2, [(0, 100)])[0]
    assert item["x"].shape[1:] == (12, 10) and item["receiver"].shape == (120,)
    perfect = build_real_cube(raw_dir, sensor="s2", forecast="perfect")
    raw = load_raw(raw_dir)
    np.testing.assert_allclose(
        perfect.rain_fcst[0, 10, 1], raw["rain"][11:14].sum(0), rtol=1e-2, atol=1e-2
    )


def test_compare_sensors_runs(tmp_path):
    raw = load_raw(_fake_raw(tmp_path))
    cubes = {s: build_real_cube(raw, sensor=s) for s in ("s1", "s2")}
    res = compare_sensors(raw, cubes=cubes)
    rows = res["optical_miss_of_s1_floods"]["+-1d"]
    for r in rows:
        if r["s1_flood_cell_days"]:
            assert (
                abs(r["s2_unobserved"] + r["s2_observed_dry"] + r["s2_detected"] - 1)
                < 1e-9
            )
    assert 0 <= res["window7_wet_season"]["frac_s2_unobserved"] <= 1


def test_robustness_sweep_resumes(tmp_path):
    import subprocess
    import sys

    raw = tmp_path / "raw" / "toy"
    raw.mkdir(parents=True)
    _fake_raw(raw)
    cmd = [
        sys.executable,
        "scripts/robustness_sweep.py",
        "--basin",
        "toy",
        "--raw",
        str(tmp_path / "raw"),
        "--out",
        str(tmp_path / "rob"),
    ]
    subprocess.run([*cmd, "--limit", "1"], check=True, capture_output=True)
    subprocess.run([*cmd, "--limit", "2"], check=True, capture_output=True)
    rows = [
        json.loads(x) for x in (tmp_path / "rob/toy.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 2 and rows[0]["is_default"]  # paper setting first, no rerun


def test_sea_pixels_of_chirps_count_as_no_rain(tmp_path):
    """Earth Engine gives -inf where the land-only CHIRPS is masked (the sea of a
    coastal box); one such cell must not turn every input into NaN."""
    raw_dir = _fake_raw(tmp_path)
    z = dict(np.load(raw_dir / "2020.npz"))
    z["rain"][:, -3:, -3:] = -np.inf
    np.savez(raw_dir / "2020.npz", **z)
    raw = load_raw(raw_dir)
    assert np.isfinite(raw["rain"]).all() and (raw["rain"][:366, -3:, -3:] == 0).all()
    cube = build_real_cube(raw, sensor="s1", max_false_alarm=None)
    assert np.isfinite(cube.rain_obs).all() and np.isfinite(cube.rain_fcst).all()
