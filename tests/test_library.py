import numpy as np
import pytest
import torch

import afriflood as af
from afriflood.calibration import enforce_monotone_horizons, fit_temperature
from afriflood.datasets.cube import MAX_LEAD, N_CHANNELS


@pytest.fixture(scope="module")
def cube():
    return af.datasets.make_synthetic_cube(n_days=120, size=24, seed=1)


def test_synthetic_is_deterministic_and_mnar(cube) -> None:
    again = af.datasets.make_synthetic_cube(n_days=120, size=24, seed=1)
    assert np.array_equal(cube.flood, again.flood)
    stats = af.datasets.describe(cube)
    # clouds come with rain: floods are observed less often than average
    worse = [s["obs_rate_when_flooded"] < s["obs_rate"] for s in stats.values()]
    assert sum(worse) >= len(worse) - 1


def test_inputs_only_use_past_rainfall(cube) -> None:
    day = 60
    x1 = af.datasets.build_inputs(cube, 0, day)
    future_changed = cube.rain_obs.copy()
    future_changed[0, day + 1 :] = 999.0
    from dataclasses import replace

    x2 = af.datasets.build_inputs(replace(cube, rain_obs=future_changed), 0, day)
    assert x1.shape == (N_CHANNELS, 24, 24)
    assert np.array_equal(x1, x2)


def test_window_labels_are_monotone_and_observed_subset(cube) -> None:
    lab = af.datasets.window_labels(cube, 2, 50)
    assert np.all(np.diff(lab["y_true"], axis=0) >= 0)
    assert np.all(lab["y_obs"] <= lab["y_true"])


def test_splits_have_no_temporal_or_spatial_leakage(cube) -> None:
    for proto in ("temporal", "lro", "spatial"):
        s = af.splits.make_split(cube, proto, test_regions=["cameroon_like"])
        assert max(d for _, d in s.train) + MAX_LEAD < min(d for _, d in s.test)
        if proto == "lro":
            assert {r for r, _ in s.train}.isdisjoint({r for r, _ in s.test})
        for r, te in s.test_pixels.items():
            assert not np.any(s.train_pixels[r] & te)


def test_hazard_head_is_monotone_across_horizons() -> None:
    model = af.models.AfriFloodNet(hidden=8).eval()
    p = torch.sigmoid(model(torch.randn(2, N_CHANNELS, 16, 16)))
    assert p.shape == (2, 3, 16, 16)
    assert torch.all(p[:, 1:] >= p[:, :-1] - 1e-6)


def test_masked_bce_ignores_unobserved() -> None:
    z = torch.tensor([10.0, -10.0])
    y = torch.tensor([0.0, 0.0])
    m = torch.tensor([0.0, 1.0])
    assert float(af.models.masked_bce(z, y, m)) < 1e-3


def test_metrics_match_reference_values() -> None:
    p = np.array([0.9, 0.8, 0.3, 0.2, 0.1])
    y = np.array([1, 0, 1, 0, 0])
    assert af.metrics.roc_auc(p, y) == pytest.approx(5 / 6)
    assert af.metrics.average_precision(p, y) == pytest.approx((1 + 2 / 3) / 2)
    assert af.metrics.brier(np.array([1.0, 0.0]), np.array([1, 0])) == 0.0


def test_block_bootstrap_ci_brackets_point() -> None:
    rng = np.random.default_rng(0)
    p = rng.random(2000)
    y = (rng.random(2000) < p).astype(float)
    point, lo, hi = af.metrics.block_bootstrap(
        af.metrics.brier, p, y, np.arange(2000) // 20, n_boot=50
    )
    assert lo <= point <= hi


def test_temperature_recovers_scale() -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, 20000)
    y = (rng.random(z.size) < 1 / (1 + np.exp(-z))).astype(float)
    assert fit_temperature(2 * z, y) == pytest.approx(2.0, rel=0.1)


def test_enforce_monotone() -> None:
    out = enforce_monotone_horizons(np.array([[0.3], [0.2], [0.5]]))
    assert out.ravel().tolist() == [0.3, 0.3, 0.5]


def test_d4_augment_keeps_drainage_graph_consistent(cube) -> None:
    from afriflood.training import d4_augment

    H, W = cube.shape
    rec = torch.from_numpy(cube.receiver[:1].astype(np.int64))
    elev = torch.from_numpy(cube.static[:1, :1])  # (1,1,H,W)
    for seed in range(8):
        out = d4_augment(
            {"x": elev, "receiver": rec}, torch.Generator().manual_seed(seed)
        )
        e = out["x"].reshape(-1)
        r = out["receiver"][0]
        ok = r >= 0
        # water always flows to a strictly lower cell, whatever the rotation
        assert torch.all(e[r[ok]] < e[torch.arange(H * W)[ok]])


def test_river_routing_moves_information_downstream_only() -> None:
    from afriflood.models.hazard import RiverRouting

    # chain 0 -> 1 -> 2 -> 3 -> out, on a 1x4 grid
    rec = torch.tensor([[1, 2, 3, -1]])
    h = torch.zeros(1, 1, 1, 4)
    h[0, 0, 0, 0] = 1.0  # signal at the source
    out = RiverRouting(1, steps=4)(h, rec)
    upstream_mean = out[0, 0, 0]
    assert upstream_mean[0] == 0  # nothing upstream of the source
    assert torch.all(upstream_mean[1:] > 0)  # reaches every downstream cell


def test_calibrate_without_validation_observations():
    import afriflood as af

    cube = af.datasets.make_synthetic_cube(n_days=120, size=16)
    split = af.splits.make_split(cube, "lro", test_regions=["cameroon_like"])
    train = af.datasets.FloodTileDataset(cube, split.train, split.train_pixels)
    val = af.datasets.FloodTileDataset(cube, split.val, split.train_pixels)
    cfg = af.training.TrainConfig(epochs=1)
    trainer = af.training.Trainer(af.models.AfriFloodNet(), cfg).fit(train, val)
    assert trainer.temperature > 0


def test_empty_validation_trains_every_epoch():
    """A radar gap can leave the validation period with no observed cell: the
    validation loss is then undefined, and training must not stop early on it."""
    import numpy as np

    import afriflood as af

    cube = af.datasets.make_synthetic_cube(n_days=120, size=16)
    split = af.splits.make_split(cube, "lro", test_regions=["cameroon_like"])
    train = af.datasets.FloodTileDataset(cube, split.train, split.train_pixels)
    cube.obs_mask[:] = False  # the validation sees nothing
    val = af.datasets.FloodTileDataset(cube, split.val, split.train_pixels)
    cfg = af.training.TrainConfig(epochs=3, patience=1)
    trainer = af.training.Trainer(af.models.AfriFloodNet(), cfg)
    trainer.fit(train, val, log=lambda *_: None)
    assert len(trainer.history) == 3
    assert all(np.isnan(h["val_nll"]) for h in trainer.history)
    assert trainer.temperature == 1.0
