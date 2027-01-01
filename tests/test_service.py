"""End-to-end: synthetic basin -> serving cache -> trained model -> REST API -> CLI."""

import base64
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from afriflood.api.schemas import ForecastArtifact
from afriflood.cli import DEMO_ID, main, make_demo_basin
from afriflood.service.model import ForecastModel, train_basin
from afriflood.service.store import BasinStore, Settings


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("af")
    s = Settings(
        data_dir=root / "data",
        cache_dir=root / "cache",
        model_dir=root / "models",
        summary_path=root / "missing.json",
    )
    make_demo_basin(s.data_dir, n_days=150, size=24)
    store = BasinStore(s)
    train_basin(
        store.get(DEMO_ID),
        s.model_dir / DEMO_ID,
        epochs=1,
        stride=6,
        log=lambda m: None,
    )
    return s


@pytest.fixture()
def client(env, monkeypatch):
    from afriflood.api import basins
    from afriflood.api.app import app

    monkeypatch.setenv("AFRIFLOOD_DATA_DIR", str(env.data_dir))
    monkeypatch.setenv("AFRIFLOOD_CACHE_DIR", str(env.cache_dir))
    monkeypatch.setenv("AFRIFLOOD_MODEL_DIR", str(env.model_dir))
    monkeypatch.setenv("AFRIFLOOD_SUMMARY", str(env.summary_path))
    basins.reset_store()
    yield TestClient(app)
    basins.reset_store()


def _grid(b64: str, shape) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64), np.uint8).reshape(shape)


def test_cache_is_memory_mapped_and_matches_cube(env) -> None:
    b = BasinStore(env).get(DEMO_ID)
    assert b.sensors == ["s1", "s2"]
    assert isinstance(b._arr("rain"), np.memmap)
    with np.load(env.data_dir / f"{DEMO_ID}-real-s2.npz") as z:
        assert np.array_equal(b._arr("s2_obs"), z["obs_mask"][0].astype(np.uint8))
    # the optical sensor never sees more than the (complete) radar truth here
    assert b._arr("s2_obs").mean() < b._arr("s1_obs").mean() == 1.0


def test_model_round_trip_is_deterministic(env) -> None:
    b = BasinStore(env).get(DEMO_ID)
    m = ForecastModel.load(env.model_dir / DEMO_ID / "model.pt")
    day = b.day_index(b.issue_range[1])
    p1, p2 = m.predict(b, day), m.predict(b, day)
    assert p1["mean"].shape == (3, 24, 24)
    assert np.array_equal(p1["mean"], p2["mean"])
    assert np.all(p1["mean"][1:] >= p1["mean"][:-1] - 1e-6)  # monotone in horizon
    card = json.loads((env.model_dir / DEMO_ID / "card.json").read_text())
    assert card["test_period"][0] > card["train_period"][1]  # chronological split


def test_api_basin_flow(client) -> None:
    listing = client.get("/v1/basins").json()["basins"]
    assert [b["id"] for b in listing] == [DEMO_ID] and listing[0]["model_available"]
    d = client.get(f"/v1/basins/{DEMO_ID}").json()
    assert d["tier"] == "synthetic" and d["model"]["sensor"] == "s1"
    day = d["issue_dates"]["max"]
    fc = client.get(f"/v1/basins/{DEMO_ID}/forecast", params={"issued": day}).json()
    assert [h["days"] for h in fc["horizons"]] == [1, 3, 7]
    p = _grid(fc["horizons"][2]["probability"], (24, 24)) / 255
    assert abs(p.max() - fc["horizons"][2]["max"]) < 1 / 255 + 1e-6
    obs = client.get(
        f"/v1/basins/{DEMO_ID}/observations", params={"issued": day}
    ).json()
    assert set(obs["sensors"]) == {"s1", "s2"}
    assert obs["sensors"]["s1"]["observed_share"] == 1.0
    ts = client.get(f"/v1/basins/{DEMO_ID}/timeseries").json()
    assert len(ts["dates"]) == len(ts["rain_mm"]) == 150
    assert client.get(f"/v1/basins/{DEMO_ID}/layers/rivers").status_code == 200
    assert client.get("/health").json()["basins_with_model"] == [DEMO_ID]


def test_api_errors_are_explicit(client) -> None:
    assert client.get("/v1/basins/atlantis").status_code == 404
    r = client.get(f"/v1/basins/{DEMO_ID}/forecast", params={"issued": "1990-01-01"})
    assert r.status_code == 422 and "between" in r.json()["detail"]


def test_cli_forecast_writes_a_valid_artifact(env, tmp_path, capsys) -> None:
    out = tmp_path / "fc.json"
    args = [
        "forecast",
        "--basin",
        DEMO_ID,
        "--threshold",
        "0.0",
        "--out",
        str(out),
        "--data",
        str(env.data_dir),
        "--cache",
        str(env.cache_dir),
        "--models",
        str(env.model_dir),
    ]
    assert main(args) == 0
    art = ForecastArtifact.model_validate_json(out.read_text())
    assert len(art.forecasts[0].cells) == 24 * 24
    assert "7-day window" in capsys.readouterr().out


def test_persistence_reads_the_last_image_only() -> None:
    from afriflood.datasets.cube import FloodCube
    from afriflood.service.baselines import LOOKBACK, last_observed

    T, H, W = 40, 1, 3
    flood = np.zeros((1, T, H, W), np.uint8)
    obs = np.zeros((1, T, H, W), bool)
    obs[0, 30, 0, :2] = True  # cells 0 and 1 seen on day 30
    flood[0, 30, 0, :2] = 1  # both flooded then
    obs[0, 35, 0, 0] = True  # cell 0 seen dry later: the last image wins
    flood[0, 38, 0, 2] = 1  # cell 2 "flooded" but never observed: unknown
    cube = FloodCube.__new__(FloodCube)
    cube.flood, cube.obs_mask = flood, obs
    st = last_observed(cube, 39)
    assert st[0].tolist() == [1, 2, 0]
    assert LOOKBACK >= 7


def test_model_card_has_reference_forecasts(env, capsys) -> None:
    card = json.loads((env.model_dir / DEMO_ID / "card.json").read_text())
    scored = [m for m in card["test_metrics"].values() if "pr_auc" in m]
    assert scored, "the demo test period should contain observed floods"
    for m in scored:
        for name in ("climatology", "persistence"):
            r = m["baselines"][name]
            assert 0 <= r["pr_auc"] <= 1 and r["brier"] >= 0
        assert "brier_skill_vs_climatology" in m
    main(
        [
            "evaluate",
            "--basin",
            DEMO_ID,
            "--models",
            str(env.model_dir),
            "--data",
            str(env.data_dir),
            "--cache",
            str(env.cache_dir),
        ]
    )
    out = capsys.readouterr().out
    assert "climatology" in out and "persistence" in out


def test_history_inputs_round_trip_and_ablation(env, tmp_path) -> None:
    b = BasinStore(env).get(DEMO_ID)
    with_h = ForecastModel.load(env.model_dir / DEMO_ID / "model.pt")
    assert with_h.clim is not None and with_h.clim.shape[:2] == (12, 3)
    card = train_basin(
        b, tmp_path / "noh", epochs=1, stride=6, history=False, log=lambda m: None
    )
    assert card.history_inputs is False
    no_h = ForecastModel.load(tmp_path / "noh" / "model.pt")
    assert no_h.clim is None
    day = int(b.cube().valid_issue_days()[-1])
    for m in (with_h, no_h):
        p = m.predict(b, day)["mean"]
        assert p.shape == (3, *b.cube().shape) and np.all(np.diff(p, axis=0) >= -1e-6)


def test_audit_detects_a_model_that_reads_the_future(env) -> None:
    from afriflood.service.audit import cut_after, future_blindness

    b = BasinStore(env).get(DEMO_ID)
    model = ForecastModel.load(env.model_dir / DEMO_ID / "model.pt")
    days = b.cube().valid_issue_days()[-20::5]
    assert cut_after(b.cube(), int(days[0])).n_days == int(days[0]) + 1
    assert future_blindness(model, b, days)["passed"]

    class Cheater(ForecastModel):
        def predict(self, basin, day, cube=None):
            out = super().predict(basin, day, cube)
            c = basin.cube(self.sensor) if cube is None else cube
            peek = c.flood[0, min(day + 1, c.n_days - 1)]  # tomorrow's label
            return {k: v + peek[None] for k, v in out.items()}

    cheat = Cheater(model.states, model.temperatures, model.sensor, model.clim)
    assert not future_blindness(cheat, b, days)["passed"]


def test_calibrated_model_round_trip(env, tmp_path) -> None:
    b = BasinStore(env).get(DEMO_ID)
    card = train_basin(
        b, tmp_path / "cal", epochs=1, stride=6, calibrate=True, log=lambda m: None
    )
    assert card.calibration
    m = ForecastModel.load(tmp_path / "cal" / "model.pt")
    assert m.calib is not None and m.calib.shape[:2] == (3, 3)
    day = int(b.cube().valid_issue_days()[-1])
    out, raw = m.predict(b, day), m.predict(b, day, raw=True)
    assert np.all(out["lower"] <= out["mean"] + 1e-6)
    assert np.all(out["mean"] <= out["upper"] + 1e-6)
    assert not np.allclose(out["mean"], raw["mean"])


def test_tabular_ablation_uses_the_same_inputs_and_is_monotone(env) -> None:
    from afriflood.service.ablation import Tabular, ablation_basin, features
    from afriflood.service.baselines import N_HISTORY

    b = BasinStore(env).get(DEMO_ID)
    cube = b.cube()
    day = int(cube.valid_issue_days()[10])
    clim = np.full((3,) + cube.shape, 0.1, np.float32)
    with_h, without = features(cube, day, clim), features(cube, day, None)
    assert with_h.shape[0] == cube.shape[0] * cube.shape[1]
    assert with_h.shape[1] - without.shape[1] == N_HISTORY
    np.testing.assert_array_equal(with_h[:, : without.shape[1]], without)

    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    Y = rng.random((400, 3)) < 0.3
    M = np.ones((400, 3), bool)
    p = Tabular("logistic", False).fit(X, Y, M).predict(X[:6], (2, 3))
    assert p.shape == (3, 2, 3) and np.all(np.diff(p, axis=0) >= 0)

    out = ablation_basin(b, env.model_dir / DEMO_ID, max_rows=3000, n_boot=5)
    assert (env.model_dir / DEMO_ID / "ablation.json").exists()
    for row in out["horizons"].values():
        assert {"model", "gbdt+history", "logistic"} <= set(row["scores"])
        assert "model_minus_gbdt+history" in row["bootstrap"]


def test_gbdt_is_fitted_like_the_ablation_and_served_like_the_net(
    env, tmp_path
) -> None:
    import shutil

    from afriflood.service.ablation import TabularForecaster, train_gbdt

    b = BasinStore(env).get(DEMO_ID)
    mdir = tmp_path / "m"
    shutil.copytree(env.model_dir / DEMO_ID, mdir)
    path = train_gbdt(b, mdir, stride=2, max_rows=3000, log=lambda m: None)
    g = TabularForecaster.load(path)
    day = int(b.cube().valid_issue_days()[-1])
    out = g.predict(b, day)
    assert out["mean"].shape == (3,) + b.cube().shape
    assert np.all(np.diff(out["mean"], axis=0) >= 0)
    np.testing.assert_array_equal(
        out["mean"], TabularForecaster.load(path).predict(b, day)["mean"]
    )


def test_rebuilt_cube_refreshes_the_serving_cache(tmp_path) -> None:
    s = Settings(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        model_dir=tmp_path / "models",
        summary_path=tmp_path / "missing.json",
    )
    make_demo_basin(s.data_dir, n_days=40, size=16)
    old = BasinStore(s).get(DEMO_ID)._arr("rain").copy()
    path = s.data_dir / f"{DEMO_ID}-real-s1.npz"
    z = dict(np.load(path))
    z["rain_obs"] = z["rain_obs"] + 1.0
    np.savez(path, **z)
    new = BasinStore(s).get(DEMO_ID)._arr("rain")
    np.testing.assert_allclose(new, old + 1.0)
