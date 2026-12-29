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
