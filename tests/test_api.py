import json
from datetime import UTC, date, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from afriflood.api.app import app

client = TestClient(app)


def _artifact() -> dict[str, object]:
    return {
        "issued_at": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
        "model_version": "test-model",
        "region": "Cameroon",
        "source_manifest_version": "test-manifest",
        "forecasts": [
            {
                "horizon_days": 1,
                "valid_date": date(2026, 1, 2).isoformat(),
                "cells": [
                    {
                        "cell_id": "test-cell",
                        "latitude": 4.0,
                        "longitude": 9.0,
                        "probability": 0.8,
                        "lower_bound": 0.6,
                        "upper_bound": 0.9,
                        "exposed_population": 100,
                        "at_risk_roads_km": 2.5,
                        "uncertainty_status": "experimental",
                    }
                ],
            }
        ],
    }


def test_health_does_not_claim_forecast_readiness() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["forecast_status"] == "artifact_required"


def test_dashboard_and_assets_are_served() -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "AfriFlood risk outlook" in page.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_forecast_endpoint_fails_explicitly_without_artifact(
    monkeypatch,
) -> None:
    monkeypatch.delenv("AFRIFLOOD_FORECAST_PATH", raising=False)
    response = client.get("/v1/forecast")
    assert response.status_code == 503


def test_horizon_endpoint_serves_validated_artifact(
    tmp_path: Path, monkeypatch
) -> None:
    artifact_path = tmp_path / "forecast.json"
    artifact_path.write_text(json.dumps(_artifact()), encoding="utf-8")
    monkeypatch.setenv("AFRIFLOOD_FORECAST_PATH", str(artifact_path))
    response = client.get("/v1/forecast/1?min_probability=0.7")
    assert response.status_code == 200
    assert response.json()["cells"][0]["cell_id"] == "test-cell"
    assert client.get("/v1/forecast/3").status_code == 404
    assert client.get("/v1/forecast/2").status_code == 422
