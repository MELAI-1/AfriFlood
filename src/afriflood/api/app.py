"""FastAPI application for artifact-backed AfriFlood forecast delivery."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi import Path as ApiPath
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from afriflood.api.schemas import ForecastArtifact
from afriflood.api.store import ForecastUnavailableError, load_forecast

app = FastAPI(
    title="AfriFlood API",
    version="0.1.0",
    description=(
        "Research prototype. Forecasts are served only from a validated artifact; "
        "this API is not an operational warning service."
    ),
)
_DASHBOARD_DIR = Path(__file__).parents[1] / "dashboard"
app.mount("/static", StaticFiles(directory=_DASHBOARD_DIR), name="static")


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    """Serve the bundled dashboard."""
    return FileResponse(_DASHBOARD_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    """Return process health without implying forecast readiness."""
    return {"status": "ok", "forecast_status": "artifact_required"}


@app.get("/v1/forecast", response_model=ForecastArtifact)
def get_forecast() -> ForecastArtifact:
    """Return the complete validated forecast artifact."""
    try:
        return load_forecast()
    except ForecastUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/v1/forecast/{horizon_days}")
def get_horizon(
    horizon_days: int = ApiPath(ge=1, le=7),
    min_probability: float = Query(default=0.0, ge=0.0, le=1.0),
) -> dict[str, object]:
    """Return cells at a horizon, optionally filtered by minimum probability."""
    if horizon_days not in (1, 3, 7):
        raise HTTPException(
            status_code=422, detail="horizon_days must be one of 1, 3, or 7"
        )
    try:
        artifact = load_forecast()
    except ForecastUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    forecast = next(
        (item for item in artifact.forecasts if item.horizon_days == horizon_days),
        None,
    )
    if forecast is None:
        raise HTTPException(
            status_code=404, detail=f"horizon {horizon_days} is unavailable"
        )
    cells = [
        cell.model_dump(mode="json")
        for cell in forecast.cells
        if cell.probability >= min_probability
    ]
    return {
        "region": artifact.region,
        "issued_at": artifact.issued_at,
        "model_version": artifact.model_version,
        "horizon_days": horizon_days,
        "valid_date": forecast.valid_date,
        "cells": cells,
    }


@app.get("/v1/alerts")
def get_alerts(
    threshold: float = Query(default=0.7, ge=0.0, le=1.0),
) -> dict[str, object]:
    """List model-threshold exceedances, explicitly marked as unverified."""
    try:
        artifact = load_forecast()
    except ForecastUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    alerts = [
        {
            "horizon_days": forecast.horizon_days,
            "valid_date": forecast.valid_date,
            "cell": cell.model_dump(mode="json"),
            "status": "model_threshold_exceedance_not_an_official_warning",
        }
        for forecast in artifact.forecasts
        for cell in forecast.cells
        if cell.probability >= threshold
    ]
    return {"threshold": threshold, "alerts": alerts}
