"""``/v1/basins``: per-basin hindcasts, satellite observations and time series."""

from __future__ import annotations

from datetime import date
from functools import lru_cache

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Response

from afriflood.datasets.cube import HORIZONS, MAX_LEAD
from afriflood.service.model import ForecastModel
from afriflood.service.store import (
    Basin,
    BasinNotFoundError,
    BasinStore,
    Settings,
    encode_prob,
    encode_u8,
)

router = APIRouter(prefix="/v1/basins", tags=["basins"])
DISCLAIMER = (
    "Research hindcast. Not an official warning: confirm with local authorities."
)


@lru_cache(maxsize=1)
def get_store() -> BasinStore:
    return BasinStore(Settings.from_env())


def reset_store() -> None:
    """Forget the cached store and models (tests, or after training)."""
    get_store.cache_clear()
    _model.cache_clear()
    _predict.cache_clear()


def _basin(basin_id: str) -> Basin:
    try:
        return get_store().get(basin_id)
    except BasinNotFoundError as error:
        raise HTTPException(404, f"unknown basin {basin_id!r}") from error


@lru_cache(maxsize=16)
def _model(basin_id: str) -> tuple[ForecastModel, dict] | None:
    import json

    d = get_store().settings.model_dir / basin_id
    if not (d / "model.pt").exists():
        return None
    card = (
        json.loads((d / "card.json").read_text()) if (d / "card.json").exists() else {}
    )
    return ForecastModel.load(d / "model.pt"), card


@lru_cache(maxsize=256)
def _predict(basin_id: str, day: int) -> dict[str, np.ndarray]:
    model, _ = _model(basin_id)
    return model.predict(get_store().get(basin_id), day)


def _issue_day(b: Basin, when: date | None) -> int:
    lo, hi = b.issue_range
    when = when or hi
    if not lo <= when <= hi:
        raise HTTPException(
            422,
            f"date must be between {lo.isoformat()} and {hi.isoformat()} for this basin",
        )
    return b.day_index(when)


def _cacheable(response: Response) -> None:
    # hindcasts on past dates never change for a given model: let browsers cache them
    response.headers["Cache-Control"] = "public, max-age=3600"


@router.get("")
def list_basins() -> dict:
    store = get_store()
    out = []
    for bid in store.available():
        d = store.describe(bid)
        m = store.settings.model_dir / bid / "model.pt"
        d["model_available"] = m.exists()
        out.append(d)
    return {"basins": out, "disclaimer": DISCLAIMER}


@router.get("/{basin_id}")
def basin_detail(basin_id: str) -> dict:
    _basin(basin_id)
    d = get_store().describe(basin_id, load=True)
    m = _model(basin_id)
    d["model"] = m[1] if m else None
    d["disclaimer"] = DISCLAIMER
    return d


@router.get("/{basin_id}/forecast")
def basin_forecast(
    basin_id: str,
    response: Response,
    issued: date | None = Query(None, description="Issue date (default: latest)"),
) -> dict:
    """Flood probability grids for the 1/3/7-day windows after the issue date."""
    b = _basin(basin_id)
    if _model(basin_id) is None:
        raise HTTPException(
            503,
            f"no trained model for {basin_id!r}: run `afriflood train --basin {basin_id}`",
        )
    day = _issue_day(b, issued)
    p = _predict(basin_id, day)
    rain3 = b.rain_window(day, 3)
    _cacheable(response)
    H, W = b.shape
    return {
        "basin": basin_id,
        "issued": b.date_of(day).isoformat(),
        "grid": {**b.meta["grid"], "height": H, "width": W},
        "encoding": "uint8 base64, row-major from the north-west corner, value/255",
        "rain_3d_max_mm": float(np.nanmax(rain3)) if np.isfinite(rain3).any() else None,
        "rain_3d_mean_mm": (
            float(np.nanmean(rain3)) if np.isfinite(rain3).any() else None
        ),
        "horizons": [
            {
                "days": h,
                "valid_until": b.date_of(day + h).isoformat(),
                "probability": encode_prob(p["mean"][k]),
                "lower": encode_prob(p["lower"][k]),
                "upper": encode_prob(p["upper"][k]),
                "max": float(p["mean"][k].max()),
                "mean": float(p["mean"][k].mean()),
                "cells_above_10pct": int((p["mean"][k] >= 0.1).sum()),
                "cells_above_50pct": int((p["mean"][k] >= 0.5).sum()),
            }
            for k, h in enumerate(HORIZONS)
        ],
        "uncertainty_status": "experimental",
        "disclaimer": DISCLAIMER,
    }


@router.get("/{basin_id}/observations")
def basin_observations(
    basin_id: str,
    response: Response,
    issued: date | None = Query(None),
    days: int = Query(MAX_LEAD, ge=1, le=MAX_LEAD),
) -> dict:
    """What each satellite saw in the ``days`` after the issue date (the truth check)."""
    b = _basin(basin_id)
    day = _issue_day(b, issued)
    out = {}
    for s in b.sensors:
        f, o = b.window(s, day, days)
        out[s] = {
            "flood": encode_u8(f),
            "observed": encode_u8(o),
            "observed_share": float(o.mean()),
            "flood_cells": int(f.sum()),
            "acquisitions": b.acquisitions(s, day, days),
        }
    rain3 = b.rain_window(day, 3)
    _cacheable(response)
    return {
        "basin": basin_id,
        "issued": b.date_of(day).isoformat(),
        "rain_3d_mean_mm": (
            float(np.nanmean(rain3)) if np.isfinite(rain3).any() else None
        ),
        "window_days": days,
        "sensors": out,
    }


@router.get("/{basin_id}/layers/rivers")
def basin_rivers(basin_id: str, response: Response) -> dict:
    b = _basin(basin_id)
    _cacheable(response)
    return {"basin": basin_id, "rivers": encode_u8(b.rivers())}


@router.get("/{basin_id}/timeseries")
def basin_timeseries(
    basin_id: str,
    response: Response,
    start: date | None = Query(None),
    end: date | None = Query(None),
) -> dict:
    """Daily basin-mean rain and the share of the basin each sensor observed / flagged."""
    b = _basin(basin_id)
    ts = b.timeseries
    dates = ts["dates"]
    i0 = 0 if start is None else max(0, b.day_index(start))
    i1 = len(dates) if end is None else min(len(dates), b.day_index(end) + 1)
    if i1 <= i0:
        raise HTTPException(422, "empty date range")
    _cacheable(response)
    return {k: (v[i0:i1] if isinstance(v, list) else v) for k, v in ts.items()}
