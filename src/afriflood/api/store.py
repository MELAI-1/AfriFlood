"""Load a validated, precomputed forecast artifact from a configured path."""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import ValidationError

from afriflood.api.schemas import ForecastArtifact


class ForecastUnavailableError(RuntimeError):
    """Raised when no validated forecast artifact is configured or readable."""


def load_forecast(path: Path | None = None) -> ForecastArtifact:
    """Load and validate a forecast artifact; never fabricate a fallback forecast."""
    configured_path = path or (
        Path(os.environ["AFRIFLOOD_FORECAST_PATH"])
        if os.environ.get("AFRIFLOOD_FORECAST_PATH")
        else None
    )
    if configured_path is None:
        raise ForecastUnavailableError("no forecast artifact is configured")
    try:
        payload = json.loads(configured_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ForecastUnavailableError(
            f"forecast artifact not found: {configured_path}"
        ) from error
    except json.JSONDecodeError as error:
        raise ForecastUnavailableError(
            f"forecast artifact contains invalid JSON: {configured_path}"
        ) from error
    try:
        return ForecastArtifact.model_validate(payload)
    except ValidationError as error:
        raise ForecastUnavailableError(
            f"forecast artifact failed schema validation: {error}"
        ) from error
