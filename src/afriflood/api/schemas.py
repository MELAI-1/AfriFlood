"""Public response contracts for forecast artifacts."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

HorizonDays = Literal[1, 3, 7]


class RiskCell(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cell_id: str = Field(min_length=1)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    probability: float = Field(ge=0, le=1)
    lower_bound: float = Field(ge=0, le=1)
    upper_bound: float = Field(ge=0, le=1)
    exposed_population: int | None = Field(default=None, ge=0)
    at_risk_roads_km: float | None = Field(default=None, ge=0)
    uncertainty_status: Literal["validated", "experimental", "unavailable"]

    @model_validator(mode="after")
    def bounds_contain_probability(self) -> RiskCell:
        if self.lower_bound > self.upper_bound:
            raise ValueError("lower_bound must not exceed upper_bound")
        if not self.lower_bound <= self.probability <= self.upper_bound:
            raise ValueError("probability must lie within its reported interval")
        return self


class HorizonForecast(BaseModel):
    model_config = ConfigDict(extra="forbid")

    horizon_days: HorizonDays
    valid_date: date
    cells: list[RiskCell]


class ForecastArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issued_at: datetime
    model_version: str = Field(min_length=1)
    region: str = Field(min_length=1)
    source_manifest_version: str = Field(min_length=1)
    forecasts: list[HorizonForecast]

    @model_validator(mode="after")
    def has_unique_horizons(self) -> ForecastArtifact:
        horizons = [forecast.horizon_days for forecast in self.forecasts]
        if len(horizons) != len(set(horizons)):
            raise ValueError("forecast horizons must be unique")
        return self
