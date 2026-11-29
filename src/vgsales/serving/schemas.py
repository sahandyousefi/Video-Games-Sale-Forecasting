"""Request and response schemas of the prediction service.

A request describes one planned release with the attributes known before
its release date. The service validates the field types and ranges here;
the bundle then normalises the text as in cleaning and computes the
pre-release features (:mod:`vgsales.serving.bundle`). Sales are in millions
of units.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_NAME_LENGTH = 300


class ReleaseRequest(BaseModel):
    """A planned release to forecast."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=MAX_NAME_LENGTH)
    console: str = Field(min_length=1, max_length=MAX_NAME_LENGTH)
    genre: str = Field(min_length=1, max_length=MAX_NAME_LENGTH)
    publisher: str | None = Field(default=None, max_length=MAX_NAME_LENGTH)
    developer: str | None = Field(default=None, max_length=MAX_NAME_LENGTH)
    release_date: date
    critic_score: float | None = Field(default=None, ge=0.0, le=10.0)


class Forecast(BaseModel):
    """Point forecast and central prediction interval of one release."""

    prediction: float = Field(ge=0.0, description="Lifetime sales forecast")
    lower: float = Field(ge=0.0, description="Lower bound of the interval")
    upper: float = Field(ge=0.0, description="Upper bound of the interval")
    nominal_coverage: float = Field(gt=0.0, lt=1.0)
    unseen_categories: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Categories not seen during fitting; they are encoded "
        "like rare categories",
    )


class PredictResponse(BaseModel):
    """Response of ``POST /predict``."""

    model: str
    bundle_version: str
    forecast: Forecast


class HealthResponse(BaseModel):
    """Response of ``GET /health``.

    ``fitting_years`` spans the release years of all rows given to the
    bundle; the latest of them, ``calibration_years``, calibrate the
    interval and the earlier ones fit the point model.
    """

    status: Literal["ok"] = "ok"
    service_version: str
    model: str
    bundle_version: str
    created: str
    nominal_coverage: float
    fitting_years: list[int]
    calibration_years: list[int]
