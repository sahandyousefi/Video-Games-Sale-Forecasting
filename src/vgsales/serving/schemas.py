"""Request and response schemas of the prediction service.

A request describes one planned release with the attributes known before
its release date. The service validates the field types and ranges here;
the bundle then normalises the text as in cleaning and computes the
pre-release features (:mod:`vgsales.serving.bundle`). Sales are in millions
of units.

Every forecast states how its interval was calibrated: the half-width on
the modelling scale and, for a Mondrian bundle, the category of the release
and whether it fell back to the pooled quantile, or, for a normalized
bundle, the predicted residual scale. Responses name the interval method of
the bundle.

A batch holds up to :data:`MAX_BATCH` releases, forecast together, so that
the releases of one title on several consoles count each other in the
platform features. Every rejected request is answered with status 422 and an
:class:`ErrorResponse`: one :class:`ErrorDetail` per failed check, naming the
field and, in a batch, the position of the release.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_NAME_LENGTH = 300
MAX_BATCH = 1000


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


class BatchRequest(BaseModel):
    """Releases forecast together."""

    model_config = ConfigDict(extra="forbid")

    releases: list[ReleaseRequest] = Field(min_length=1, max_length=MAX_BATCH)


class Forecast(BaseModel):
    """Point forecast and central prediction interval of one release."""

    prediction: float = Field(ge=0.0, description="Lifetime sales forecast")
    lower: float = Field(ge=0.0, description="Lower bound of the interval")
    upper: float = Field(ge=0.0, description="Upper bound of the interval")
    nominal_coverage: float = Field(gt=0.0, lt=1.0)
    half_width: float = Field(
        ge=0.0,
        description="Half-width of the interval on the modelling scale of the "
        "bundle (log(1 + sales) for the log1p transform), before the bounds are "
        "mapped back to units and clipped at zero",
    )
    category: str | None = Field(
        default=None, description="Mondrian category of the release"
    )
    pooled: bool | None = Field(
        default=None,
        description="True when the Mondrian category had too few calibration "
        "rows and the pooled quantile applies",
    )
    scale: float | None = Field(
        default=None,
        gt=0.0,
        description="Predicted residual scale of a normalized interval",
    )
    unseen_categories: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Categories not seen during fitting; they are encoded "
        "like rare categories",
    )


class PredictResponse(BaseModel):
    """Response of ``POST /predict``."""

    model: str
    bundle_version: str
    interval_method: str
    forecast: Forecast


class BatchResponse(BaseModel):
    """Response of ``POST /predict/batch``, in the order of the releases."""

    model: str
    bundle_version: str
    interval_method: str
    forecasts: list[Forecast]


class ErrorDetail(BaseModel):
    """One failed check of a request."""

    field: str | None = Field(
        default=None, description="Dotted field name, or null for the whole body"
    )
    row: int | None = Field(
        default=None, description="Position of the release in a batch"
    )
    message: str
    type: str


class ErrorResponse(BaseModel):
    """Body of a 422 or 503 response."""

    detail: list[ErrorDetail]


class LevelStep(BaseModel):
    """One update of the working level of the bundle."""

    release_year: int = Field(description="Release year whose sales were scored")
    n: int = Field(ge=1, description="Releases of that year scored")
    level: float = Field(description="Working miscoverage of the scored intervals")
    miscoverage: float = Field(
        ge=0.0, le=1.0, description="Share of the releases outside their intervals"
    )
    gamma: float = Field(ge=0.0, description="Step size of the update")
    next_level: float = Field(description="Working miscoverage after the update")
    quantile: float = Field(description="Conformal quantile served at next_level")
    capped: bool = Field(
        description="True when the quantile at next_level was clipped to the "
        "calibration scores"
    )
    created: str


class HealthResponse(BaseModel):
    """Response of ``GET /health``.

    ``fitting_years`` spans the release years of all rows given to the
    bundle; the latest of them, ``calibration_years``, calibrate the
    interval and the earlier ones fit the point model.
    ``working_level`` is the miscoverage at which the intervals are served:
    the nominal ``1 - nominal_coverage`` until the bundle is updated with
    the observed sales of a later release year, and the level of the
    adaptive conformal rule afterwards. ``level_history`` lists those
    updates in order, and ``level_bound`` is the bound on the deviation of
    their mean miscoverage from the nominal level (null without updates).
    ``data_fingerprint`` and ``config_fingerprint`` are the SHA-256 digests
    of the extract and of the configuration the bundle was built from, and
    ``environment`` holds the Python and library versions of its fit with
    their digest ``environment_fingerprint``; all are null for bundles that
    do not record them. ``forecasts_logged`` is true when the service records
    its forecasts in a forecast log.
    """

    status: Literal["ok"] = "ok"
    service_version: str
    model: str
    bundle_version: str
    created: str
    interval_method: str
    nominal_coverage: float
    working_level: float
    level_history: list[LevelStep] = Field(default_factory=list)
    level_bound: float | None = None
    fitting_years: list[int]
    calibration_years: list[int]
    data_fingerprint: str | None = None
    config_fingerprint: str | None = None
    environment_fingerprint: str | None = None
    environment: dict[str, Any] | None = None
    forecasts_logged: bool = False
