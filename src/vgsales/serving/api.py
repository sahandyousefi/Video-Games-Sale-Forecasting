"""FastAPI application that serves a model bundle.

Endpoints:

- ``GET /health``: the model, versions, interval method, nominal coverage,
  the working level of the intervals with the history of its adaptive
  updates, release years, the data, configuration and environment
  fingerprints, and the Python and library versions of the fit of the
  loaded bundle.
- ``POST /predict``: the point forecast and central prediction interval of
  one planned release (:class:`vgsales.serving.schemas.ReleaseRequest`),
  with the calibration applied to its interval.
- ``POST /predict/batch``: forecasts of up to
  :data:`vgsales.serving.schemas.MAX_BATCH` releases, in request order. The
  releases of a batch are featurised together, so a title launched on
  several consoles counts all of them in its platform features.

Every rejected request is answered with status 422 and a list of
:class:`vgsales.serving.schemas.ErrorDetail`, whether the check failed in
the request schema (field types and ranges) or in the bundle (for example a
title that is empty after text normalisation). In a batch, ``row`` is the
position of the release that failed.

The application is built around one bundle loaded at start-up. With
uvicorn, ``create_app`` serves a bundle already in memory, and
``app_from_env`` loads the bundle named by the ``VGSALES_BUNDLE``
environment variable (``uvicorn --factory vgsales.serving.api:app_from_env``).
FastAPI and uvicorn are installed with ``pip install "vgsales[serve]"``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from vgsales import __version__
from vgsales.provenance import CONFIG, DATA, ENVIRONMENT
from vgsales.serving.bundle import HALF_WIDTH, InvalidRequest, ModelBundle
from vgsales.serving.schemas import (
    BatchRequest,
    BatchResponse,
    ErrorDetail,
    ErrorResponse,
    Forecast,
    HealthResponse,
    LevelStep,
    PredictResponse,
    ReleaseRequest,
)

BUNDLE_VARIABLE: Final = "VGSALES_BUNDLE"
# The name of the 422 constant differs across Starlette releases.
UNPROCESSABLE: Final = 422
ERROR_RESPONSES: Final[dict[int | str, dict[str, Any]]] = {
    UNPROCESSABLE: {"model": ErrorResponse, "description": "Invalid request"}
}


def schema_errors(errors: Sequence[Any]) -> list[ErrorDetail]:
    """Translate pydantic validation errors into error details.

    Parameters
    ----------
    errors : sequence of dict
        Output of ``RequestValidationError.errors()``.

    Returns
    -------
    list of ErrorDetail
        One detail per error. The ``body`` prefix of the location is
        dropped, and in a batch the position of the release becomes ``row``.
    """
    details = []
    for error in errors:
        location = [part for part in error.get("loc", ()) if part != "body"]
        row = None
        in_batch = len(location) >= 2 and location[0] == "releases"
        if in_batch and isinstance(location[1], int):
            row, location = location[1], location[2:]
        field = ".".join(str(part) for part in location) or None
        details.append(
            ErrorDetail(
                field=field,
                row=row,
                message=str(error.get("msg", "invalid value")),
                type=str(error.get("type", "value_error")),
            )
        )
    return details


def _bundle_errors(error: ValueError, batch: bool) -> list[ErrorDetail]:
    if isinstance(error, InvalidRequest):
        return [
            ErrorDetail(
                field=error.column,
                row=row if batch else None,
                message=error.problem,
                type="invalid_request",
            )
            for row in error.rows
        ]
    return [ErrorDetail(message=str(error), type="value_error")]


def _interval_fields(terms: pd.Series) -> dict[str, Any]:
    fields: dict[str, Any] = {"half_width": float(terms[HALF_WIDTH])}
    if "category" in terms:
        fields["category"] = str(terms["category"])
        fields["pooled"] = bool(terms["pooled"])
    if "scale" in terms:
        fields["scale"] = float(terms["scale"])
    return fields


def _forecasts(
    bundle: ModelBundle, requests: Sequence[ReleaseRequest], batch: bool
) -> list[Forecast]:
    frame = pd.DataFrame([request.model_dump() for request in requests])
    try:
        features = bundle.build_features(frame)
    except ValueError as error:
        detail = [item.model_dump() for item in _bundle_errors(error, batch)]
        raise HTTPException(status_code=UNPROCESSABLE, detail=detail) from error
    predicted = bundle.predict_features(features)
    terms = bundle.interval_terms(features)
    unseen = bundle.features.unseen_mask(features)
    nominal = 1.0 - bundle.alpha
    forecasts = []
    for position, row in enumerate(predicted.itertuples(index=False)):
        flags = unseen.iloc[position]
        forecasts.append(
            Forecast(
                prediction=row.prediction,
                lower=row.lower,
                upper=row.upper,
                nominal_coverage=nominal,
                **_interval_fields(terms.iloc[position]),
                unseen_categories={
                    column: [str(features[column].iloc[position])]
                    for column in unseen.columns[flags.to_numpy()]
                },
            )
        )
    return forecasts


async def _schema_error_handler(
    request: Request, error: RequestValidationError
) -> JSONResponse:
    body = ErrorResponse(detail=schema_errors(error.errors()))
    return JSONResponse(status_code=UNPROCESSABLE, content=body.model_dump())


def create_app(bundle: ModelBundle) -> FastAPI:
    """Build the service around a loaded bundle.

    Parameters
    ----------
    bundle : ModelBundle
        Bundle that answers every request.

    Returns
    -------
    fastapi.FastAPI
        The application, with the bundle in ``app.state.bundle``.
    """
    app = FastAPI(
        title="vgsales",
        version=__version__,
        description="Pre-release forecasts of lifetime video game unit sales "
        "(millions of units) with conformal prediction intervals.",
    )
    app.state.bundle = bundle
    app.add_exception_handler(RequestValidationError, _schema_error_handler)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            service_version=__version__,
            model=bundle.model_name,
            bundle_version=bundle.version,
            created=bundle.created,
            interval_method=bundle.interval_method,
            nominal_coverage=1.0 - bundle.alpha,
            working_level=bundle.level,
            level_history=[
                LevelStep(**step.to_dict()) for step in bundle.level_history
            ],
            level_bound=bundle.level_bound(),
            fitting_years=list(bundle.features.release_years),
            calibration_years=list(bundle.calibration_years),
            data_fingerprint=bundle.fingerprints.get(DATA),
            config_fingerprint=bundle.fingerprints.get(CONFIG),
            environment_fingerprint=bundle.fingerprints.get(ENVIRONMENT),
            environment=bundle.environment or None,
        )

    @app.post("/predict", response_model=PredictResponse, responses=ERROR_RESPONSES)
    def predict(request: ReleaseRequest) -> PredictResponse:
        (forecast,) = _forecasts(bundle, [request], batch=False)
        return PredictResponse(
            model=bundle.model_name,
            bundle_version=bundle.version,
            interval_method=bundle.interval_method,
            forecast=forecast,
        )

    @app.post("/predict/batch", response_model=BatchResponse, responses=ERROR_RESPONSES)
    def predict_batch(request: BatchRequest) -> BatchResponse:
        return BatchResponse(
            model=bundle.model_name,
            bundle_version=bundle.version,
            interval_method=bundle.interval_method,
            forecasts=_forecasts(bundle, request.releases, batch=True),
        )

    return app


def app_from_env() -> FastAPI:
    """Build the service around the bundle at ``$VGSALES_BUNDLE``.

    Raises
    ------
    RuntimeError
        If the variable is not set.
    FileNotFoundError
        If the bundle does not exist.
    """
    path = os.environ.get(BUNDLE_VARIABLE)
    if not path:
        raise RuntimeError(f"set {BUNDLE_VARIABLE} to the path of a model bundle")
    return create_app(ModelBundle.load(Path(path)))
