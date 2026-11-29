"""FastAPI application that serves a model bundle.

Endpoints:

- ``GET /health``: the model, versions, nominal coverage and release years
  of the loaded bundle.
- ``POST /predict``: the point forecast and central prediction interval of
  one planned release (:class:`vgsales.serving.schemas.ReleaseRequest`).

Field types and ranges are checked by the request schema, and FastAPI
answers malformed requests with status 422. Requests that pass the schema
but that the bundle rejects, for example a title that is empty after text
normalisation, are also answered with 422 and the reason.

The application is built around one bundle loaded at start-up. With
uvicorn, ``create_app`` serves a bundle already in memory, and
``app_from_env`` loads the bundle named by the ``VGSALES_BUNDLE``
environment variable (``uvicorn --factory vgsales.serving.api:app_from_env``).
FastAPI and uvicorn are installed with ``pip install "vgsales[serve]"``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

import pandas as pd
from fastapi import FastAPI, HTTPException

from vgsales import __version__
from vgsales.serving.bundle import ModelBundle
from vgsales.serving.schemas import (
    Forecast,
    HealthResponse,
    PredictResponse,
    ReleaseRequest,
)

BUNDLE_VARIABLE: Final = "VGSALES_BUNDLE"
# The name of the 422 constant differs across Starlette releases.
UNPROCESSABLE: Final = 422


def _forecasts(bundle: ModelBundle, requests: list[ReleaseRequest]) -> list[Forecast]:
    frame = pd.DataFrame([request.model_dump() for request in requests])
    try:
        features = bundle.build_features(frame)
    except ValueError as error:
        raise HTTPException(status_code=UNPROCESSABLE, detail=str(error)) from error
    predicted = bundle.predict_features(features)
    nominal = 1.0 - bundle.alpha
    forecasts = []
    for position, row in enumerate(predicted.itertuples(index=False)):
        unseen = bundle.features.unseen(features.iloc[[position]])
        forecasts.append(
            Forecast(
                prediction=row.prediction,
                lower=row.lower,
                upper=row.upper,
                nominal_coverage=nominal,
                unseen_categories=unseen,
            )
        )
    return forecasts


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

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            service_version=__version__,
            model=bundle.model_name,
            bundle_version=bundle.version,
            created=bundle.created,
            nominal_coverage=1.0 - bundle.alpha,
            fitting_years=list(bundle.features.release_years),
            calibration_years=list(bundle.calibration_years),
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: ReleaseRequest) -> PredictResponse:
        (forecast,) = _forecasts(bundle, [request])
        return PredictResponse(
            model=bundle.model_name,
            bundle_version=bundle.version,
            forecast=forecast,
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
