# Prediction service for a model bundle written by `vgsales bundle`.
#
# The bundle is not part of the image. It is mounted at runtime (make
# docker-run), and the service loads the file named by VGSALES_BUNDLE. Bundles
# are pickled, so they must be built with the library versions of the image:
# `make docker-bundle` fits one inside the image. Boosting models need the gbm
# extras (make docker-build EXTRAS=serve,gbm).
#
# VGSALES_FORECAST_LOG names a file to which the service appends its forecasts.
# It is unset by default and must lie on a mounted volume, since the container
# file system is lost with the container (make docker-run LOG_DIR=logs).

ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS build
ARG EXTRAS=serve
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[${EXTRAS}]"

FROM python:${PYTHON_VERSION}-slim
# OpenMP runtime loaded by LightGBM and XGBoost.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin vgsales
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VGSALES_BUNDLE=/app/models/bundle.joblib
WORKDIR /app
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "--factory", "vgsales.serving.api:app_from_env", "--host", "0.0.0.0", "--port", "8000"]
