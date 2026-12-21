PYTHON ?= python

MODEL ?= lightgbm

IMAGE ?= vgsales:latest
# Extras installed in the image; serving a boosting model needs serve,gbm.
EXTRAS ?= serve
BUNDLE ?= models/ridge_bundle.joblib
# Extra arguments of `vgsales bundle` in docker-bundle, e.g. --model lightgbm.
BUNDLE_ARGS ?=
PORT ?= 8000
UV ?= uv
UPGRADE ?=
# Directory mounted for the forecast log in docker-run; empty runs without one.
LOG_DIR ?=
FORECAST_LOG ?= logs/forecasts.jsonl

# `make reproduce` runs the pipeline on data.raw_path and writes the reports
# to REPORT_DIR. SYNTHETIC=<n_titles> runs it on the synthetic generator
# instead, and keeps its models apart from those fitted on the real data.
# TUNED=--tuned applies the parameters saved by `make tune MODEL=...`.
SYNTHETIC ?=
REPORT_DIR ?= reports
MODEL_DIR ?= models
CHAMPION ?= ridge
TUNED ?=
SOURCE_ARGS = $(if $(SYNTHETIC),--synthetic $(SYNTHETIC)) --report-dir $(REPORT_DIR)
DOCKER_LOG_ARGS = $(if $(LOG_DIR),--user "$$(id -u):$$(id -g)" \
	-v "$(abspath $(LOG_DIR)):/app/logs" \
	-e VGSALES_FORECAST_LOG=/app/logs/forecasts.jsonl)
MODEL_PREFIX = $(MODEL_DIR)/$(if $(SYNTHETIC),synthetic_)$(MODEL)

.PHONY: install install-all lint format test check evaluate train bundle serve reconcile series intervals slate decisions events simulate explain drift recency seeds monotone censoring tune reproduce constraints docker-build docker-check docker-bundle docker-run clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

install-all:
	$(PYTHON) -m pip install -e ".[dev,all]"

lint:
	ruff check .
	ruff format --check .
	mypy

format:
	ruff check --fix .
	ruff format .

test:
	$(PYTHON) -m pytest

check: lint test

evaluate:
	$(PYTHON) -m vgsales evaluate

train:
	$(PYTHON) -m vgsales train

bundle:
	$(PYTHON) -m vgsales bundle

serve:
	$(PYTHON) -m vgsales serve

# Scores the forecasts logged by the service with the extract at data.raw_path.
reconcile:
	$(PYTHON) -m vgsales reconcile --log $(FORECAST_LOG)

series:
	$(PYTHON) -m vgsales series

intervals:
	$(PYTHON) -m vgsales intervals

slate:
	$(PYTHON) -m vgsales slate

decisions:
	$(PYTHON) -m vgsales decisions

events:
	$(PYTHON) -m vgsales events

# Coverage simulation of the conformal methods; reads no extract and writes
# to the simulation subdirectory of output.report_dir.
simulate:
	$(PYTHON) -m vgsales simulate

explain:
	$(PYTHON) -m vgsales explain

drift:
	$(PYTHON) -m vgsales drift

recency:
	$(PYTHON) -m vgsales recency

seeds:
	$(PYTHON) -m vgsales seeds

monotone:
	$(PYTHON) -m vgsales monotone

censoring:
	$(PYTHON) -m vgsales censoring

tune:
	$(PYTHON) -m vgsales tune --model $(MODEL)

# Full pipeline in the order of docs/methodology.md, ending with an index of
# the reports. Needs the extras of every step: make install-all.
reproduce:
	$(PYTHON) -m vgsales evaluate $(TUNED) $(SOURCE_ARGS)
	$(PYTHON) -m vgsales recency $(TUNED) $(SOURCE_ARGS)
	$(PYTHON) -m vgsales ablation --model $(MODEL) $(TUNED) $(SOURCE_ARGS)
	$(PYTHON) -m vgsales monotone $(TUNED) $(SOURCE_ARGS)
	$(PYTHON) -m vgsales censoring $(TUNED) $(SOURCE_ARGS)
	$(PYTHON) -m vgsales train --model $(MODEL) $(TUNED) \
		--output $(MODEL_PREFIX).joblib $(SOURCE_ARGS)
	$(PYTHON) -m vgsales challenge --champion $(CHAMPION) --challenger $(MODEL) \
		$(TUNED) $(SOURCE_ARGS)
	$(PYTHON) -m vgsales seeds $(TUNED) $(SOURCE_ARGS)
	$(PYTHON) -m vgsales intervals --scale-links $(SOURCE_ARGS)
	$(PYTHON) -m vgsales slate $(SOURCE_ARGS)
	$(PYTHON) -m vgsales decisions $(SOURCE_ARGS)
	$(PYTHON) -m vgsales events $(SOURCE_ARGS)
	$(PYTHON) -m vgsales bundle --model $(MODEL) $(TUNED) \
		--output $(MODEL_PREFIX)_bundle.joblib $(SOURCE_ARGS)
	$(PYTHON) -m vgsales explain --holdout $(TUNED) $(SOURCE_ARGS)
	$(PYTHON) -m vgsales series $(SOURCE_ARGS)
	$(PYTHON) -m vgsales drift --bundle $(MODEL_PREFIX)_bundle.joblib $(SOURCE_ARGS)
	$(PYTHON) -m vgsales index --report-dir $(REPORT_DIR)

# Resolves the versions installed in the service image. Needs uv. Versions
# already in the file are kept unless UPGRADE=--upgrade is given.
constraints:
	$(UV) pip compile pyproject.toml --extra serve --extra gbm \
		--python-version 3.12 --python-platform linux \
		--annotation-style line --custom-compile-command "make constraints" \
		$(UPGRADE) --quiet --output-file constraints/service.txt

docker-build:
	docker build --build-arg EXTRAS=$(EXTRAS) -t $(IMAGE) .

docker-check:
	docker run --rm $(IMAGE) vgsales environment --constraints /app/constraints.txt

# Fits the bundle inside the image so that it unpickles with the image's
# library versions. Reads data/ and configs/, writes models/ and reports/.
docker-bundle:
	mkdir -p $(dir $(BUNDLE)) reports
	docker run --rm --user "$$(id -u):$$(id -g)" \
		-v "$(CURDIR)/configs:/app/configs:ro" \
		-v "$(CURDIR)/data:/app/data:ro" \
		-v "$(abspath $(dir $(BUNDLE))):/app/models" \
		-v "$(CURDIR)/reports:/app/reports" -e VGSALES_BUNDLE_KEY \
		$(IMAGE) vgsales bundle --config configs/default.yaml \
		--output /app/models/$(notdir $(BUNDLE)) $(BUNDLE_ARGS)

docker-run:
	$(if $(LOG_DIR),mkdir -p $(LOG_DIR))
	docker run --rm -p $(PORT):8000 $(DOCKER_LOG_ARGS) -e VGSALES_BUNDLE_KEY \
		-v "$(abspath $(BUNDLE)):/app/models/bundle.joblib:ro" \
		-v "$(abspath $(BUNDLE)).manifest.json:/app/models/bundle.joblib.manifest.json:ro" \
		$(IMAGE)

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist src/*.egg-info
