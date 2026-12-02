PYTHON ?= python

MODEL ?= lightgbm

IMAGE ?= vgsales:latest
# Extras installed in the image; serving a boosting model needs serve,gbm.
EXTRAS ?= serve
BUNDLE ?= models/ridge_bundle.joblib
# Extra arguments of `vgsales bundle` in docker-bundle, e.g. --model lightgbm.
BUNDLE_ARGS ?=
PORT ?= 8000

.PHONY: install install-all lint format test check evaluate train bundle serve series intervals explain drift recency tune docker-build docker-bundle docker-run clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

install-all:
	$(PYTHON) -m pip install -e ".[dev,all]"

lint:
	ruff check .
	ruff format --check .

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

series:
	$(PYTHON) -m vgsales series

intervals:
	$(PYTHON) -m vgsales intervals

explain:
	$(PYTHON) -m vgsales explain

drift:
	$(PYTHON) -m vgsales drift

recency:
	$(PYTHON) -m vgsales recency

tune:
	$(PYTHON) -m vgsales tune --model $(MODEL)

docker-build:
	docker build --build-arg EXTRAS=$(EXTRAS) -t $(IMAGE) .

# Fits the bundle inside the image so that it unpickles with the image's
# library versions. Reads data/ and configs/, writes models/ and reports/.
docker-bundle:
	mkdir -p $(dir $(BUNDLE)) reports
	docker run --rm --user "$$(id -u):$$(id -g)" \
		-v "$(CURDIR)/configs:/app/configs:ro" \
		-v "$(CURDIR)/data:/app/data:ro" \
		-v "$(abspath $(dir $(BUNDLE))):/app/models" \
		-v "$(CURDIR)/reports:/app/reports" \
		$(IMAGE) vgsales bundle --config configs/default.yaml \
		--output /app/models/$(notdir $(BUNDLE)) $(BUNDLE_ARGS)

docker-run:
	docker run --rm -p $(PORT):8000 \
		-v "$(abspath $(BUNDLE)):/app/models/bundle.joblib:ro" $(IMAGE)

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist src/*.egg-info
