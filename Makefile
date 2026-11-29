PYTHON ?= python

MODEL ?= lightgbm

.PHONY: install install-all lint format test check evaluate train bundle series intervals explain tune clean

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

series:
	$(PYTHON) -m vgsales series

intervals:
	$(PYTHON) -m vgsales intervals

explain:
	$(PYTHON) -m vgsales explain

tune:
	$(PYTHON) -m vgsales tune --model $(MODEL)

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist src/*.egg-info
