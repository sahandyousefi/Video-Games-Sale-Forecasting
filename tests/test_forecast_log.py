import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vgsales.config import config_from_dict
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import prepare_dataset
from vgsales.provenance import provenance
from vgsales.serving.bundle import ModelBundle, fit_bundle
from vgsales.serving.forecast_log import (
    LOG_FORMAT,
    ForecastLog,
    bundle_identity,
    utc_timestamp,
)

REQUEST = {"title": "Orbit Harvest", "console": "PS4", "release_date": "2023-11-14"}
FORECAST = {"prediction": 0.4, "lower": 0.1, "upper": 1.2, "nominal_coverage": 0.9}


@pytest.fixture(scope="module")
def bundle() -> ModelBundle:
    config = config_from_dict({"seed": 3, "split": {"min_train_years": 5}})
    raw = make_synthetic(SyntheticSpec(n_titles=600), seed=3)
    dataset = prepare_dataset(raw, config)
    X, y = dataset.development()
    metadata = provenance(dataset.fingerprint, config)
    return fit_bundle("ridge", config, X, y, dataset.reference, metadata=metadata)


def records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_records_hold_request_forecast_and_bundle(
    bundle: ModelBundle, tmp_path: Path
) -> None:
    log = ForecastLog(tmp_path / "logs" / "forecasts.jsonl", bundle)
    time = datetime(2023, 5, 2, 14, 30, tzinfo=timezone(timedelta(hours=2)))
    second = {**REQUEST, "console": "Pokémon Mini"}
    request_id = log.append(
        "/predict/batch", [REQUEST, second], [FORECAST, FORECAST], time=time
    )
    first, other = records(log.path)
    assert first["format"] == LOG_FORMAT
    assert first["request_id"] == other["request_id"] == request_id
    assert [(r["row"], r["n_rows"]) for r in (first, other)] == [(0, 2), (1, 2)]
    assert first["time"] == "2023-05-02T12:30:00.000Z"
    assert (first["endpoint"], first["request"]) == ("/predict/batch", REQUEST)
    assert other["request"]["console"] == "Pokémon Mini"
    assert first["forecast"] == FORECAST
    assert first["working_level"] == pytest.approx(0.1)
    assert first["bundle"] == bundle_identity(bundle)


def test_bundle_identity_holds_fingerprints_and_updates(bundle: ModelBundle) -> None:
    identity = bundle_identity(bundle)
    assert identity["model"] == "ridge"
    assert identity["fitting_years"] == list(bundle.features.release_years)
    assert identity["level_updates"] == 0
    assert identity["fingerprints"] == bundle.fingerprints
    X = bundle.build_features(
        make_synthetic(SyntheticSpec(n_titles=5), seed=1).assign(
            release_date="2022-03-01"
        )
    )
    updated = bundle.update_level(X, np.full(len(X), 0.2), gamma=0.1)
    assert bundle_identity(updated)["level_updates"] == 1
    assert bundle_identity(updated)["fingerprints"] == identity["fingerprints"]


def test_existing_records_are_kept(bundle: ModelBundle, tmp_path: Path) -> None:
    path = tmp_path / "forecasts.jsonl"
    first = ForecastLog(path, bundle).append("/predict", [REQUEST], [FORECAST])
    second = ForecastLog(path, bundle).append("/predict", [REQUEST], [FORECAST])
    assert first != second
    assert [record["request_id"] for record in records(path)] == [first, second]


def test_a_truncated_record_is_closed(bundle: ModelBundle, tmp_path: Path) -> None:
    path = tmp_path / "forecasts.jsonl"
    log = ForecastLog(path, bundle)
    log.append("/predict", [REQUEST], [FORECAST])
    with path.open("ab") as handle:
        handle.write(b'{"format": 1, "requ')
    last = log.append("/predict", [REQUEST], [FORECAST])
    lines = path.read_text().splitlines()
    assert len(lines) == 3
    assert json.loads(lines[2])["request_id"] == last


def test_concurrent_requests_do_not_mix(bundle: ModelBundle, tmp_path: Path) -> None:
    log = ForecastLog(tmp_path / "forecasts.jsonl", bundle)

    def send(_: int) -> str:
        return log.append("/predict/batch", [REQUEST] * 5, [FORECAST] * 5)

    with ThreadPoolExecutor(8) as pool:
        sent = list(pool.map(send, range(40)))
    written = records(log.path)
    assert len(written) == 200
    blocks = [written[i : i + 5] for i in range(0, 200, 5)]
    assert all(len({r["request_id"] for r in block}) == 1 for block in blocks)
    assert {block[0]["request_id"] for block in blocks} == set(sent)


def test_invalid_input_is_rejected(bundle: ModelBundle, tmp_path: Path) -> None:
    log = ForecastLog(tmp_path / "forecasts.jsonl", bundle)
    with pytest.raises(ValueError, match="one forecast for every release"):
        log.append("/predict", [REQUEST], [])
    with pytest.raises(ValueError, match="one forecast for every release"):
        log.append("/predict", [], [])
    with pytest.raises(ValueError):
        log.append("/predict", [REQUEST], [{"prediction": float("nan")}])
    with pytest.raises(ValueError, match="time zone"):
        utc_timestamp(datetime(2023, 1, 1))
    assert log.path.read_bytes() == b""
    with pytest.raises(OSError):
        ForecastLog(tmp_path, bundle)
