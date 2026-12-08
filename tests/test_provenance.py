import dataclasses
import hashlib
import platform
from pathlib import Path

import pandas as pd
import pytest

from vgsales.config import config_from_dict, load_config
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import load_dataset, prepare_dataset, prepare_series
from vgsales.provenance import (
    CONFIG,
    DATA,
    ENVIRONMENT,
    SHORT_LENGTH,
    config_digest,
    environment,
    environment_differences,
    environment_digest,
    file_digest,
    fingerprints,
    frame_digest,
    library_version,
    provenance,
    short,
)


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return make_synthetic(SyntheticSpec(n_titles=300), seed=5)


def test_file_digest_is_the_sha256_of_the_bytes(tmp_path: Path) -> None:
    path = tmp_path / "extract.csv"
    path.write_bytes(b"title,console\nA,PS4\n")
    assert file_digest(path) == hashlib.sha256(b"title,console\nA,PS4\n").hexdigest()
    with pytest.raises(FileNotFoundError, match="not found"):
        file_digest(tmp_path / "missing.csv")


def test_frame_digest_equals_the_digest_of_the_written_csv(
    raw: pd.DataFrame, tmp_path: Path
) -> None:
    path = tmp_path / "extract.csv"
    raw.to_csv(path, index=False, lineterminator="\n")
    assert frame_digest(raw) == file_digest(path)
    assert len(frame_digest(raw)) == 64


def test_frame_digest_changes_with_any_value(raw: pd.DataFrame) -> None:
    changed = raw.copy()
    changed.loc[changed.index[0], "critic_score"] = 9.9
    assert frame_digest(changed) != frame_digest(raw)
    assert frame_digest(raw.copy()) == frame_digest(raw)


def test_config_digest_ignores_key_order_but_not_values() -> None:
    config = load_config()
    data = config.to_dict()
    reordered = dict(reversed(list(data.items())))
    assert config_digest(config) == config_digest(data) == config_digest(reordered)
    assert config_digest(dataclasses.replace(config, seed=7)) != config_digest(config)


def test_fingerprints_and_short_digests() -> None:
    config = load_config()
    digests = fingerprints("ab" * 32, config)
    assert digests == {DATA: "ab" * 32, CONFIG: config_digest(config)}
    assert fingerprints(None, config)[DATA] is None
    assert short("ab" * 32) == ("ab" * 32)[:SHORT_LENGTH]
    assert short(None) == "unknown"


def test_datasets_carry_the_digest_of_their_extract(
    raw: pd.DataFrame, tmp_path: Path
) -> None:
    config = load_config()
    assert prepare_dataset(raw, config).fingerprint == frame_digest(raw)
    assert prepare_dataset(raw, config, fingerprint="f" * 64).fingerprint == "f" * 64
    path = tmp_path / "extract.csv"
    raw.to_csv(path, index=False)
    assert load_dataset(config, path).fingerprint == file_digest(path)
    series = config_from_dict(
        {"series": {"by": ["genre"], "start": "2000-01-01", "min_titles": 3}}
    )
    assert prepare_series(raw, series).fingerprint == frame_digest(raw)


def test_environment_records_python_and_installed_libraries() -> None:
    record = environment()
    assert record["python"] == platform.python_version()
    assert record["platform"].startswith(platform.system())
    assert record["libraries"]["pandas"] == pd.__version__
    assert (
        "not-a-distribution"
        not in environment(("pandas", "not-a-distribution"))["libraries"]
    )
    assert library_version("not-a-distribution") is None
    assert environment() == record
    assert environment_digest(record) == environment_digest(
        dict(reversed(list(record.items())))
    )
    changed = {**record, "libraries": {**record["libraries"], "pandas": "0.1"}}
    assert environment_digest(changed) != environment_digest(record)


def test_environment_differences_compare_shared_libraries() -> None:
    recorded = {"python": "3.10.4", "libraries": {"numpy": "1.26.4", "shap": "0.44"}}
    current = {"python": "3.12.1", "libraries": {"numpy": "2.0.0", "torch": "2.3"}}
    assert environment_differences(recorded, current) == [
        "Python 3.10.4 -> 3.12.1",
        "numpy 1.26.4 -> 2.0.0",
    ]
    assert environment_differences(current, current) == []


def test_provenance_adds_the_environment_fingerprint() -> None:
    config = load_config()
    record = provenance("ab" * 32, config)
    assert record[ENVIRONMENT] == environment()
    assert record["fingerprints"] == {
        DATA: "ab" * 32,
        CONFIG: config_digest(config),
        ENVIRONMENT: environment_digest(environment()),
    }
