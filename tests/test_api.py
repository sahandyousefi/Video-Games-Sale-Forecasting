import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

import vgsales.cli as cli
from vgsales import __version__
from vgsales.config import config_from_dict
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import prepare_dataset
from vgsales.serving.api import (
    BUNDLE_VARIABLE,
    LOG_VARIABLE,
    REQUEST_ID_HEADER,
    app_from_env,
    create_app,
)
from vgsales.serving.bundle import InvalidRequest, ModelBundle, fit_bundle
from vgsales.serving.forecast_log import ForecastLog


@pytest.fixture(scope="module")
def bundle() -> ModelBundle:
    config = config_from_dict({"seed": 3, "split": {"min_train_years": 5}})
    raw = make_synthetic(SyntheticSpec(n_titles=900), seed=3)
    dataset = prepare_dataset(raw, config)
    X, y = dataset.development()
    return fit_bundle("ridge", config, X, y, dataset.reference)


@pytest.fixture(scope="module")
def client(bundle: ModelBundle) -> TestClient:
    return TestClient(create_app(bundle))


@pytest.fixture(scope="module")
def updated(bundle: ModelBundle) -> ModelBundle:
    config = config_from_dict({"seed": 3, "split": {"min_train_years": 5}})
    raw = make_synthetic(SyntheticSpec(n_titles=900), seed=3)
    X_test, y_test = prepare_dataset(raw, config).holdout()
    for year in (2020, 2021):
        rows = (X_test["release_year"] == year).to_numpy()
        sales = np.asarray(y_test)[rows]
        bundle = bundle.update_level(X_test.loc[rows], sales, gamma=0.5)
    return bundle


def release(bundle: ModelBundle, **changes: Any) -> dict[str, Any]:
    seen = bundle.features.categories
    body = {
        "title": "Orbit Harvest",
        "console": seen["console"][0],
        "genre": seen["genre"][0],
        "publisher": seen["publisher"][0],
        "developer": seen["developer"][0],
        "release_date": "2023-11-14",
        "critic_score": 8.1,
    }
    return {**body, **changes}


def test_health_describes_the_bundle(client: TestClient, bundle: ModelBundle) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service_version"] == __version__
    assert body["model"] == "ridge"
    assert body["interval_method"] == "conformal"
    assert body["nominal_coverage"] == pytest.approx(0.9)
    assert body["fitting_years"] == list(bundle.features.release_years)
    assert body["calibration_years"] == list(bundle.calibration_years)
    assert body["working_level"] == pytest.approx(0.1)
    assert (body["level_history"], body["level_bound"]) == ([], None)
    assert body["data_fingerprint"] is None
    digests = {"data": "a" * 64, "config": "b" * 64}
    traced = dataclasses.replace(bundle, metadata={"fingerprints": digests})
    body = TestClient(create_app(traced)).get("/health").json()
    assert (body["data_fingerprint"], body["config_fingerprint"]) == (
        "a" * 64,
        "b" * 64,
    )
    assert body["environment"] is None
    record = {"python": "3.12.1", "platform": "Linux x86_64", "libraries": {}}
    traced = dataclasses.replace(
        bundle,
        metadata={
            "fingerprints": {**digests, "environment": "c" * 64},
            "environment": record,
        },
    )
    body = TestClient(create_app(traced)).get("/health").json()
    assert body["environment_fingerprint"] == "c" * 64
    assert body["environment"] == record


def test_health_returns_the_history_of_levels(
    updated: ModelBundle, client: TestClient
) -> None:
    body = TestClient(create_app(updated)).get("/health").json()
    assert body["working_level"] == pytest.approx(updated.level)
    assert [step["release_year"] for step in body["level_history"]] == [2020, 2021]
    first, second = body["level_history"]
    assert first["level"] == pytest.approx(0.1)
    assert second["level"] == pytest.approx(first["next_level"])
    assert second["next_level"] == pytest.approx(updated.level)
    assert body["level_bound"] == pytest.approx(updated.level_bound())
    payload = {"title": "Orbit Harvest", "console": "PS4", "genre": "Action"}
    payload["release_date"] = "2023-11-14"
    served = TestClient(create_app(updated)).post("/predict", json=payload).json()
    nominal = client.post("/predict", json=payload).json()
    assert served["forecast"]["prediction"] == pytest.approx(
        nominal["forecast"]["prediction"]
    )
    assert served["forecast"]["half_width"] == pytest.approx(updated.quantile)


def test_predict_matches_the_bundle(client: TestClient, bundle: ModelBundle) -> None:
    body = release(bundle)
    response = client.post("/predict", json=body)
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"] == "ridge"
    assert payload["bundle_version"] == bundle.version
    assert payload["interval_method"] == "conformal"
    forecast = payload["forecast"]
    expected = bundle.predict(pd.DataFrame([body])).iloc[0]
    for key in ("prediction", "lower", "upper"):
        assert forecast[key] == pytest.approx(expected[key])
    assert forecast["lower"] <= forecast["prediction"] <= forecast["upper"]
    assert forecast["nominal_coverage"] == pytest.approx(0.9)
    assert forecast["half_width"] == pytest.approx(bundle.quantile)
    assert (forecast["category"], forecast["pooled"], forecast["scale"]) == (
        None,
        None,
        None,
    )
    assert forecast["unseen_categories"] == {}


@pytest.fixture(scope="module")
def mondrian_and_normalized() -> dict[str, ModelBundle]:
    settings = {"calibration_years": 6, "min_group_size": 10, "scale_folds": None}
    config = config_from_dict(
        {"seed": 3, "split": {"min_train_years": 5}, "intervals": settings}
    )
    raw = make_synthetic(SyntheticSpec(n_titles=900), seed=3)
    dataset = prepare_dataset(raw, config)
    X, y = dataset.development()
    return {
        method: fit_bundle("ridge", config, X, y, dataset.reference, method=method)
        for method in ("mondrian", "normalized")
    }


def test_forecasts_state_the_calibration_of_their_interval(
    mondrian_and_normalized: dict[str, ModelBundle],
) -> None:
    mondrian = mondrian_and_normalized["mondrian"]
    client = TestClient(create_app(mondrian))
    assert client.get("/health").json()["interval_method"] == "mondrian"
    fitted = mondrian.model.regressor_
    calibrated = fitted.group_quantiles_.index
    own = calibrated[0]
    pooled = next(g for g in fitted.group_sizes_.index if g not in calibrated)
    releases = [release(mondrian, genre=own), release(mondrian, genre=pooled)]
    payload = client.post("/predict/batch", json={"releases": releases}).json()
    assert payload["interval_method"] == "mondrian"
    first, second = payload["forecasts"]
    assert (first["category"], first["pooled"]) == (own, False)
    assert first["half_width"] == pytest.approx(fitted.group_quantiles_[own])
    assert (second["category"], second["pooled"]) == (pooled, True)
    assert second["half_width"] == pytest.approx(mondrian.quantile)
    assert first["scale"] is None

    normalized = mondrian_and_normalized["normalized"]
    payload = (
        TestClient(create_app(normalized))
        .post("/predict", json=release(normalized))
        .json()
    )
    assert payload["interval_method"] == "normalized"
    forecast = payload["forecast"]
    assert forecast["scale"] > 0.0
    assert forecast["half_width"] == pytest.approx(
        normalized.quantile * forecast["scale"]
    )
    upper = np.log1p(forecast["upper"]) - np.log1p(forecast["prediction"])
    assert upper == pytest.approx(forecast["half_width"])
    assert forecast["category"] is None


def test_optional_fields_and_unseen_categories(
    client: TestClient, bundle: ModelBundle
) -> None:
    body = release(bundle, publisher="Brand New Label", developer=None)
    del body["critic_score"]
    response = client.post("/predict", json=body)
    assert response.status_code == 200
    forecast = response.json()["forecast"]
    assert forecast["unseen_categories"] == {"publisher": ["Brand New Label"]}
    assert np.isfinite([forecast["prediction"], forecast["upper"]]).all()


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"critic_score": 10.5}, "critic_score"),
        ({"release_date": "2023-02-30"}, "release_date"),
        ({"genre": ""}, "genre"),
        ({"title": None}, "title"),
        ({"platform": "handheld"}, "platform"),
    ],
)
def test_malformed_requests_are_rejected(
    client: TestClient, bundle: ModelBundle, changes: dict[str, Any], field: str
) -> None:
    response = client.post("/predict", json=release(bundle, **changes))
    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error["field"] == field
    assert error["row"] is None
    assert error["message"]
    assert error["type"]


def test_missing_fields_are_rejected(client: TestClient, bundle: ModelBundle) -> None:
    body = release(bundle)
    del body["console"]
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error == {
        "field": "console",
        "row": None,
        "message": "Field required",
        "type": "missing",
    }


def test_bundle_rejections_name_the_field_and_row(
    client: TestClient, bundle: ModelBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reject(self: ModelBundle, requests: pd.DataFrame) -> pd.DataFrame:
        raise InvalidRequest("title", [1], "title is missing")

    monkeypatch.setattr(ModelBundle, "build_features", reject)
    body = {"releases": [release(bundle), release(bundle)]}
    response = client.post("/predict/batch", json=body)
    assert response.status_code == 422
    assert response.json() == {
        "detail": [
            {
                "field": "title",
                "row": 1,
                "message": "title is missing",
                "type": "invalid_request",
            }
        ]
    }
    single = client.post("/predict", json=release(bundle)).json()["detail"]
    assert single[0]["row"] is None


def test_other_bundle_errors_are_unprocessable(
    client: TestClient, bundle: ModelBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reject(self: ModelBundle, requests: pd.DataFrame) -> pd.DataFrame:
        raise ValueError("feature frame is missing columns: ['genre']")

    monkeypatch.setattr(ModelBundle, "build_features", reject)
    response = client.post("/predict", json=release(bundle))
    assert response.status_code == 422
    assert response.json()["detail"] == [
        {
            "field": None,
            "row": None,
            "message": "feature frame is missing columns: ['genre']",
            "type": "value_error",
        }
    ]


def test_batch_forecasts_releases_together(
    client: TestClient, bundle: ModelBundle
) -> None:
    consoles = bundle.features.categories["console"]
    releases = [
        release(bundle, console=consoles[0]),
        release(bundle, console=consoles[1], release_date="2024-06-01"),
        release(bundle, title="Second Title", publisher="Brand New Label"),
    ]
    response = client.post("/predict/batch", json={"releases": releases})
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"] == "ridge"
    forecasts = payload["forecasts"]
    expected = bundle.predict(pd.DataFrame(releases))
    assert len(forecasts) == len(releases)
    for forecast, (_, row) in zip(forecasts, expected.iterrows(), strict=True):
        assert forecast["prediction"] == pytest.approx(row["prediction"])
        assert forecast["upper"] == pytest.approx(row["upper"])
    assert [f["unseen_categories"] for f in forecasts] == [
        {},
        {},
        {"publisher": ["Brand New Label"]},
    ]
    features = bundle.build_features(pd.DataFrame(releases))
    # The 2023 launch cannot count the port released in 2024.
    assert features["n_platforms"].to_list() == [1, 2, 1]
    assert features["is_port"].to_list() == [0, 1, 0]


def test_batch_errors_carry_the_row(client: TestClient, bundle: ModelBundle) -> None:
    releases = [release(bundle), release(bundle, critic_score=11), release(bundle)]
    del releases[2]["genre"]
    response = client.post("/predict/batch", json={"releases": releases})
    assert response.status_code == 422
    errors = {(e["row"], e["field"]): e["type"] for e in response.json()["detail"]}
    assert errors == {(1, "critic_score"): "less_than_equal", (2, "genre"): "missing"}

    empty = client.post("/predict/batch", json={"releases": []}).json()["detail"]
    assert [(e["field"], e["row"], e["type"]) for e in empty] == [
        ("releases", None, "too_short")
    ]
    no_body = client.post("/predict/batch").json()["detail"]
    assert no_body[0]["field"] is None


def test_openapi_documents_the_error_schema(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    assert {"/health", "/predict", "/predict/batch"} <= set(spec["paths"])
    batch = spec["paths"]["/predict/batch"]["post"]["responses"]["422"]
    reference = batch["content"]["application/json"]["schema"]["$ref"]
    assert reference.endswith("/ErrorResponse")


def test_app_from_env_loads_the_bundle(
    bundle: ModelBundle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(BUNDLE_VARIABLE, raising=False)
    with pytest.raises(RuntimeError, match=BUNDLE_VARIABLE):
        app_from_env()
    monkeypatch.setenv(BUNDLE_VARIABLE, str(tmp_path / "missing.joblib"))
    with pytest.raises(FileNotFoundError):
        app_from_env()
    path = bundle.save(tmp_path / "bundle.joblib")
    monkeypatch.setenv(BUNDLE_VARIABLE, str(path))
    response = TestClient(app_from_env()).get("/health")
    assert response.json()["model"] == "ridge"


def test_serve_command_runs_uvicorn(
    bundle: ModelBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append((app, kw)))
    path = bundle.save(tmp_path / "bundle.joblib")
    argv = ["serve", "--bundle", str(path), "--host", "0.0.0.0", "--port", "9001"]
    assert cli.main(argv) == 0
    assert "serving ridge from" in capsys.readouterr().out
    ((app, options),) = calls
    assert app.state.bundle.model_name == "ridge"
    assert options == {"host": "0.0.0.0", "port": 9001, "log_level": "warning"}

    assert cli.main(["serve", "--bundle", str(tmp_path / "none.joblib")]) == 1
    assert "model bundle not found" in capsys.readouterr().err


def log_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_forecasts_are_logged_before_they_are_returned(
    updated: ModelBundle, tmp_path: Path
) -> None:
    path = tmp_path / "forecasts.jsonl"
    client = TestClient(create_app(updated, path))
    assert client.get("/health").json()["forecasts_logged"] is True
    single = client.post("/predict", json=release(updated))
    releases = [release(updated), release(updated, title="  Second   Title ")]
    batch = client.post("/predict/batch", json={"releases": releases})
    assert client.post("/predict", json={"title": "Orbit"}).status_code == 422

    first, *others = log_records(path)
    assert first["request_id"] == single.headers[REQUEST_ID_HEADER]
    assert {r["request_id"] for r in others} == {batch.headers[REQUEST_ID_HEADER]}
    assert [r["row"] for r in others] == [0, 1]
    assert first["endpoint"] == "/predict"
    assert first["request"] == release(updated)
    assert first["forecast"] == single.json()["forecast"]
    assert [r["forecast"] for r in others] == batch.json()["forecasts"]
    assert first["working_level"] == pytest.approx(updated.level)
    assert first["bundle"]["level_updates"] == 2


def test_without_a_log_nothing_is_recorded(
    client: TestClient, bundle: ModelBundle
) -> None:
    assert client.get("/health").json()["forecasts_logged"] is False
    response = client.post("/predict", json=release(bundle))
    assert REQUEST_ID_HEADER not in response.headers


def test_unrecorded_forecasts_are_not_returned(
    bundle: ModelBundle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(bundle, tmp_path / "forecasts.jsonl"))

    def fail(self: ForecastLog, data: bytes) -> None:
        raise OSError("no space left on device")

    monkeypatch.setattr(ForecastLog, "_write", fail)
    response = client.post("/predict", json=release(bundle))
    assert response.status_code == 503
    assert response.json()["detail"] == [
        {
            "field": None,
            "row": None,
            "message": "the forecast could not be recorded",
            "type": "forecast_log",
        }
    ]


def test_forecast_log_from_the_environment_and_the_command_line(
    bundle: ModelBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = bundle.save(tmp_path / "bundle.joblib")
    log = tmp_path / "logs" / "forecasts.jsonl"
    monkeypatch.setenv(BUNDLE_VARIABLE, str(path))
    monkeypatch.setenv(LOG_VARIABLE, str(log))
    assert TestClient(app_from_env()).post("/predict", json=release(bundle)).is_success
    assert len(log_records(log)) == 1

    uvicorn = pytest.importorskip("uvicorn")
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: apps.append(app))
    argv = ["serve", "--bundle", str(path), "--forecast-log"]
    assert cli.main([*argv, str(log)]) == 0
    assert f"logging forecasts to {log}" in capsys.readouterr().out
    assert apps[0].state.forecast_log.path == log
    assert cli.main([*argv, str(tmp_path)]) == 1
    assert "vgsales: error" in capsys.readouterr().err
