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
from vgsales.serving.api import BUNDLE_VARIABLE, app_from_env, create_app
from vgsales.serving.bundle import ModelBundle, fit_bundle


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
    assert body["nominal_coverage"] == pytest.approx(0.9)
    assert body["fitting_years"] == list(bundle.features.release_years)
    assert body["calibration_years"] == list(bundle.calibration_years)


def test_predict_matches_the_bundle(client: TestClient, bundle: ModelBundle) -> None:
    body = release(bundle)
    response = client.post("/predict", json=body)
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"] == "ridge"
    assert payload["bundle_version"] == bundle.version
    forecast = payload["forecast"]
    expected = bundle.predict(pd.DataFrame([body])).iloc[0]
    for key in ("prediction", "lower", "upper"):
        assert forecast[key] == pytest.approx(expected[key])
    assert forecast["lower"] <= forecast["prediction"] <= forecast["upper"]
    assert forecast["nominal_coverage"] == pytest.approx(0.9)
    assert forecast["unseen_categories"] == {}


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
    locations = [error["loc"] for error in response.json()["detail"]]
    assert ["body", field] in locations


def test_missing_fields_are_rejected(client: TestClient, bundle: ModelBundle) -> None:
    body = release(bundle)
    del body["console"]
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    assert ["body", "console"] in [e["loc"] for e in response.json()["detail"]]


def test_bundle_rejections_are_unprocessable(
    client: TestClient, bundle: ModelBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reject(self: ModelBundle, requests: pd.DataFrame) -> pd.DataFrame:
        raise ValueError("title is missing in rows [0]")

    monkeypatch.setattr(ModelBundle, "build_features", reject)
    response = client.post("/predict", json=release(bundle))
    assert response.status_code == 422
    assert response.json()["detail"] == "title is missing in rows [0]"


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
