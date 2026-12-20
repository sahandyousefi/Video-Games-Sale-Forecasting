import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from vgsales import __version__
from vgsales.cli import main, models, selection, serving, tuning
from vgsales.config import load_config
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import prepare_dataset
from vgsales.models.registry import is_available
from vgsales.tracking import (
    Tracker,
    finite_metrics,
    flatten_params,
    log_holdout_scores,
    log_tuning_result,
    mlflow_available,
    model_requirements,
)
from vgsales.tuning.search import TuningResult

N_TITLES = "900"


class RecordingTracker(Tracker):
    """Tracker that keeps every call in memory."""

    enabled = True

    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []
        self._active: list[dict[str, Any]] = []

    @contextmanager
    def run(
        self,
        name: str,
        tags: Mapping[str, Any] | None = None,
        nested: bool = False,
    ) -> Iterator[Tracker]:
        record = {
            "id": f"run{len(self.runs)}",
            "name": name,
            "tags": dict(tags or {}),
            "nested": nested,
            "parent": self._active[-1]["id"] if self._active else None,
            "params": {},
            "metrics": [],
            "texts": {},
            "artifacts": [],
            "models": [],
        }
        self.runs.append(record)
        self._active.append(record)
        try:
            yield self
        finally:
            self._active.pop()

    @property
    def run_id(self) -> str | None:
        return self._active[-1]["id"] if self._active else None

    def log_params(self, params: Mapping[str, Any], prefix: str = "") -> None:
        self._active[-1]["params"].update(flatten_params(params, prefix))

    def log_metrics(self, metrics: Mapping[str, Any], step: int | None = None) -> None:
        self._active[-1]["metrics"].append((step, finite_metrics(metrics)))

    def log_artifact(self, path: str | Path, directory: str | None = None) -> None:
        self._active[-1]["artifacts"].append((Path(path).name, directory))

    def log_text(self, text: str, artifact_file: str) -> None:
        self._active[-1]["texts"][artifact_file] = text

    def log_model(
        self,
        model: Any,
        X: pd.DataFrame,
        *,
        registered_model: str | None = None,
        requirements: Sequence[str] | None = None,
        tags: Mapping[str, Any] | None = None,
    ) -> str | None:
        self._active[-1]["models"].append(
            {
                "model": model,
                "n_rows": len(X),
                "registered_model": registered_model,
                "requirements": list(requirements or []),
                "tags": dict(tags or {}),
            }
        )
        return None if registered_model is None else "1"

    def named(self, name: str) -> dict[str, Any]:
        return next(record for record in self.runs if record["name"] == name)


def steps(record: Mapping[str, Any], key: str) -> list[tuple[int | None, float]]:
    return [(step, values[key]) for step, values in record["metrics"] if key in values]


def latest(record: Mapping[str, Any]) -> dict[str, float]:
    values: dict[str, float] = {}
    for _, logged in record["metrics"]:
        values.update(logged)
    return values


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> RecordingTracker:
    tracker = RecordingTracker()
    for module in (models, selection, serving, tuning):
        monkeypatch.setattr(module, "make_tracker", lambda config: tracker)
    return tracker


def write_config(tmp_path: Path, extra: str = "") -> Path:
    path = tmp_path / "tracked.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        f"output:\n  model_dir: {tmp_path / 'models'}\n"
        f"  tuned_dir: {tmp_path / 'tuned'}\n" + extra,
        encoding="utf-8",
    )
    return path


def test_evaluate_logs_a_parent_run_and_one_run_per_model(
    recorder: RecordingTracker, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config, reports = write_config(tmp_path), tmp_path / "reports"
    argv = ["evaluate", "--config", str(config), "--synthetic", N_TITLES]
    argv += ["--models", "global_median", "ridge", "--report-dir", str(reports)]
    assert main(argv) == 0
    assert "MLflow run run0 in experiment vgsales" in capsys.readouterr().out

    assert [r["name"] for r in recorder.runs] == [
        "evaluate",
        "cv global_median",
        "cv ridge",
    ]
    parent, ridge = recorder.named("evaluate"), recorder.named("cv ridge")
    assert parent["tags"] == {
        "command": "evaluate",
        "source": "synthetic",
        "version": __version__,
    }
    assert not parent["nested"]
    assert parent["params"]["seed"] == "3"
    assert parent["params"]["split.cv_folds"] == "3"
    assert int(parent["params"]["dataset.development.n_rows"]) > 0
    assert "paired_tests.csv" in parent["texts"]
    assert sorted(parent["artifacts"]) == [
        ("cv_comparison.md", "reports"),
        ("cv_metrics.json", "reports"),
    ]

    assert ridge["nested"]
    assert ridge["parent"] == parent["id"]
    assert ridge["tags"]["model"] == "ridge"
    assert ridge["params"] == {"model.alpha": "1.0"}
    record = json.loads((reports / "cv_metrics.json").read_text(encoding="utf-8"))
    assert record["metadata"]["mlflow_run_id"] == parent["id"]
    per_fold = [fold["rmsle"] for fold in record["models"]["ridge"]["per_fold"]]
    logged = steps(ridge, "fold_rmsle")
    assert [step for step, _ in logged] == [0, 1, 2]
    assert [value for _, value in logged] == pytest.approx(per_fold)
    summary = latest(ridge)
    assert summary["rmsle_mean"] == pytest.approx(np.mean(per_fold))
    assert {"rmsle_std", "rmsle_pooled", "r2_log_pooled"} <= set(summary)
    folds = pd.read_csv(pd.io.common.StringIO(ridge["texts"]["cv_folds.csv"]))
    assert folds["rmsle"].to_list() == pytest.approx(per_fold)


def test_train_logs_holdout_scores_and_registers_the_model(
    recorder: RecordingTracker, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_config(tmp_path)
    assert main(["train", "--config", str(config), "--synthetic", N_TITLES]) == 0
    out = capsys.readouterr().out
    assert "registered vgsales version 1" in out
    assert "MLflow run run0" in out

    run = recorder.named("train ridge")
    artifact = joblib.load(tmp_path / "models" / "ridge.joblib")
    assert artifact["mlflow_run_id"] == run["id"]
    assert run["tags"]["command"] == "train"
    assert run["params"]["model.alpha"] == "1.0"
    scores = latest(run)
    for subset, values in artifact["holdout_scores"].items():
        for metric, value in values.items():
            assert scores[f"holdout_{subset}_{metric}"] == pytest.approx(value)
    (logged,) = run["models"]
    assert logged["model"] is not None
    assert logged["registered_model"] == "vgsales"
    assert (
        f"scikit-learn=={metadata.version('scikit-learn')}" in (logged["requirements"])
    )
    assert logged["tags"]["source"] == "synthetic"
    assert logged["tags"]["holdout_rmsle"] == pytest.approx(
        artifact["holdout_scores"]["all"]["rmsle"]
    )
    dataset = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=int(N_TITLES)), seed=3),
        load_config(config),
    )
    assert logged["n_rows"] == len(dataset.development()[0])


def test_train_without_a_registered_model_only_logs_it(
    recorder: RecordingTracker, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_config(tmp_path, "tracking:\n  registered_model: null\n")
    argv = ["train", "--config", str(config), "--synthetic", N_TITLES]
    assert main([*argv, "--model", "global_median"]) == 0
    assert "registered" not in capsys.readouterr().out
    (logged,) = recorder.named("train global_median")["models"]
    assert logged["registered_model"] is None


def test_bundle_logs_its_calibration_and_holdout_coverage(
    recorder: RecordingTracker, tmp_path: Path
) -> None:
    config, output = write_config(tmp_path), tmp_path / "bundle.joblib"
    argv = ["bundle", "--config", str(config), "--synthetic", N_TITLES]
    assert main([*argv, "--output", str(output)]) == 0
    run = recorder.named("bundle ridge")
    assert run["tags"]["command"] == "bundle"
    values = latest(run)
    assert values["quantile"] > 0
    assert 0 <= values["holdout_all_coverage"] <= 1
    assert {"holdout_all_rmsle", "holdout_all_interval_score_log"} <= set(values)
    assert run["artifacts"] == [("bundle.joblib", "bundle")]


def test_tune_logs_trials_and_best_parameters(
    recorder: RecordingTracker, tmp_path: Path
) -> None:
    pytest.importorskip("optuna")
    if not is_available("lightgbm"):
        pytest.skip("lightgbm is not installed")
    extra = (
        "models:\n  params:\n    lightgbm:\n      n_estimators: 30\n"
        "      early_stopping_rounds: 10\n"
        "tuning:\n  n_startup_trials: 2\n"
    )
    config, tuned = write_config(tmp_path, extra), tmp_path / "tuned"
    argv = ["tune", "--config", str(config), "--synthetic", N_TITLES]
    argv += ["--model", "lightgbm", "--n-trials", "3", "--output-dir", str(tuned)]
    assert main(argv) == 0

    run = recorder.named("tune lightgbm")
    assert run["tags"]["model"] == "lightgbm"
    saved = yaml.safe_load((tuned / "lightgbm.yaml").read_text(encoding="utf-8"))
    assert saved["metadata"]["mlflow_run_id"] == run["id"]
    params = run["params"].items()
    best = {key[5:]: value for key, value in params if key.startswith("best.")}
    assert best == {key: str(value) for key, value in saved["params"].items()}
    assert run["params"]["models.params.lightgbm.n_estimators"] == "30"
    assert latest(run)["best_rmsle"] == pytest.approx(saved["objective"]["value"])
    assert latest(run)["n_trials"] == 3
    fold_scores = steps(run, "best_fold_rmsle")
    assert [value for _, value in fold_scores] == pytest.approx(
        saved["objective"]["fold_scores"]
    )
    trials = steps(run, "trial_rmsle")
    assert len(trials) == saved["search"]["n_complete"]
    assert {step for step, _ in trials} <= {0, 1, 2}
    assert ("lightgbm.yaml", "tuned") in run["artifacts"]
    assert "trials.csv" in run["texts"]


def test_log_tuning_result_skips_trials_without_an_objective() -> None:
    trials = pd.DataFrame(
        {
            "number": [0, 1, 2],
            "state": ["complete", "pruned", "complete"],
            "value": [0.6, np.nan, 0.5],
            "partial_value": [0.6, 0.9, 0.5],
            "n_folds": [2, 1, 2],
            "seconds": [1.0, 0.4, 1.1],
            "num_leaves": [15, 63, 31],
        }
    )
    result = TuningResult(
        name="lightgbm",
        metric="rmsle",
        direction="minimize",
        best_params={"num_leaves": 31},
        best_value=0.5,
        best_fold_scores=(0.55, 0.45),
        fixed_params={"n_estimators": 100},
        folds=pd.DataFrame({"fold": [0, 1]}),
        seed=3,
        trials=trials,
    )
    tracker = RecordingTracker()
    with tracker.run("tune"):
        log_tuning_result(tracker, result)
        log_holdout_scores(tracker, {"all": {"rmsle": 0.7}, "uncensored": {}})
    (run,) = tracker.runs
    assert run["params"] == {"fixed.n_estimators": "100", "best.num_leaves": "31"}
    assert steps(run, "trial_rmsle") == [(0, 0.6), (2, 0.5)]
    assert steps(run, "best_fold_rmsle") == [(0, 0.55), (1, 0.45)]
    values = latest(run)
    assert (values["n_trials"], values["n_complete"], values["n_pruned"]) == (3, 2, 1)
    assert values["holdout_all_rmsle"] == 0.7


def test_model_requirements_pin_installed_libraries() -> None:
    pinned = model_requirements()
    assert f"numpy=={metadata.version('numpy')}" in pinned
    assert all("==" in item for item in pinned)
    assert model_requirements("not-an-installed-library") == pinned
    assert model_requirements(None, "not-an-installed-library") == pinned
    # Libraries named twice, or already among the core libraries, appear once.
    assert model_requirements("scikit-learn", "scikit-learn") == pinned
    if find_spec("lightgbm") is not None:
        with_lightgbm = model_requirements("lightgbm", "lightgbm")
        assert len(with_lightgbm) == len(pinned) + 1


@pytest.mark.skipif(not mlflow_available(), reason="mlflow is not installed")
def test_mlflow_records_runs_and_registers_versions(tmp_path: Path) -> None:
    import mlflow

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    extra = (
        f"tracking:\n  enabled: true\n  tracking_uri: {uri}\n"
        f"  experiment: unit\n  artifact_location: {(tmp_path / 'art').as_uri()}\n"
    )
    config = write_config(tmp_path, extra)
    common = ["--config", str(config), "--synthetic", N_TITLES]
    assert main(["evaluate", *common, "--models", "global_median", "ridge"]) == 0
    assert main(["train", *common]) == 0
    assert main(["train", *common]) == 0

    client = mlflow.MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("unit")
    runs = client.search_runs([experiment.experiment_id])
    by_name: dict[str, list[Any]] = {}
    for run in runs:
        by_name.setdefault(run.info.run_name, []).append(run)
    names = ["cv global_median", "cv ridge", "evaluate", "train ridge"]
    assert sorted(by_name) == names
    parent = by_name["evaluate"][0]
    ridge = by_name["cv ridge"][0]
    assert ridge.data.tags["mlflow.parentRunId"] == parent.info.run_id
    assert ridge.data.tags["source"] == "synthetic"
    history = client.get_metric_history(ridge.info.run_id, "fold_rmsle")
    assert sorted(m.step for m in history) == [0, 1, 2]
    assert len(by_name["train ridge"]) == 2

    versions = client.search_model_versions("name='vgsales'")
    assert sorted(int(v.version) for v in versions) == [1, 2]
    first = client.get_model_version("vgsales", "1")
    assert first.tags["model"] == "ridge"
    assert first.tags["source"] == "synthetic"
    assert {first.run_id} <= {run.info.run_id for run in by_name["train ridge"]}

    loaded = mlflow.sklearn.load_model("models:/vgsales/2")
    saved = joblib.load(tmp_path / "models" / "ridge.joblib")
    dataset = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=int(N_TITLES)), seed=3),
        load_config(config),
    )
    X_test, _ = dataset.holdout()
    np.testing.assert_allclose(loaded.predict(X_test), saved["model"].predict(X_test))
