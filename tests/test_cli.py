import importlib.util
import json
import os
import pkgutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from vgsales import __version__, cli
from vgsales.cli import build_model, main
from vgsales.cli.app import COMMANDS
from vgsales.config import DEFAULT_CONFIG_PATH, config_from_dict, load_config
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import prepare_dataset
from vgsales.models.registry import is_available
from vgsales.models.student_t import DF_BOUNDS
from vgsales.models.target import SmearedTargetRegressor
from vgsales.models.weighting import RecencyWeightedRegressor
from vgsales.provenance import UNPINNED, file_digest, installed_versions
from vgsales.tuning.store import load_tuned, read_tuned

ROOT = DEFAULT_CONFIG_PATH.parents[1]
N_TITLES = "900"


@pytest.fixture
def small_config(tmp_path: Path) -> Path:
    path = tmp_path / "small.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        f"output:\n  model_dir: {tmp_path / 'models'}\n"
        f"  report_dir: {tmp_path / 'reports'}\n",
        encoding="utf-8",
    )
    return path


def test_evaluate_on_synthetic_data(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["evaluate", "--synthetic", N_TITLES]) == 0
    out = capsys.readouterr().out
    assert "source: synthetic" in out
    assert "scores describe the generator" in out
    for name in load_config().models.evaluate:
        assert name in out
    assert "rmsle_pooled" in out
    assert "paired Wilcoxon signed-rank tests of per-fold rmsle" in out
    assert "90% model confidence set by rmsle (2000 resamples of" in out


def test_evaluate_model_subset_and_custom_config(
    small_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["evaluate", "--config", str(small_config), "--synthetic", N_TITLES]
    assert main([*argv, "--models", "ridge"]) == 0
    out = capsys.readouterr().out
    assert "ridge" in out
    assert "group_median" not in out
    assert "model confidence set" not in out
    folds = out.split("folds:")[1].split("cross-validation scores")[0]
    assert len(folds.strip().splitlines()) == 1 + 3


def test_evaluate_censored_regression_on_recent_training_years(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, reports = tmp_path / "censored.yaml", tmp_path / "reports"
    path.write_text(
        "data:\n  censoring_window_years: 5\n"
        "split:\n  holdout_years: 1\n  cv_folds: 3\n  min_train_years: 5\n",
        encoding="utf-8",
    )
    argv = ["evaluate", "--config", str(path), "--synthetic", N_TITLES]
    argv += ["--models", "ridge", "tobit", "--report-dir", str(reports)]
    assert main(argv) == 0
    assert "tobit" in capsys.readouterr().out
    record = json.loads((reports / "cv_metrics.json").read_text(encoding="utf-8"))
    assert record["metadata"]["dataset"]["development"]["n_censored"] > 0
    ridge, tobit = (
        [fold["rmsle"] for fold in record["models"][name]["per_fold"]]
        for name in ("ridge", "tobit")
    )
    # Only the training years of the later folds reach into the window.
    assert tobit[0] == pytest.approx(ridge[0])
    assert tobit[-1] != pytest.approx(ridge[-1])


def test_evaluate_with_smearing_scores_both_retransformations(
    small_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["evaluate", "--config", str(small_config), "--synthetic", N_TITLES]
    assert main([*argv, "--models", "ridge", "--smearing"]) == 0
    out = capsys.readouterr().out
    assert "ridge+smearing" in out
    assert "naive and smeared forecasts" in out
    assert "total_ratio" in out


def test_evaluate_compares_combinations_with_their_components(
    small_config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = small_config.read_text(encoding="utf-8")
    small_config.write_text(
        text + "models:\n  evaluate: [group_median, ridge, combination_mean, "
        "combination_stacked]\n"
        + "combination:\n  components: [group_median, ridge]\n",
        encoding="utf-8",
    )
    reports = tmp_path / "combined"
    argv = ["evaluate", "--config", str(small_config), "--synthetic", N_TITLES]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    table = out.split("cross-validation scores")[1].split("paired Wilcoxon")[0]
    for name in ("group_median", "ridge", "combination_mean", "combination_stacked"):
        assert name in table
    record = json.loads((reports / "cv_metrics.json").read_text("utf-8"))
    models = record["models"]
    assert set(models) == {
        "group_median",
        "ridge",
        "combination_mean",
        "combination_stacked",
    }
    for name in ("combination_mean", "combination_stacked"):
        assert [row["val_start"] for row in models[name]["per_fold"]] == [
            row["val_start"] for row in models["ridge"]["per_fold"]
        ]
    assert "combination_stacked" in record["paired_tests"]["tests"]
    assert set(record["model_set"]["table"]) == set(models)
    assert record["model_set"]["metric"] == "rmsle"
    assert "stacked weights of combination_stacked by fold" in out
    assert "stacked weights of combination_mean" not in out
    weights = pd.DataFrame(record["combination_weights"])
    assert set(weights["model"]) == {"combination_stacked"}
    assert sorted(set(weights["fold"])) == [0, 1, 2]
    markdown = (reports / "cv_comparison.md").read_text("utf-8")
    assert "### combination_stacked" in markdown


def test_evaluate_skips_combinations_with_a_missing_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    original = importlib.util.find_spec

    def find_spec(name: str, *args: object) -> object:
        return None if name == "catboost" else original(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    path = tmp_path / "combined.yaml"
    path.write_text(
        "split:\n  cv_folds: 2\n"
        "models:\n  evaluate: [ridge, catboost, combination_mean]\n"
        "combination:\n  components: [ridge, catboost]\n",
        encoding="utf-8",
    )
    assert main(["evaluate", "--config", str(path), "--synthetic", N_TITLES]) == 0
    out = capsys.readouterr().out
    assert "skipped catboost: catboost is not installed" in out
    assert "skipped combination_mean: component catboost: catboost" in out


def test_smearing_needs_the_log1p_transform(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "identity.yaml"
    path.write_text("target:\n  transform: identity\n", encoding="utf-8")
    argv = ["evaluate", "--config", str(path), "--synthetic", N_TITLES]
    assert main([*argv, "--models", "ridge", "--smearing"]) == 1
    assert "smearing needs target.transform log1p" in capsys.readouterr().err


def test_train_applies_the_configured_smearing(
    small_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = small_config.read_text(encoding="utf-8")
    small_config.write_text(
        text + "target:\n  retransform: smearing\n", encoding="utf-8"
    )
    argv = ["train", "--config", str(small_config), "--synthetic", N_TITLES]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "smearing factor" in out
    model = joblib.load(small_config.parent / "models" / "ridge.joblib")["model"]
    assert isinstance(model, SmearedTargetRegressor)
    assert model.smearing_factor_ > 0


def test_train_saves_a_fitted_model(
    small_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["train", "--config", str(small_config), "--synthetic", N_TITLES]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "holdout scores of ridge" in out
    saved = small_config.parent / "models" / "ridge.joblib"
    assert saved.is_file()

    artifact = joblib.load(saved)
    assert artifact["name"] == "ridge"
    assert artifact["version"] == __version__
    assert artifact["source"] == "synthetic"
    assert set(artifact["holdout_scores"]) <= {"all", "uncensored"}

    config = load_config(small_config)
    raw = make_synthetic(SyntheticSpec(n_titles=int(N_TITLES)), seed=config.seed)
    X_test, _ = prepare_dataset(raw, config).holdout()
    pred = artifact["model"].predict(X_test)
    assert pred.shape == (len(X_test),)
    assert np.isfinite(pred).all()


def test_train_from_csv_with_explicit_model_and_output(
    small_config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "extract.csv"
    make_synthetic(SyntheticSpec(n_titles=int(N_TITLES)), seed=1).to_csv(
        csv, index=False
    )
    output = tmp_path / "out" / "median.joblib"
    argv = ["train", "--config", str(small_config), "--data", str(csv)]
    assert main([*argv, "--model", "group_median", "--output", str(output)]) == 0
    assert f"source: {csv}" in capsys.readouterr().out
    assert joblib.load(output)["name"] == "group_median"


def test_challenge_compares_the_champion_with_a_challenger(
    small_config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reports = tmp_path / "challenge"
    argv = ["challenge", "--config", str(small_config), "--synthetic", "1500"]
    argv += ["--champion", "group_median", "--challenger", "ridge"]
    assert main([*argv, "--n-resamples", "200", "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "ridge minus group_median, 200 replicates" in out
    assert "verdict on rmsle:" in out
    record = json.loads(
        (reports / "challenge_group_median_vs_ridge.json").read_text("utf-8")
    )
    assert record["subsets"]["all"]["n_resamples"] == 200
    assert set(record["subsets"]) <= {"all", "uncensored"}
    assert record["subsets"]["all"]["verdict"] in {
        "champion",
        "challenger",
        "inconclusive",
    }
    markdown = (reports / "challenge_group_median_vs_ridge.md").read_text("utf-8")
    assert "with seed 3" in markdown


def test_challenge_defaults_to_the_trained_model_as_champion(
    small_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = small_config.read_text(encoding="utf-8")
    small_config.write_text(
        text + "challenger:\n  challenger: group_median\n  n_resamples: 50\n",
        encoding="utf-8",
    )
    argv = ["challenge", "--config", str(small_config), "--synthetic", N_TITLES]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "group_median minus ridge, 50 replicates" in out
    assert not (small_config.parent / "reports").exists()
    argv += ["--challenger", "ridge"]
    assert main(argv) == 1
    assert "must be different models" in capsys.readouterr().err


def test_seeds_needs_seeded_and_available_models(
    small_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = ["seeds", "--config", str(small_config), "--synthetic", N_TITLES]
    assert main([*argv, "--models", "ridge"]) == 1
    assert "does not depend on a seed" in capsys.readouterr().err
    original = importlib.util.find_spec
    boosting = {"xgboost", "lightgbm", "catboost"}

    def find_spec(name: str, *args: object) -> object:
        return None if name in boosting else original(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    assert main(argv) == 1
    captured = capsys.readouterr()
    assert "skipped xgboost: xgboost is not installed" in captured.out
    assert "none of the configured seeded models is available" in captured.err
    assert main([*argv, "--models", "lightgbm"]) == 1
    assert "unavailable" in capsys.readouterr().err


def test_monotone_needs_boosting_models(
    small_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["monotone", "--config", str(small_config), "--synthetic", N_TITLES]
    assert main([*argv, "--models", "ridge"]) == 1
    assert "takes no monotone constraints" in capsys.readouterr().err


@pytest.mark.skipif(not is_available("lightgbm"), reason="lightgbm is not installed")
def test_monotone_compares_constrained_and_unconstrained_fits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "monotone.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "models:\n  params:\n    lightgbm:\n      n_estimators: 40\n"
        "      early_stopping_rounds: 10\n"
        "monotone:\n  models: [lightgbm]\n  n_grid: 8\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["monotone", "--config", str(path), "--synthetic", N_TITLES]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "rmsle without and with monotone constraints" in out
    assert "lightgbm unconstrained" in out
    record = json.loads((reports / "monotone_comparison.json").read_text("utf-8"))
    assert record["constraints"] == {"critic_score": 1}
    assert record["fixed"] == {"critic_missing": 0}
    assert len(record["folds"]) == 3
    table = record["models"]["lightgbm"]["table"]
    assert table["constrained"]["violating_rows"] == 0.0
    assert table["constrained"]["n_folds"] == 3
    assert len(record["models"]["lightgbm"]["violations"]) == 6
    markdown = (reports / "monotone_comparison.md").read_text("utf-8")
    assert markdown.startswith("# Monotone constraints")
    assert "critic_score non-decreasing" in markdown
    assert "with critic_missing at 0" in markdown


@pytest.mark.skipif(not is_available("lightgbm"), reason="lightgbm is not installed")
def test_seeds_reports_the_spread_across_seeds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "seeds.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "models:\n  params:\n    lightgbm:\n      n_estimators: 40\n"
        "      early_stopping_rounds: 10\n      subsample: 0.7\n"
        "      subsample_freq: 1\n"
        "stability:\n  models: [lightgbm]\n  n_seeds: 3\n  metric: mae_log\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["seeds", "--config", str(path), "--synthetic", N_TITLES]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "seeds: 3, 4, 5" in out
    assert "spread of mae_log and of the holdout forecasts" in out
    record = json.loads((reports / "seed_stability.json").read_text("utf-8"))
    assert record["seeds"] == [3, 4, 5]
    assert record["metric"] == "mae_log"
    assert len(record["folds"]) == 3
    row = record["table"]["lightgbm"]
    assert row["seed_sd"] > 0
    assert row["max_sd_log"] >= row["mean_sd_log"] > 0
    model = record["models"]["lightgbm"]
    assert len(model["fold_scores"]) == 3 * 3
    assert [r["seed"] for r in model["holdout_scores"]] == [3, 4, 5]
    markdown = (reports / "seed_stability.md").read_text("utf-8")
    assert "# Seed stability" in markdown
    assert "with the seeds 3, 4, 5" in markdown
    assert "| model | MAE log fold mean | Seed sd |" in markdown
    assert main([*argv, "--n-seeds", "2", "--models", "lightgbm"]) == 0
    assert "seeds: 3, 4\n" in capsys.readouterr().out


def test_ablation_reports_every_feature_group(
    small_config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reports = tmp_path / "ablation"
    argv = ["ablation", "--config", str(small_config), "--synthetic", N_TITLES]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "ablations of ridge (fold mean rmsle" in out
    for label in ("without platform", "without trend", "launch_day"):
        assert label in out
    record = json.loads((reports / "ablation_ridge.json").read_text("utf-8"))
    assert len(record["ablations"]) == 1 + 8 + 1
    assert len(record["folds"]) == 3
    assert (reports / "ablation_ridge.md").is_file()
    assert main([*argv, "--model", "group_median"]) == 1
    assert "does not use the configured features" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["evaluate", "--data", "missing.csv"], "not found"),
        (["evaluate", "--synthetic", N_TITLES, "--models", "xgb"], "unknown"),
        (["train", "--synthetic", "0"], "positive"),
    ],
)
def test_errors_are_reported_without_traceback(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(argv) == 1
    assert message in capsys.readouterr().err


def test_verbose_mode_raises_errors() -> None:
    with pytest.raises(FileNotFoundError):
        main(["evaluate", "--data", "missing.csv", "--verbose"])


def test_data_sources_are_mutually_exclusive() -> None:
    with pytest.raises(SystemExit):
        main(["evaluate", "--data", "a.csv", "--synthetic", "10"])


def test_build_model_uses_configured_parameters() -> None:
    config = config_from_dict({"models": {"params": {"ridge": {"alpha": 7.5}}}})
    assert build_model("ridge", config)[-1].alpha == 7.5


def test_environment_checks_the_installed_versions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["environment"]) == 0
    out = capsys.readouterr().out
    assert f"numpy          {np.__version__}" in out
    assert "environment fingerprint" in out

    versions = {k: v for k, v in installed_versions().items() if k not in UNPINNED}
    path = tmp_path / "constraints.txt"
    path.write_text("".join(f"{k}=={v}\n" for k, v in versions.items()))
    assert main(["environment", "--constraints", str(path)]) == 0
    assert "all installed versions match" in capsys.readouterr().out

    versions["numpy"] = "0.1"
    path.write_text("".join(f"{k}=={v}\n" for k, v in versions.items()))
    assert main(["environment", "--constraints", str(path)]) == 1
    assert f"numpy 0.1 -> {np.__version__}" in capsys.readouterr().out


def test_module_entry_point() -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    for module in ("vgsales", "vgsales.cli"):
        completed = subprocess.run(
            [sys.executable, "-m", module, "--version"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        assert completed.stdout.strip() == __version__


def test_every_command_module_is_registered(
    capsys: pytest.CaptureFixture[str],
) -> None:
    defined = set()
    for info in pkgutil.iter_modules(cli.__path__):
        if info.name in {"__main__", "app", "common"}:
            continue
        module = importlib.import_module(f"{cli.__name__}.{info.name}")
        defined |= {
            value
            for name, value in vars(module).items()
            if name.startswith("add_") and value.__module__ == module.__name__
        }
    assert defined == set(COMMANDS)
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    positions = [
        out.index(f"\n    {command.__name__.removeprefix('add_')} ")
        for command in COMMANDS
    ]
    assert positions == sorted(positions)


def test_reports_are_written_to_an_explicit_directory(
    small_config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reports = tmp_path / "reports"
    common = ["--config", str(small_config), "--synthetic", N_TITLES]
    assert main(["evaluate", *common, "--report-dir", str(reports)]) == 0
    assert main(["train", *common, "--report-dir", str(reports)]) == 0
    names = sorted(path.name for path in reports.iterdir())
    assert names == [
        "cv_comparison.md",
        "cv_metrics.json",
        "holdout_ridge.json",
        "holdout_ridge.md",
    ]
    assert "wrote" in capsys.readouterr().out


def test_synthetic_runs_skip_the_configured_report_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reports = tmp_path / "reports"
    config = tmp_path / "config.yaml"
    config.write_text(
        "split:\n  cv_folds: 3\n  min_train_years: 5\n"
        f"output:\n  report_dir: {reports}\n",
        encoding="utf-8",
    )
    assert main(["evaluate", "--config", str(config), "--synthetic", N_TITLES]) == 0
    assert not reports.exists()
    assert "wrote" not in capsys.readouterr().out


def test_csv_runs_write_to_the_configured_report_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reports = tmp_path / "reports"
    config = tmp_path / "config.yaml"
    config.write_text(
        "split:\n  cv_folds: 3\n  min_train_years: 5\n"
        f"output:\n  report_dir: {reports}\n",
        encoding="utf-8",
    )
    csv = tmp_path / "extract.csv"
    make_synthetic(SyntheticSpec(n_titles=int(N_TITLES)), seed=2).to_csv(
        csv, index=False
    )
    argv = ["evaluate", "--config", str(config), "--data", str(csv)]
    assert main([*argv, "--models", "global_median"]) == 0
    assert (reports / "cv_comparison.md").is_file()


def test_unavailable_configured_models_are_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original = importlib.util.find_spec

    def find_spec(name: str, *args: object) -> object:
        return None if name == "xgboost" else original(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    config = tmp_path / "config.yaml"
    config.write_text(
        "split:\n  cv_folds: 3\n  min_train_years: 5\n"
        "models:\n  evaluate: [global_median, xgboost]\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    common = ["evaluate", "--config", str(config), "--synthetic", N_TITLES]
    assert main([*common, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "skipped xgboost: xgboost is not installed" in out
    record = json.loads((reports / "cv_metrics.json").read_text(encoding="utf-8"))
    assert list(record["models"]) == ["global_median"]
    assert record["metadata"]["skipped_models"] == ["xgboost"]
    assert "not evaluated" in (reports / "cv_comparison.md").read_text("utf-8")

    assert main([*common, "--models", "xgboost"]) == 1
    assert "unavailable" in capsys.readouterr().err


@pytest.fixture
def series_config(tmp_path: Path) -> Path:
    path = tmp_path / "series.yaml"
    path.write_text(
        "seed: 3\nseries:\n  by: [genre]\n  min_titles: 5\n  horizon: 6\n"
        "  n_origins: 3\n  min_history: 60\n"
        "  models: [seasonal_naive, ses, ets, gru]\n  params:\n    gru:\n"
        "      input_length: 12\n      hidden_size: 4\n      max_epochs: 2\n"
        "      validation_months: 6\n",
        encoding="utf-8",
    )
    return path


def test_series_compares_forecasters_and_writes_reports(
    series_config: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original = importlib.util.find_spec

    def find_spec(name: str, *args: object) -> object:
        return None if name == "torch" else original(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    reports = tmp_path / "reports"
    argv = ["series", "--config", str(series_config), "--synthetic", "3000"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "skipped gru: PyTorch is not installed" in out
    assert "skill against seasonal_naive" in out
    assert "paired signed-rank tests of per-origin rmsle" in out
    record = json.loads((reports / "series_metrics.json").read_text("utf-8"))
    assert set(record["summary"]) == {"seasonal_naive", "ses", "ets"}
    assert len(record["origins"]) == 3
    assert record["metadata"]["skipped_models"] == ["gru"]
    markdown = (reports / "series_comparison.md").read_text("utf-8")
    assert "The data are synthetic" in markdown
    assert "## RMSLE by forecast step" in markdown

    assert main([*argv, "--models", "gru"]) == 1


def test_series_runs_the_gru(
    series_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("torch")
    argv = ["series", "--config", str(series_config), "--synthetic", "3000"]
    assert main([*argv, "--models", "seasonal_naive", "gru"]) == 0
    out = capsys.readouterr().out
    assert "gru" in out
    assert "wrote" not in out


@pytest.fixture
def tune_config(tmp_path: Path) -> Path:
    pytest.importorskip("optuna")
    if not is_available("lightgbm"):
        pytest.skip("lightgbm is not installed")
    path = tmp_path / "tune.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "models:\n  evaluate: [ridge, lightgbm]\n  train: lightgbm\n"
        "  params:\n    lightgbm:\n      n_estimators: 30\n"
        "      early_stopping_rounds: 10\n"
        "tuning:\n  n_trials: 4\n  n_startup_trials: 2\n"
        f"output:\n  tuned_dir: {tmp_path / 'tuned'}\n"
        f"  model_dir: {tmp_path / 'models'}\n",
        encoding="utf-8",
    )
    return path


def test_tuned_parameters_are_saved_and_applied(
    tune_config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tuned, reports = tmp_path / "tuned", tmp_path / "reports"
    common = ["--config", str(tune_config), "--synthetic", N_TITLES]
    argv = ["tune", *common, "--model", "lightgbm", "--output-dir", str(tuned)]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "search of lightgbm: 4 trials" in out
    assert "per-fold rmsle of the best configuration" in out
    assert sorted(path.name for path in reports.iterdir()) == [
        "tuning_lightgbm.json",
        "tuning_lightgbm.md",
    ]
    best = load_tuned("lightgbm", tuned)
    fold_scores = read_tuned(tuned / "lightgbm.yaml")["objective"]["fold_scores"]

    assert main(["evaluate", *common, "--tuned", "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert f"lightgbm: tuned parameters from {tuned / 'lightgbm.yaml'}" in out
    assert "ridge:" not in out
    record = json.loads((reports / "cv_metrics.json").read_text(encoding="utf-8"))
    assert record["metadata"]["tuned_params"] == {"lightgbm": best}
    per_fold = record["models"]["lightgbm"]["per_fold"]
    assert [fold["rmsle"] for fold in per_fold] == pytest.approx(fold_scores)

    assert main(["train", *common, "--tuned"]) == 0
    artifact = joblib.load(tmp_path / "models" / "lightgbm.joblib")
    assert artifact["tuned_params"] == best


def test_tune_on_synthetic_data_saves_only_to_an_explicit_dir(
    tune_config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    common = ["--config", str(tune_config), "--synthetic", N_TITLES]
    assert main(["tune", *common, "--model", "lightgbm", "--n-trials", "2"]) == 0
    out = capsys.readouterr().out
    assert "search of lightgbm: 2 trials" in out
    assert "saved" not in out
    assert not (tmp_path / "tuned").exists()

    assert main(["evaluate", *common, "--tuned", "--models", "lightgbm"]) == 0
    assert "lightgbm: no tuned parameters" in capsys.readouterr().out

    assert main(["tune", *common, "--model", "ridge"]) == 1
    assert "no search space for 'ridge'" in capsys.readouterr().err


@pytest.fixture
def interval_config(tmp_path: Path) -> Path:
    path = tmp_path / "intervals.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "intervals:\n  methods: [quantile, conformal]\n  point_model: ridge\n",
        encoding="utf-8",
    )
    return path


def test_intervals_compares_methods_and_writes_reports(
    interval_config: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original = importlib.util.find_spec

    def find_spec(name: str, *args: object) -> object:
        return None if name == "lightgbm" else original(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(interval_config), "--synthetic", N_TITLES]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "skipped quantile: lightgbm is not installed" in out
    assert "cross-validated central 90% intervals" in out
    assert "coverage by release year:" in out
    assert "PIT shares of the pooled out-of-fold rows:" in out
    bins = out.split("coverage by bin of the point forecast (lowest first):")[1]
    assert len(bins.strip().split("\n\n")[0].splitlines()) == 2 + 5
    assert "chi-square test of equal coverage across forecast bins:" in out
    backtests = out.split("misses in order of release month:")[1]
    assert "conformal" in backtests.split("\n\n")[0]
    folds = out.split("folds:")[1].split("cross-validated")[0]
    assert len(folds.strip().splitlines()) == 1 + 3
    assert "around ridge over the last 10 development years" in out
    years = out.split("adaptive conformal coverage by release year:")[1]
    assert len(years.strip().split("\n\n")[0].splitlines()) == 2 + 10

    record = json.loads((reports / "interval_metrics.json").read_text("utf-8"))
    assert list(record["methods"]) == ["conformal"]
    assert record["metadata"]["skipped_models"] == ["quantile"]
    markdown = (reports / "interval_comparison.md").read_text("utf-8")
    assert "not evaluated" in markdown
    assert "## Probabilistic calibration" in markdown
    assert record["methods"]["conformal"]["pit"]["test"]["dof"] == 3
    adaptive = record["adaptive"]
    methods = [row["method"] for row in adaptive["summary"]]
    assert methods == ["split", "aci_0.1", "aci_0.25", "aci_0.5"]
    assert len(adaptive["per_year"]) == 4 * 10
    assert "## Adaptive conformal intervals" in markdown
    assert len(record["coverage_by_forecast"]["bins"]) == 5
    assert "## Coverage by forecast range" in markdown
    assert [row["method"] for row in record["backtests"]] == ["conformal"]
    n_oof = sum(row["n"] for row in record["coverage_by_release_year"])
    assert record["backtests"][0]["n"] == n_oof
    assert "## Backtests of interval misses" in markdown
    has_figure = original("matplotlib") is not None
    assert (reports / "figures" / "interval_coverage.png").is_file() == has_figure
    assert ("## Reliability figure" in markdown) == has_figure

    assert main([*argv, "--methods", "quantile"]) == 1
    assert "unavailable" in capsys.readouterr().err


def test_intervals_adaptive_years(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "adaptive.yaml"
    base = (
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "intervals:\n  point_model: ridge\n"
    )
    path.write_text(base + "  adaptive_years: null\n", encoding="utf-8")
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(path), "--synthetic", N_TITLES]
    argv += ["--methods", "conformal"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    assert "adaptive conformal coverage" not in capsys.readouterr().out
    record = json.loads((reports / "interval_metrics.json").read_text("utf-8"))
    assert "adaptive" not in record

    path.write_text(
        base + "  adaptive_years: 4\n  adaptive_gammas: [1.0]\n", encoding="utf-8"
    )
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "over the last 4 development years" in out
    years = out.split("adaptive conformal coverage by release year:")[1]
    assert "split  aci_1" in years

    path.write_text(base + "  adaptive_years: 40\n", encoding="utf-8")
    assert main(argv) == 1
    assert "intervals.adaptive_years=40" in capsys.readouterr().err


def test_intervals_without_matplotlib_skip_the_figure(
    interval_config: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original = importlib.util.find_spec

    def find_spec(name: str, *args: object) -> object:
        return None if name == "matplotlib" else original(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(interval_config), "--synthetic", N_TITLES]
    assert main([*argv, "--methods", "conformal", "--report-dir", str(reports)]) == 0
    assert "skipped the reliability figure" in capsys.readouterr().out
    assert not (reports / "figures").exists()
    assert (reports / "interval_comparison.md").is_file()


def test_intervals_compare_mondrian_and_pooled_conformal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "mondrian.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "intervals:\n  point_model: ridge\n"
        "  mondrian_by: [platform_generation]\n  min_group_size: 10\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(path), "--synthetic", "2000"]
    argv += ["--methods", "conformal", "mondrian", "--report-dir", str(reports)]
    assert main(argv) == 0
    table = capsys.readouterr().out.split("intervals (sales")[1]
    assert "mondrian" in table and "conformal" in table
    record = json.loads((reports / "interval_metrics.json").read_text("utf-8"))
    assert list(record["methods"]) == ["conformal", "mondrian"]
    assert "90% model confidence set by interval_score_log" in table
    assert set(record["model_set"]["table"]) == {"conformal", "mondrian"}
    assert record["model_set"]["metric"] == "interval_score_log"
    generations = {
        row["platform_generation"] for row in record["coverage_by_generation"]
    }
    assert generations <= {"gen6", "gen7", "gen8", "gen9", "other"}
    markdown = (reports / "interval_comparison.md").read_text("utf-8")
    assert "categories: platform_generation" in markdown
    assert "## Coverage by console generation" in markdown
    assert "## Model confidence set" in markdown
    assert "interval score on the log scale" in markdown


def test_intervals_compare_group_conformal_with_mondrian(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "groups.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "intervals:\n  point_model: ridge\n  mondrian_by: [genre]\n"
        "  group_by: [genre, platform_generation]\n  group_forecast_bins: 2\n"
        "  min_group_size: 10\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(path), "--synthetic", "2000"]
    argv += ["--methods", "mondrian", "group_conformal", "--report-dir", str(reports)]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "groups of the calibration set by fold:" in out
    record = json.loads((reports / "interval_metrics.json").read_text("utf-8"))
    assert list(record["methods"]) == ["mondrian", "group_conformal"]
    folds = record["methods"]["group_conformal"]["per_fold"]
    assert all(fold["n_groups"] >= 2 for fold in folds)
    assert all(fold["unbounded_share"] == 0.0 for fold in folds)
    markdown = (reports / "interval_comparison.md").read_text("utf-8")
    assert "## Groups of the calibration set" in markdown
    assert "partitions: genre, platform_generation, 2 ranges of the point" in markdown


def test_intervals_report_the_calibration_weights(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "weighted.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "intervals:\n  point_model: ridge\n  weighted_C: 0.5\n"
        "  weighted_min_batch: 20\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(path), "--synthetic", "2000"]
    argv += ["--methods", "conformal", "weighted", "--report-dir", str(reports)]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "calibration weights by fold:" in out
    record = json.loads((reports / "interval_metrics.json").read_text("utf-8"))
    folds = record["methods"]["weighted"]["per_fold"]
    assert len(folds) == 3
    assert all(0 < fold["calibration_ess"] <= fold["n_calibration"] for fold in folds)
    assert all(0 <= fold["unbounded_share"] <= 1 for fold in folds)
    markdown = (reports / "interval_comparison.md").read_text("utf-8")
    assert "## Calibration weights" in markdown
    assert "with C = 0.5" in markdown
    assert "batches under 20 rows weighted equally" in markdown


def test_intervals_report_the_normalized_scale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "normalized.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "intervals:\n  point_model: ridge\n  scale_model: group_median\n"
        "  scale_folds: 2\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(path), "--synthetic", "2000"]
    argv += ["--methods", "conformal", "normalized", "weighted"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "interval scale by fold:" in out
    assert "calibration weights by fold:" in out
    record = json.loads((reports / "interval_metrics.json").read_text("utf-8"))
    folds = record["methods"]["normalized"]["per_fold"]
    assert all(fold["scale_spread"] >= 1 for fold in folds)
    assert all(0 <= fold["floored_share"] <= 1 for fold in folds)
    markdown = (reports / "interval_comparison.md").read_text("utf-8")
    assert "## Interval scale" in markdown
    assert "scale model: group_median, fitted on absolute residuals " in markdown
    assert "cross-fitted over 2 title folds" in markdown
    scale = markdown.split("## Interval scale")[1].split("## ")[0]
    assert "Scale P90/P10" in scale and "Effective size" not in scale


def test_intervals_compare_the_links_of_the_scale_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "links.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "intervals:\n  point_model: ridge\n  scale_model: ridge\n"
        "  adaptive_years: null\nmodel_set:\n  n_resamples: 200\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(path), "--synthetic", "2000"]
    argv += ["--methods", "conformal", "--scale-links"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "links of the scale model (pooled scores" in out
    assert "log link minus identity link by fold:" in out
    record = json.loads((reports / "interval_metrics.json").read_text("utf-8"))
    assert list(record["methods"]) == ["conformal"]
    rows = record["scale_links"]["summary"]
    assert [(row["method"], row["link"]) for row in rows] == [
        ("normalized", "identity"),
        ("normalized", "log"),
        ("conformal_distribution", "identity"),
        ("conformal_distribution", "log"),
    ]
    markdown = (reports / "interval_comparison.md").read_text("utf-8")
    section = markdown.split("## Link of the scale model")[1].split("\n## ")[0]
    assert "| conformal_distribution | log |" in section
    assert "p (titles)" in section

    path.write_text(
        path.read_text("utf-8").replace(
            "  scale_model: ridge\n",
            "  scale_model: ridge\n  conformal_distribution_scaled: false\n",
        ),
        encoding="utf-8",
    )
    assert main(argv) == 0
    links = capsys.readouterr().out.split("links of the scale model")[1]
    assert "normalized" in links and "conformal_distribution" not in links


def test_intervals_score_the_gaussian_distribution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "gaussian.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "intervals:\n  point_model: ridge\n  scale_model: ridge\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(path), "--synthetic", "2000"]
    argv += ["--methods", "conformal", "gaussian"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "crps_log_pooled" in out
    assert "continuous PIT shares of the predictive distributions:" in out
    assert "predictive scale by fold:" in out
    record = json.loads((reports / "interval_metrics.json").read_text("utf-8"))
    gaussian = record["methods"]["gaussian"]
    assert gaussian["summary"]["pooled"]["crps_log"] > 0
    assert gaussian["distribution_pit"]["test"]["name"] == "kolmogorov_smirnov"
    assert len(gaussian["distribution_pit"]["histogram"]) == 10
    assert "distribution_pit" not in record["methods"]["conformal"]
    assert all(fold["scale_factor"] > 0 for fold in gaussian["per_fold"])
    markdown = (reports / "interval_comparison.md").read_text("utf-8")
    assert "CRPS log pooled" in markdown
    section = markdown.split("## Predictive distributions")[1].split("## ")[0]
    assert "KS statistic" in section
    assert "| gaussian |" in section and "| conformal |" not in section
    assert "## Predictive scale" in markdown
    assert "- gaussian: Gaussian predictive distribution" in markdown
    assert "fitted on the log of the absolute residuals" in markdown
    assert "PIT shares on the quantile grid (20 bins, lowest first):" in out
    assert len(gaussian["grid_pit"]["levels"]) == 19
    assert gaussian["grid_pit"]["test"]["name"] == "chi_square"
    assert gaussian["summary"]["pooled"]["crps_grid_log"] > 0
    assert "## Quantile grid" in markdown
    assert "CRPS grid log pooled" in markdown
    assert "quantile-weighted CRPS on the grid, by part of the distribution:" in out
    assert gaussian["summary"]["pooled"]["crps_grid_upper_log"] > 0
    section = markdown.split("### Tails and centre")[1].split("## ")[0]
    assert "Upper tail share" in section
    assert "| gaussian |" in section and "| conformal |" not in section


def test_intervals_score_the_student_t_distribution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "student_t.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "intervals:\n  point_model: ridge\n  scale_model: ridge\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(path), "--synthetic", "2000"]
    argv += ["--methods", "gaussian", "student_t"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "predictive tails by fold:" in out
    record = json.loads((reports / "interval_metrics.json").read_text("utf-8"))
    student = record["methods"]["student_t"]
    assert student["summary"]["pooled"]["crps_log"] > 0
    assert student["distribution_pit"]["test"]["name"] == "kolmogorov_smirnov"
    low, high = DF_BOUNDS
    assert all(
        low <= fold["degrees_of_freedom"] <= high for fold in student["per_fold"]
    )
    markdown = (reports / "interval_comparison.md").read_text("utf-8")
    assert "## Predictive tails" in markdown
    assert "Degrees of freedom" in markdown
    assert "- student_t: Student-t predictive distribution" in markdown
    section = markdown.split("## Predictive distributions")[1].split("## ")[0]
    assert "| gaussian |" in section and "| student_t |" in section


def test_intervals_score_the_recalibrated_distribution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "recalibrated.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "intervals:\n  point_model: ridge\n  scale_model: ridge\n"
        "  recalibration_base: gaussian\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(path), "--synthetic", "2000"]
    argv += ["--methods", "gaussian", "recalibrated"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "recalibration map by fold:" in out
    record = json.loads((reports / "interval_metrics.json").read_text("utf-8"))
    method = record["methods"]["recalibrated"]
    assert method["summary"]["pooled"]["crps_grid_log"] > 0
    assert len(method["grid_pit"]["levels"]) == 19
    for fold in method["per_fold"]:
        assert 0.0 < fold["lower_level"] < fold["upper_level"] < 1.0
        assert 0.0 <= fold["pit_ks"] <= 1.0
    markdown = (reports / "interval_comparison.md").read_text("utf-8")
    assert "## Recalibration map" in markdown
    assert "Level of lower bound" in markdown
    assert "- recalibrated: parametric predictive distribution" in markdown
    assert "(base distribution: gaussian) (19 levels k / 20)" in markdown


def test_intervals_score_the_conformal_distribution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "conformal_distribution.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "intervals:\n  point_model: ridge\n  scale_model: ridge\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(path), "--synthetic", "2000"]
    argv += ["--methods", "conformal", "conformal_distribution"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "conformal predictive distribution by fold:" in out
    assert "continuous PIT shares of the predictive distributions:" in out
    record = json.loads((reports / "interval_metrics.json").read_text("utf-8"))
    method = record["methods"]["conformal_distribution"]
    assert method["summary"]["pooled"]["crps_grid_log"] > 0
    assert len(method["grid_pit"]["levels"]) == 19
    assert method["distribution_pit"]["test"]["name"] == "kolmogorov_smirnov"
    assert "distribution_pit" not in record["methods"]["conformal"]
    for fold in method["per_fold"]:
        assert fold["n_calibration"] >= 19
        assert fold["scale_spread"] >= 1.0
    markdown = (reports / "interval_comparison.md").read_text("utf-8")
    assert "## Conformal predictive distribution" in markdown
    assert "Median offset" in markdown
    assert "- conformal_distribution: split conformal predictive" in markdown
    assert (
        "(point model: ridge; residuals divided by the scale model ridge with "
        "identity link) (19 levels k / 20)"
    ) in markdown


def test_intervals_report_the_weights_of_the_quantile_average(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "quantile_average.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 2\n  min_train_years: 10\n"
        "intervals:\n  point_model: ridge\n  scale_model: ridge\n"
        "  average_components: [gaussian, conformal_distribution]\n"
        "  average_inner_folds: 2\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(path), "--synthetic", "2000"]
    argv += ["--methods", "gaussian", "quantile_average"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    assert "quantile average weights by fold:" in capsys.readouterr().out
    record = json.loads((reports / "interval_metrics.json").read_text("utf-8"))
    method = record["methods"]["quantile_average"]
    assert method["summary"]["pooled"]["crps_grid_log"] > 0
    for fold in method["per_fold"]:
        weights = [
            fold["weight_gaussian"],
            fold["weight_conformal_distribution"],
        ]
        assert min(weights) >= 0.0
        assert sum(weights) == pytest.approx(1.0)
    markdown = (reports / "interval_comparison.md").read_text("utf-8")
    assert "## Quantile average weights" in markdown
    assert "Weight of conformal_distribution" in markdown
    assert (
        "(components: gaussian, conformal_distribution; simplex weights that "
        "minimize the CRPS on the grid over out-of-fold quantiles of the latest 2 "
        "training years) (19 levels k / 20)"
    ) in markdown


@pytest.mark.skipif(not is_available("lightgbm"), reason="lightgbm is not installed")
def test_intervals_score_the_quantile_grid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fast = "{n_estimators: 60, early_stopping_rounds: 10}"
    path = tmp_path / "grid.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 2\n  min_train_years: 5\n"
        f"intervals:\n  alpha: 0.2\n  n_levels: 9\n  quantile_params: {fast}\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(path), "--synthetic", N_TITLES]
    argv += ["--methods", "quantile_grid", "--report-dir", str(reports)]
    assert main(argv) == 0
    assert "PIT shares on the quantile grid (10 bins" in capsys.readouterr().out
    record = json.loads((reports / "interval_metrics.json").read_text("utf-8"))
    grid = record["methods"]["quantile_grid"]
    assert grid["summary"]["pooled"]["crps_grid"] > 0
    assert "crps_log" not in grid["summary"]["pooled"]
    markdown = (reports / "interval_comparison.md").read_text("utf-8")
    assert "- quantile_grid: LightGBM quantile regression" in markdown
    assert "(9 levels k / 10)" in markdown


@pytest.mark.skipif(not is_available("mlp"), reason="torch is not installed")
def test_quantile_network_in_intervals_and_decisions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "network.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 2\n  min_train_years: 5\n"
        "models:\n  params:\n    mlp: {hidden: [16], max_epochs: 10, patience: 3}\n"
        "intervals:\n  alpha: 0.2\n  n_levels: 9\n  point_model: ridge\n"
        "decisions:\n  underage_costs: [4.0]\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(path), "--synthetic", N_TITLES]
    argv += ["--methods", "mlp_quantile_grid", "--report-dir", str(reports)]
    assert main(argv) == 0
    assert "PIT shares on the quantile grid (10 bins" in capsys.readouterr().out
    record = json.loads((reports / "interval_metrics.json").read_text("utf-8"))
    grid = record["methods"]["mlp_quantile_grid"]
    assert grid["summary"]["pooled"]["crps_grid"] > 0
    markdown = (reports / "interval_comparison.md").read_text("utf-8")
    assert "- mlp_quantile_grid: entity-embedding network" in markdown
    assert "(9 levels k / 10)" in markdown

    argv = ["decisions", "--config", str(path), "--synthetic", N_TITLES]
    assert main([*argv, "--methods", "mlp_quantile_grid"]) == 0
    out = capsys.readouterr().out
    assert "mlp_quantile_grid" in out
    assert "0.80" in out


@pytest.mark.skipif(not is_available("mlp"), reason="torch is not installed")
def test_mixture_network_in_intervals_and_decisions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "mixture.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 2\n  min_train_years: 5\n"
        "models:\n  params:\n    mlp: {hidden: [16], max_epochs: 10, patience: 3}\n"
        "intervals:\n  alpha: 0.2\n  n_levels: 9\n  point_model: ridge\n"
        "  mixture_components: 2\n"
        "decisions:\n  underage_costs: [4.0]\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(path), "--synthetic", N_TITLES]
    argv += ["--methods", "mlp_mixture", "--report-dir", str(reports)]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "PIT shares on the quantile grid (10 bins" in out
    assert "mixture components by fold:" in out
    record = json.loads((reports / "interval_metrics.json").read_text("utf-8"))
    method = record["methods"]["mlp_mixture"]
    assert method["summary"]["pooled"]["crps_grid"] > 0
    assert "crps_log" not in method["summary"]["pooled"]
    assert method["diagnostics"] == [
        "best_epoch",
        "validation_nll",
        "effective_components",
        "quartile_skewness",
    ]
    for fold in method["per_fold"]:
        assert 1.0 <= fold["effective_components"] <= 2.0
        assert -1.0 <= fold["quartile_skewness"] <= 1.0
    markdown = (reports / "interval_comparison.md").read_text("utf-8")
    assert "- mlp_mixture: mixture density network" in markdown
    assert "(2 components, scales floored at 0.01) (9 levels k / 10)" in markdown
    assert "## Mixture components" in markdown

    argv = ["decisions", "--config", str(path), "--synthetic", N_TITLES]
    assert main([*argv, "--methods", "mlp_mixture"]) == 0
    out = capsys.readouterr().out
    assert "mlp_mixture" in out
    assert "0.80" in out


@pytest.mark.skipif(not is_available("lightgbm"), reason="lightgbm is not installed")
def test_intervals_skip_the_figure_beyond_three_methods(
    interval_config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("matplotlib")
    reports = tmp_path / "reports"
    argv = ["intervals", "--config", str(interval_config), "--synthetic", N_TITLES]
    argv += ["--methods", "quantile", "conformal", "mondrian", "cqr"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    assert "it shows at most 3 methods, got 4" in capsys.readouterr().out
    assert not (reports / "figures").exists()
    assert "## Reliability figure" not in (
        reports / "interval_comparison.md"
    ).read_text("utf-8")


@pytest.mark.skipif(not is_available("lightgbm"), reason="lightgbm is not installed")
def test_slate_forecasts_and_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "slate.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "intervals:\n  point_model: ridge\n  scale_model: ridge\n"
        "slate:\n  year_effect_years: 4\n  min_train_years: 5\n  n_draws: 500\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["slate", "--config", str(path), "--synthetic", "2000"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "year effect by fold (log(1 + sales) scale):" in out
    assert "slate totals in millions of units, central 90% intervals:" in out
    assert "slate scores over 3 folds (500 draws):" in out
    assert "year effect minus independent, signed-rank tests:" in out

    record = json.loads((reports / "slate_forecasts.json").read_text("utf-8"))
    assert record["n_draws"] == 500
    assert record["methods"] == ["independent", "year_effect"]
    assert len(record["folds"]) == 3
    assert len(record["slates"]) == 2 * 3
    assert [row["n_years"] for row in record["year_effects"]] == [4, 4, 4]
    assert record["metadata"]["config"]["slate"]["year_effect_years"] == 4
    markdown = (reports / "slate_forecasts.md").read_text("utf-8")
    for heading in (
        "# Slate forecasts",
        "## Design",
        "## Folds",
        "## Year effect",
        "## Scores",
        "## Paired comparison",
        "## Slates",
    ):
        assert heading in markdown
    assert "drawn 500 times" in markdown
    assert "(point model: ridge; scale model: ridge)" in markdown
    assert "on the latest 4 training years" in markdown
    assert "| Method | Slates | Covered | Coverage (95% CI) |" in markdown
    assert "The data are synthetic" in markdown

    assert main([*argv, "--n-draws", "200"]) == 0
    assert "(200 draws)" in capsys.readouterr().out
    too_long = tmp_path / "long.yaml"
    too_long.write_text(
        path.read_text("utf-8").replace(
            "year_effect_years: 4", "year_effect_years: 20"
        ),
        encoding="utf-8",
    )
    assert main(["slate", "--config", str(too_long), "--synthetic", "2000"]) == 1
    assert "year effect of the training years" in capsys.readouterr().err
    identity = tmp_path / "identity.yaml"
    identity.write_text("target:\n  transform: identity\n", encoding="utf-8")
    assert main(["slate", "--config", str(identity), "--synthetic", "2000"]) == 1
    assert "target.transform: log1p" in capsys.readouterr().err


@pytest.mark.skipif(not is_available("lightgbm"), reason="lightgbm is not installed")
def test_intervals_runs_every_default_method(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fast = "{n_estimators: 100, early_stopping_rounds: 10}"
    path = tmp_path / "fast.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 2\n  min_train_years: 5\n"
        f"models:\n  params:\n    lightgbm: {fast}\n"
        f"intervals:\n  quantile_params: {fast}\n",
        encoding="utf-8",
    )
    argv = ["intervals", "--config", str(path), "--synthetic", N_TITLES]
    assert main(argv) == 0
    table = capsys.readouterr().out.split("intervals (sales")[1]
    for method in ("quantile", "conformal", "cqr"):
        assert method in table


@pytest.fixture
def explain_config(tmp_path: Path) -> Path:
    path = tmp_path / "explain.yaml"
    path.write_text(
        "seed: 3\nmodels:\n  params:\n"
        "    lightgbm: {n_estimators: 60, early_stopping_rounds: 10}\n"
        "explain:\n  models: [lightgbm, catboost]\n  max_rows: 200\n  top: 5\n"
        "  dependence: 2\n  n_local: 2\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.skipif(not is_available("lightgbm"), reason="lightgbm is not installed")
def test_explain_writes_shap_importance_and_figures(
    explain_config: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("shap")
    original = importlib.util.find_spec

    def find_spec(name: str, *args: object) -> object:
        return None if name == "catboost" else original(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    reports = tmp_path / "reports"
    argv = ["explain", "--config", str(explain_config), "--synthetic", N_TITLES]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "skipped catboost: catboost is not installed" in out
    assert "mean |SHAP value| by input column on 200 of" in out
    assert "publisher" in out.split("scale):")[1]
    local_out = out.split("local explanations of lightgbm for 2 explained")[1]
    assert local_out.count("million units") == 2
    assert "other columns" in local_out

    record = json.loads((reports / "shap_importance.json").read_text("utf-8"))
    assert list(record["models"]) == ["lightgbm"]
    assert record["models"]["lightgbm"]["n_rows"] == 200
    assert record["metadata"]["skipped_models"] == ["catboost"]
    assert record["metadata"]["explained_rows"]["seed"] == 3
    markdown = (reports / "shap_importance.md").read_text("utf-8")
    assert "random subsample of 200" in markdown
    assert markdown.count("### ") == 2
    assert len(record["local_explanations"]) == 2
    first, second = record["local_explanations"]
    assert first["predicted_sales"] >= second["predicted_sales"]
    terms = sum(term["shap"] for term in first["contributions"])
    assert first["base_value"] + terms == pytest.approx(first["prediction"])
    assert record["metadata"]["local_model"] == "lightgbm"
    has_figures = original("matplotlib") is not None
    for kind in ("importance", "summary"):
        figure = reports / "figures" / f"shap_{kind}_lightgbm.png"
        assert figure.is_file() == has_figures
    assert ("## Figures" in markdown) == has_figures
    assert ("## Dependence plots" in markdown) == has_figures
    dependence = sorted((reports / "figures").glob("shap_dependence_lightgbm_*.png"))
    local_figures = sorted((reports / "figures").glob("shap_local_lightgbm_*.png"))
    assert len(dependence) == (2 if has_figures else 0)
    assert len(local_figures) == (2 if has_figures else 0)
    if has_figures:
        assert "console" not in record["metadata"]["dependence_figures"]

    assert main([*argv, "--models", "catboost"]) == 1
    assert "unavailable" in capsys.readouterr().err


def test_explain_rejects_models_without_trees(
    explain_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["explain", "--config", str(explain_config), "--synthetic", N_TITLES]
    assert main([*argv, "--models", "ridge"]) == 1
    assert "boosting models only" in capsys.readouterr().err


@pytest.mark.skipif(not is_available("lightgbm"), reason="lightgbm is not installed")
def test_explain_needs_shap_and_skips_figures_without_matplotlib(
    explain_config: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original = importlib.util.find_spec
    missing = {"shap"}

    def find_spec(name: str, *args: object) -> object:
        return None if name in missing else original(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    reports = tmp_path / "reports"
    argv = ["explain", "--config", str(explain_config), "--synthetic", N_TITLES]
    argv += ["--models", "lightgbm", "--report-dir", str(reports)]
    assert main(argv) == 1
    assert "vgsales[explain]" in capsys.readouterr().err

    if original("shap") is None:
        return
    missing = {"matplotlib"}
    assert main(argv) == 0
    assert "skipped the SHAP figures" in capsys.readouterr().out
    assert not (reports / "figures").exists()
    assert "## Figures" not in (reports / "shap_importance.md").read_text("utf-8")


@pytest.mark.skipif(not is_available("lightgbm"), reason="lightgbm is not installed")
def test_explain_decomposes_the_listed_titles(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("shap")
    config = load_config()
    raw = make_synthetic(SyntheticSpec(n_titles=int(N_TITLES)), seed=3)
    X, _ = prepare_dataset(raw, config).development()
    key = X["title_key"].iloc[0]
    n_rows = int((X["title_key"] == key).sum())
    path = tmp_path / "titles.yaml"
    path.write_text(
        "seed: 3\nmodels:\n  params:\n"
        "    lightgbm: {n_estimators: 40, early_stopping_rounds: 10}\n"
        "explain:\n  models: [lightgbm]\n  max_rows: 50\n  dependence: 0\n"
        f"  titles: ['{key.upper()}', 'No Such Game']\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["explain", "--config", str(path), "--synthetic", N_TITLES]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "title 'No Such Game' is not among the development rows" in out
    assert "for the development rows of the titles in explain.titles" in out
    record = json.loads((reports / "shap_importance.json").read_text("utf-8"))
    labels = [item["label"] for item in record["local_explanations"]]
    assert len(labels) == n_rows
    assert all(label.startswith(key) for label in labels)
    assert "dependence_figures" not in record["metadata"]


@pytest.mark.skipif(not is_available("lightgbm"), reason="lightgbm is not installed")
def test_explain_holdout_adds_permutation_importance(
    explain_config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("shap")
    reports = tmp_path / "reports"
    argv = ["explain", "--config", str(explain_config), "--synthetic", N_TITLES]
    argv += ["--models", "lightgbm", "--report-dir", str(reports)]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "permutation importance" not in out
    markdown = (reports / "shap_importance.md").read_text("utf-8")
    assert "The holdout is not used." in markdown

    assert main([*argv, "--holdout"]) == 0
    out = capsys.readouterr().out
    assert "permutation importance of lightgbm on" in out
    assert "Spearman rank correlation:" in out
    record = json.loads((reports / "shap_importance.json").read_text("utf-8"))
    permutation = record["permutation"]
    assert permutation["model"] == "lightgbm"
    assert permutation["metric"] == "rmsle"
    assert permutation["n_repeats"] == 10
    groups = [row["group"] for row in permutation["importance"]]
    assert "critic_score" in groups
    assert "critic_missing" not in groups
    assert set(permutation["scores"]) == set(groups)
    markdown = (reports / "shap_importance.md").read_text("utf-8")
    assert "## Permutation importance on the holdout" in markdown
    assert "used only for the permutation importance" in markdown


def _requests(n: int) -> pd.DataFrame:
    # A batch of single-platform March releases on one console and genre.
    return pd.DataFrame(
        {
            "title": [f"Batch Title {i}" for i in range(n)],
            "console": "NS",
            "genre": "Action",
            "publisher": "Publisher 01",
            "developer": "Studio 002",
            "release_date": "2024-03-05",
            "critic_score": 8.0,
        }
    )


def test_drift_compares_the_holdout_with_the_development_years(
    small_config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reports = tmp_path / "reports"
    argv = ["drift", "--config", str(small_config), "--synthetic", N_TITLES]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "no bundle: prediction drift is skipped" in out
    assert "drift of holdout years" in out
    record = json.loads((reports / "drift_report.json").read_text("utf-8"))
    columns = [row["column"] for row in record["columns"]]
    assert "release_year" not in columns
    assert "franchise_key" not in columns
    assert "prediction" not in columns
    assert {"console", "publisher", "critic_score", "is_sequel"} <= set(columns)
    assert record["summary"]["current"].startswith("holdout years")
    assert record["metadata"]["source"] == "synthetic"
    markdown = (reports / "drift_report.md").read_text("utf-8")
    assert "against development years" in markdown


def test_drift_of_a_request_batch_with_a_bundle(
    small_config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle = tmp_path / "bundle.joblib"
    common = ["--config", str(small_config), "--synthetic", N_TITLES]
    assert main(["bundle", *common, "--output", str(bundle)]) == 0
    batch = tmp_path / "requests.csv"
    _requests(40).to_csv(batch, index=False)
    reports = tmp_path / "reports"
    argv = ["drift", *common, "--bundle", str(bundle), "--batch", str(batch)]
    argv += ["--report-dir", str(reports)]
    capsys.readouterr()
    assert main(argv) == 0
    assert main([*argv, "--fail-on", "major"]) == 3
    out = capsys.readouterr().out
    assert "drift at or above major: exit status 3" in out
    record = json.loads((reports / "drift_report.json").read_text("utf-8"))
    rows = {row["column"]: row for row in record["columns"]}
    assert rows["prediction"]["kind"] == "prediction"
    assert rows["console"]["status"] == "major"
    assert rows["console"]["n_current"] == 40
    assert record["metadata"]["bundle_path"] == str(bundle)
    assert record["metadata"]["batch_path"] == str(batch)
    assert record["metadata"]["fingerprints"]["batch"] == file_digest(batch)
    assert record["summary"]["current"] == "batch requests.csv"
    assert "fitted on extract" not in out
    markdown = (reports / "drift_report.md").read_text("utf-8")
    assert f"batch `{file_digest(batch)[:12]}`" in markdown


def test_drift_uses_the_default_bundle_and_warns_on_another_source(
    small_config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    common = ["--config", str(small_config)]
    assert main(["bundle", *common, "--synthetic", N_TITLES]) == 0
    csv = tmp_path / "extract.csv"
    raw = make_synthetic(SyntheticSpec(n_titles=int(N_TITLES)), seed=3)
    raw.to_csv(csv, index=False)
    capsys.readouterr()
    assert main(["drift", *common, "--data", str(csv)]) == 0
    out = capsys.readouterr().out
    assert "warning: the bundle was fitted on synthetic" in out
    # The same rows written to disk keep the fingerprint of the generated frame.
    assert "fitted on extract" not in out
    assert "prediction" in out
    make_synthetic(SyntheticSpec(n_titles=int(N_TITLES)), seed=4).to_csv(
        csv, index=False
    )
    assert main(["drift", *common, "--data", str(csv)]) == 0
    out = capsys.readouterr().out
    assert f"reference rows come from extract {file_digest(csv)[:12]}" in out


def test_drift_batch_needs_a_bundle(
    small_config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    batch = tmp_path / "requests.csv"
    _requests(5).to_csv(batch, index=False)
    argv = ["drift", "--config", str(small_config), "--synthetic", N_TITLES]
    assert main([*argv, "--batch", str(batch)]) == 1
    assert "--batch needs a bundle" in capsys.readouterr().err


def test_recency_selects_half_lives_and_writes_reports(
    small_config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reports = tmp_path / "recency"
    argv = ["recency", "--config", str(small_config), "--synthetic", N_TITLES]
    argv += [
        "--models",
        "ridge",
        "--half-lives",
        "2",
        "6",
        "--report-dir",
        str(reports),
    ]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "recency weights of ridge" in out
    assert "ess_share" in out
    assert "selected:" in out
    record = json.loads((reports / "recency_selection.json").read_text("utf-8"))
    rows = record["models"]["ridge"]["candidates"]
    assert [row["half_life"] for row in rows] == [None, 2.0, 6.0]
    assert record["metadata"]["source"] == "synthetic"
    assert (reports / "recency_selection.md").exists()


def test_recency_rejects_models_without_sample_weights(
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = ["recency", "--synthetic", N_TITLES, "--models", "group_median"]
    assert main(argv) == 1
    assert "does not accept sample weights" in capsys.readouterr().err


def test_configured_half_life_is_applied_by_train(tmp_path: Path) -> None:
    path = tmp_path / "weighted.yaml"
    path.write_text(
        "split:\n  cv_folds: 3\n  min_train_years: 5\n"
        "models:\n  evaluate: [ridge]\n  train: ridge\n"
        "  params:\n    ridge:\n      alpha: 1.0\n      half_life: 4\n",
        encoding="utf-8",
    )
    output = tmp_path / "ridge.joblib"
    argv = ["train", "--config", str(path), "--synthetic", N_TITLES]
    assert main([*argv, "--output", str(output)]) == 0
    artifact = joblib.load(output)
    weighted = artifact["model"].regressor_
    assert isinstance(weighted, RecencyWeightedRegressor)
    assert weighted.half_life == 4.0
    assert weighted.effective_size_ < artifact["dataset"]["development"]["n_rows"]
    assert main(["evaluate", "--config", str(path), "--synthetic", N_TITLES]) == 0


def test_censoring_compares_the_treatments_and_writes_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, reports = tmp_path / "censoring.yaml", tmp_path / "reports"
    path.write_text(
        "data:\n  censoring_window_years: 3\n"
        "split:\n  holdout_years: 1\n  cv_folds: 3\n  min_train_years: 5\n",
        encoding="utf-8",
    )
    argv = ["censoring", "--config", str(path), "--synthetic", N_TITLES]
    argv += ["--models", "tobit", "--half-lives", "0.5", "1", "0.5"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    # The holdout is shorter than the window, so recent development rows are
    # censored in the extract and cannot be scored.
    assert "left out" in out
    assert "tobit, half-life 0.5 years" in out
    assert "tobit, half-life 1 years" in out
    record = json.loads((reports / "censoring_comparison.json").read_text("utf-8"))
    assert record["window_years"] == 3
    assert list(record["models"]["tobit"]) == ["0.5", "1"]
    summary = record["models"]["tobit"]["1"]["summary"]
    assert [row["treatment"] for row in summary] == [
        "complete",
        "final",
        "dropped",
        "censored",
    ]
    assert all(
        row["n_censored"] > 0 for row in record["models"]["tobit"]["1"]["censoring"]
    )
    markdown = (reports / "censoring_comparison.md").read_text("utf-8")
    assert markdown.startswith("# Treatments of incomplete sales")


def test_censoring_needs_models_that_read_the_flags(
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = ["censoring", "--synthetic", N_TITLES, "--models", "ridge"]
    assert main(argv) == 1
    assert "does not read the censoring flags" in capsys.readouterr().err


def test_decisions_score_quantities_by_their_cost(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "decisions.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "intervals:\n  point_model: ridge\n  scale_model: ridge\n"
        "decisions:\n  underage_costs: [1.0, 4.0]\n  overage_cost: 1.0\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["decisions", "--config", str(path), "--synthetic", "2000"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "newsvendor cost per release, overage cost 1 per million units:" in out
    assert "rule minus point, signed-rank tests of the fold mean costs:" in out
    assert "Murphy diagrams against point, shares of 200 thresholds:" in out

    record = json.loads((reports / "decision_costs.json").read_text("utf-8"))
    assert record["rules"] == ["point", "point_markup", "gaussian", "student_t"]
    murphy = record["murphy"]
    assert murphy["n_thresholds"] == 200
    assert len(murphy["summary"]) == 2 * 3
    assert len(murphy["curves"]) == 2 * 200
    assert set(murphy["curves"][0]) == {"fractile", "threshold", *record["rules"]}
    assert record["fractiles"] == pytest.approx([0.5, 0.8])
    assert len(record["folds"]) == 3
    assert len(record["summary"]) == 2 * 4
    assert len(record["paired_tests"]) == 2 * 3
    assert len(record["markups"]) == 2 * 3
    markdown = (reports / "decision_costs.md").read_text("utf-8")
    for heading in (
        "# Decision costs",
        "## Design",
        "## Folds",
        "## Costs",
        "## Paired comparison",
        "## Markups",
        "## Murphy diagrams",
        "## References",
    ):
        assert heading in markdown
    assert "| Fractile | Rule | Below point | Above point |" in markdown
    has_figure = importlib.util.find_spec("matplotlib") is not None
    assert (reports / "figures" / "murphy_diagrams.png").is_file() == has_figure
    assert ("![Murphy diagrams" in markdown) == has_figure
    assert "point model: ridge, scale model: ridge" in markdown
    assert "| 4 | 1 | 0.800 |" in markdown
    assert "The data are synthetic" in markdown

    assert main([*argv, "--methods", "gaussian"]) == 0
    out = capsys.readouterr().out
    assert "student_t" not in out
    assert main([*argv, "--methods", "conformal"]) == 1
    assert "give no predictive distribution" in capsys.readouterr().err
    identity = tmp_path / "identity.yaml"
    identity.write_text("target:\n  transform: identity\n", encoding="utf-8")
    assert main(["decisions", "--config", str(identity), "--synthetic", "2000"]) == 1
    assert "target.transform: log1p" in capsys.readouterr().err


def test_events_score_the_exceedance_probabilities(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "events.yaml"
    path.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "intervals:\n  point_model: ridge\n  scale_model: ridge\n"
        "events:\n  methods: [gaussian, conformal_distribution]\n"
        "  thresholds: [0.1, 1.0]\n  n_resamples: 20\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["events", "--config", str(path), "--synthetic", "2000"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "probability of sales above each threshold (millions of units):" in out
    assert "method minus climatology, signed-rank tests" in out

    record = json.loads((reports / "event_forecasts.json").read_text("utf-8"))
    assert record["methods"] == ["gaussian", "conformal_distribution", "climatology"]
    assert record["thresholds"] == [0.1, 1.0]
    assert len(record["summary"]) == 2 * 3
    assert len(record["paired_tests"]) == 2 * 2
    assert len(record["per_fold"]) == 2 * 3 * 3
    for row in record["summary"]:
        parts = row["miscalibration"] - row["discrimination"] + row["uncertainty"]
        assert row["brier"] == pytest.approx(parts)
    markdown = (reports / "event_forecasts.md").read_text("utf-8")
    for heading in (
        "# Event forecasts",
        "## Design",
        "## Folds",
        "## Scores",
        "## Paired comparison",
        "## References",
    ):
        assert heading in markdown
    assert "sales exceed 0.1, 1 million units" in markdown
    assert "- conformal_distribution: split conformal predictive" in markdown
    assert "| 1M | climatology |" in markdown
    assert "The data are synthetic" in markdown
    has_figure = importlib.util.find_spec("matplotlib") is not None
    assert (reports / "figures" / "event_reliability.png").is_file() == has_figure
    assert ("![Reliability diagrams" in markdown) == has_figure

    assert main([*argv, "--methods", "student_t"]) == 0
    assert "gaussian" not in capsys.readouterr().out
    assert main([*argv, "--methods", "conformal"]) == 1
    assert "give no predictive distribution" in capsys.readouterr().err
    identity = tmp_path / "identity.yaml"
    identity.write_text("target:\n  transform: identity\n", encoding="utf-8")
    assert main(["events", "--config", str(identity), "--synthetic", "2000"]) == 1
    assert "target.transform: log1p" in capsys.readouterr().err


def test_events_compare_the_tail_models(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "events.yaml"
    settings = (
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        "events:\n  methods: [conformal_distribution]\n"
        "  thresholds: [0.1, 5.0]\n  n_resamples: 5\n"
        "intervals:\n  point_model: ridge\n  scale_model: ridge\n"
    )
    path.write_text(settings, encoding="utf-8")
    reports = tmp_path / "reports"
    argv = ["events", "--config", str(path), "--synthetic", "2000"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "generalized Pareto tail of the scores of conformal_distribution" in out
    record = json.loads((reports / "event_forecasts.json").read_text("utf-8"))
    tails = record["tails"]["conformal_distribution"]
    assert [row["fold"] for row in tails["fits"]] == [0, 1, 2]
    assert len(tails["quantiles"]) == 4 * 2
    (low, high) = tails["events_beyond_maximum"]
    assert low["beyond"] <= high["beyond"]
    markdown = (reports / "event_forecasts.md").read_text("utf-8")
    assert "## Tail models of conformal_distribution" in markdown
    assert "has a generalized Pareto tail beyond its largest" in markdown
    assert "Pickands, J. (1975)" in markdown

    path.write_text(
        settings + "  conformal_distribution_tail: null\n", encoding="utf-8"
    )
    assert main([*argv, "--report-dir", str(reports)]) == 0
    assert "generalized Pareto" not in capsys.readouterr().out
    markdown = (reports / "event_forecasts.md").read_text("utf-8")
    assert "## Tail models" not in markdown
    assert "Pickands" not in markdown


def test_simulate_writes_the_coverage_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "simulation.yaml"
    path.write_text(
        f"seed: 5\noutput:\n  report_dir: {tmp_path / 'reports'}\n"
        "intervals:\n  min_group_size: 20\n  adaptive_gammas: [0.25]\n"
        "simulation:\n  n_replications: 3\n  n_train: 120\n  n_calibration: 120\n"
        "  n_test: 200\n  n_steps: 5\n  n_per_year: 40\n",
        encoding="utf-8",
    )
    assert main(["simulate", "--config", str(path)]) == 0
    out = capsys.readouterr().out
    assert "coverage simulation, no extract is read" in out
    assert "3 replications, alpha=0.1, calibration years: 2, seed 5" in out
    assert "coverage of all test rows (log scale widths):" in out
    assert "split and adaptive conformal intervals over the forecast years:" in out

    directory = tmp_path / "reports" / "simulation"
    record = json.loads((directory / "coverage_simulation.json").read_text("utf-8"))
    assert record["n_replications"] == 3
    assert record["gammas"] == [0.25]
    assert record["design"]["n_test"] == 200
    assert record["metadata"]["source"] == "simulation"
    assert record["metadata"]["fingerprints"]["data"] is None
    assert {row["method"] for row in record["sequential"]} == {"split", "aci_0.25"}
    markdown = (directory / "coverage_simulation.md").read_text("utf-8")
    for heading in (
        "# Coverage simulation",
        "## Design",
        "## Coverage of all test rows",
        "## Coverage by group",
        "## Adaptive conformal inference",
        "## Coverage by forecast year",
        "## References",
    ):
        assert heading in markdown
    assert "- Source: simulation" in markdown
    assert "Each of the 3 replications draws 120 proper training rows" in markdown
    assert not (tmp_path / "reports" / "index.md").exists()

    other = tmp_path / "other"
    argv = ["simulate", "--config", str(path), "--n-replications", "2"]
    assert main([*argv, "--report-dir", str(other)]) == 0
    assert "2 replications" in capsys.readouterr().out
    assert (other / "coverage_simulation.md").is_file()
    small = tmp_path / "small_calibration.yaml"
    small.write_text("simulation:\n  n_calibration: 5\n", encoding="utf-8")
    assert main(["simulate", "--config", str(small)]) == 1
    assert "n_calibration = 5 is below 9 rows" in capsys.readouterr().err
