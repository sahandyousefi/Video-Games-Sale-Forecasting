import importlib
import json
import math
import pkgutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from vgsales.config import load_config
from vgsales.data.platforms import platform_generation
from vgsales.data.splits import ExpandingWindowSplit, expanding_window_folds
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import prepare_dataset
from vgsales.evaluation import reports
from vgsales.evaluation.ablation import (
    ablation_models,
    ablation_sets,
    ablation_table,
)
from vgsales.evaluation.adaptive import (
    adaptive_table,
    compare_adaptive,
    conformal_steps,
)
from vgsales.evaluation.backtest import backtest_table, release_order
from vgsales.evaluation.bootstrap import paired_bootstrap
from vgsales.evaluation.coverage import coverage_by_forecast, coverage_table
from vgsales.evaluation.cv import CVResult, compare_models, cross_validate
from vgsales.evaluation.interval_cv import compare_intervals, pit_table
from vgsales.evaluation.model_set import model_confidence_set, point_losses
from vgsales.evaluation.reports import (
    CV_JSON,
    CV_MARKDOWN,
    INTERVALS_JSON,
    INTERVALS_MARKDOWN,
    SERIES_JSON,
    SERIES_MARKDOWN,
    SHAP_JSON,
    SHAP_MARKDOWN,
    SYNTHETIC,
    ablation_stem,
    adaptive_pivot,
    adaptive_record,
    challenge_markdown,
    challenge_stem,
    coverage_pivot,
    cv_markdown,
    cv_record,
    diagnostic_sections,
    diagnostic_table,
    environment_line,
    fingerprint_line,
    interval_markdown,
    markdown_table,
    pit_summary,
    series_markdown,
    shap_markdown,
    slate_markdown,
    to_jsonable,
    write_ablation_report,
    write_challenge_report,
    write_cv_report,
    write_holdout_report,
    write_interval_report,
    write_series_report,
    write_shap_report,
    write_slate_report,
)
from vgsales.evaluation.reports.intervals import interval_design
from vgsales.evaluation.retransform import compare_with_smearing
from vgsales.evaluation.rolling import rolling_origin_evaluation, rolling_origins
from vgsales.evaluation.slate import SLATE_COLUMNS, SlateEvaluation
from vgsales.explain.local import LocalExplanation
from vgsales.explain.permutation import PermutationResult
from vgsales.explain.tree_shap import ShapExplanation
from vgsales.features.pipeline import make_preprocessor
from vgsales.models.conformal import SplitConformalRegressor
from vgsales.models.forecasting import (
    ExponentialSmoothingForecaster,
    SeasonalNaiveForecaster,
)
from vgsales.models.normalized import DIAGNOSTICS as NORMALIZED_DIAGNOSTICS
from vgsales.models.normalized import NormalizedConformalRegressor
from vgsales.models.weighted_conformal import DIAGNOSTICS, WeightedConformalRegressor


@pytest.fixture(scope="module")
def setup() -> tuple[dict[str, CVResult], dict]:
    config = load_config()
    dataset = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=500), seed=4), config
    )
    X, y = dataset.development()
    cv = ExpandingWindowSplit(n_splits=3, min_train_years=5)
    results = {
        "dummy": cross_validate(DummyRegressor(), X, y, cv),
        "ridge": cross_validate(
            make_pipeline(make_preprocessor(scale=True), Ridge()), X, y, cv
        ),
    }
    metadata = {
        "source": "synthetic",
        "version": "0.0.0",
        "config": config.to_dict(),
        "dataset": dataset.summary(),
    }
    return results, metadata


def test_markdown_table_layout() -> None:
    frame = pd.DataFrame(
        {"score": [0.123456, np.nan], "label": ["a|b", "c"]},
        index=pd.Index(["x", "y"], name="model"),
    )
    lines = markdown_table(frame).splitlines()
    assert lines[0] == "| model | score | label |"
    assert lines[1] == "|---|---|---|"
    assert lines[2] == "| x | 0.1235 | a\\|b |"
    assert lines[3] == "| y | n/a | c |"
    assert markdown_table(frame, index=False).splitlines()[0] == "| score | label |"


def test_to_jsonable_produces_strict_json() -> None:
    value = {
        "a": np.float64(1.5),
        "b": float("nan"),
        "c": np.array([1, 2]),
        "d": (np.int64(3), float("inf")),
        "e": Path("x/y"),
        1: np.bool_(True),
    }
    converted = to_jsonable(value)
    assert converted == {
        "a": 1.5,
        "b": None,
        "c": [1, 2],
        "d": [3, None],
        "e": "x/y",
        "1": True,
    }
    json.dumps(converted, allow_nan=False)


def test_cv_record_matches_results(setup: tuple[dict[str, CVResult], dict]) -> None:
    results, metadata = setup
    record = cv_record(results, metadata)
    assert set(record["models"]) == {"dummy", "ridge"}
    ridge = record["models"]["ridge"]
    assert len(ridge["per_fold"]) == 3
    expected = results["ridge"].summary()
    assert ridge["summary"]["pooled"]["rmsle"] == pytest.approx(
        expected.loc["pooled", "rmsle"]
    )
    assert record["metadata"]["source"] == "synthetic"
    paired = record["paired_tests"]
    assert paired["metric"] == "rmsle"
    (name,) = paired["tests"]
    assert paired["tests"][name]["n_folds"] == 3


def test_cv_markdown_content(setup: tuple[dict[str, CVResult], dict]) -> None:
    results, metadata = setup
    text = cv_markdown(results, metadata)
    assert text.startswith("# Cross-validation comparison\n")
    assert "The data are synthetic" in text
    assert "## Folds" in text
    assert "## Scores" in text
    ridge_line = next(line for line in text.splitlines() if line.startswith("| ridge"))
    pooled = results["ridge"].summary().loc["pooled", "rmsle"]
    assert f"{pooled:.4f}" in ridge_line
    assert "## Paired comparison" in text
    assert "smallest attainable p-value is 0.2500" in text
    with pytest.raises(ValueError, match="empty"):
        cv_markdown({})


def test_cv_report_with_smearing_adds_a_retransformation_section(
    setup: tuple[dict[str, CVResult], dict],
) -> None:
    _, metadata = setup
    config = load_config()
    dataset = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=500), seed=4), config
    )
    X, y = dataset.development()
    cv = ExpandingWindowSplit(n_splits=3, min_train_years=5)
    ridge = make_pipeline(make_preprocessor(scale=True), Ridge())
    results = compare_with_smearing({"ridge": ridge}, X, y, cv)
    assert list(results) == ["ridge", "ridge+smearing"]
    text = cv_markdown(results, metadata)
    assert "## Retransformation" in text
    section = text.split("## Retransformation")[1]
    assert "| ridge+smearing |" in section
    record = cv_record(results, metadata)
    assert set(record["retransformation"]) == {"ridge", "ridge+smearing"}
    assert record["retransformation"]["ridge"]["smearing_factor_mean"] == 1.0
    assert "## Retransformation" not in cv_markdown(setup[0], metadata)


def test_cv_report_with_a_model_confidence_set(
    setup: tuple[dict[str, CVResult], dict],
) -> None:
    results, metadata = setup
    losses = point_losses(results)
    model_set = model_confidence_set(
        losses, np.arange(len(losses)), n_resamples=200, metric="rmsle"
    )
    text = cv_markdown(results, metadata, model_set=model_set)
    section = text.split("## Model confidence set")[1]
    assert f"90% set: {', '.join(model_set.members)}." in section
    assert "squared log error" in section
    pooled = results["ridge"].summary().loc["pooled", "rmsle"]
    row = next(line for line in section.splitlines() if line.startswith("| ridge"))
    assert row.startswith(f"| ridge | {pooled:.4f} |")
    record = cv_record(results, metadata, model_set=model_set)["model_set"]
    assert record["members"] == list(model_set.members)
    assert set(record["table"]) == {"dummy", "ridge"}
    json.dumps(record, allow_nan=False)
    assert "Model confidence set" not in cv_markdown(results, metadata)


def test_real_source_has_no_synthetic_note(
    setup: tuple[dict[str, CVResult], dict],
) -> None:
    results, metadata = setup
    text = cv_markdown(results, {**metadata, "source": "data/raw/vgchartz-2024.csv"})
    assert "synthetic" not in text


def test_reports_show_short_fingerprints(
    setup: tuple[dict[str, CVResult], dict], tmp_path: Path
) -> None:
    results, metadata = setup
    digests = {"data": "a" * 64, "config": "b" * 64}
    metadata = {**metadata, "fingerprints": digests}
    text = cv_markdown(results, metadata)
    assert (
        "- Fingerprints (SHA-256, first 12 digits): data `aaaaaaaaaaaa`, "
        "configuration `bbbbbbbbbbbb`\n"
    ) in text
    assert "Fingerprints" not in cv_markdown(results, {**metadata, "fingerprints": {}})
    line = fingerprint_line({"fingerprints": {**digests, "batch": "c" * 64}})
    assert line is not None and line.endswith(", batch `cccccccccccc`")
    json_path, _ = write_cv_report(results, tmp_path, metadata)
    record = json.loads(json_path.read_text(encoding="utf-8"))
    assert record["metadata"]["fingerprints"] == digests


def test_reports_show_the_environment(
    setup: tuple[dict[str, CVResult], dict],
) -> None:
    results, metadata = setup
    environment = {
        "python": "3.12.1",
        "platform": "Linux x86_64",
        "libraries": {"numpy": "2.0.0", "scikit-learn": "1.5.0"},
    }
    digests = {"data": "a" * 64, "config": "b" * 64, "environment": "e" * 64}
    traced = {**metadata, "fingerprints": digests, "environment": environment}
    text = cv_markdown(results, traced)
    assert "configuration `bbbbbbbbbbbb`, environment `eeeeeeeeeeee`\n" in text
    assert (
        "- Environment: Python 3.12.1 on Linux x86_64; numpy 2.0.0, "
        "scikit-learn 1.5.0\n"
    ) in text
    bare = environment_line({"environment": {**environment, "libraries": {}}})
    assert bare == "- Environment: Python 3.12.1 on Linux x86_64"
    assert environment_line(metadata) is None


def test_write_cv_report(
    setup: tuple[dict[str, CVResult], dict], tmp_path: Path
) -> None:
    results, metadata = setup
    json_path, md_path = write_cv_report(results, tmp_path / "out", metadata)
    assert json_path == tmp_path / "out" / CV_JSON
    assert md_path == tmp_path / "out" / CV_MARKDOWN
    record = json.loads(json_path.read_text(encoding="utf-8"))
    assert "created" in record["metadata"]
    assert md_path.read_text(encoding="utf-8").endswith("|\n")


def test_undefined_spread_is_null_in_json(
    setup: tuple[dict[str, CVResult], dict], tmp_path: Path
) -> None:
    _, metadata = setup
    dataset = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=300), seed=4), load_config()
    )
    X, y = dataset.development()
    folds = expanding_window_folds(X["release_year"], n_splits=1)
    single = {"dummy": cross_validate(DummyRegressor(), X, y, folds)}
    json_path, md_path = write_cv_report(single, tmp_path, metadata)
    record = json.loads(json_path.read_text(encoding="utf-8"))
    assert record["models"]["dummy"]["summary"]["std"]["rmsle"] is None
    assert "paired_tests" not in record
    text = md_path.read_text(encoding="utf-8")
    assert "(n/a)" in text
    assert "Paired comparison" not in text


def test_write_holdout_report(tmp_path: Path) -> None:
    scores = {
        "all": {"rmsle": 0.5, "r2": float("nan")},
        "uncensored": {"rmsle": 0.4, "r2": 0.2},
    }
    json_path, md_path = write_holdout_report(
        "ridge", scores, tmp_path, {"source": "data.csv"}
    )
    assert json_path.name == "holdout_ridge.json"
    record = json.loads(json_path.read_text(encoding="utf-8"))
    assert record["model"] == "ridge"
    assert record["scores"]["all"]["r2"] is None
    assert math.isclose(record["scores"]["uncensored"]["rmsle"], 0.4)
    text = md_path.read_text(encoding="utf-8")
    assert text.startswith("# Holdout scores: ridge")
    assert "| uncensored | 0.4000 | 0.2000 |" in text


def test_series_report(tmp_path: Path) -> None:
    index = pd.date_range("2000-01-01", periods=72, freq="MS")
    rng = np.random.default_rng(1)
    wide = pd.DataFrame(
        rng.gamma(2.0, 0.5, size=(72, 3)), index=index, columns=["a", "b", "c"]
    )
    models = {
        "seasonal_naive": SeasonalNaiveForecaster(6),
        "ses": ExponentialSmoothingForecaster(6, seasonal=False),
    }
    result = rolling_origin_evaluation(
        wide, models, rolling_origins(index, 6, 3, step=6)
    )
    metadata = {
        "source": SYNTHETIC,
        "version": "0.1.0",
        "series": {
            "snapshot": "2006-06-30",
            "first_month": "2000-01",
            "last_month": "2005-12",
            "n_months": 72,
            "n_segments": 3,
            "n_titles": 400,
        },
    }
    json_path, md_path = write_series_report(
        result, tmp_path, "seasonal_naive", metadata
    )
    assert (json_path.name, md_path.name) == (SERIES_JSON, SERIES_MARKDOWN)
    record = json.loads(json_path.read_text(encoding="utf-8"))
    assert record["reference"] == "seasonal_naive"
    assert record["summary"]["seasonal_naive"]["skill"] == 0.0
    assert len(record["by_step"]) == 2 * 6
    assert record["paired_tests"]["tests"]["ses"]["n_origins"] == 3
    markdown = md_path.read_text(encoding="utf-8")
    assert "3 segments, monthly from 2000-01 to 2005-12" in markdown
    assert "## Paired comparison over origins" in markdown
    assert markdown == series_markdown(result, "seasonal_naive", record["metadata"])


@pytest.fixture(scope="module")
def interval_setup(setup):
    _, metadata = setup
    config = load_config()
    dataset = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=500), seed=4), config
    )
    X, y = dataset.development()
    ridge = make_pipeline(make_preprocessor(scale=True), Ridge())
    models = {
        "conformal": SplitConformalRegressor(ridge, alpha=0.2),
        "wide": SplitConformalRegressor(ridge, alpha=0.2, calibration_years=1),
    }
    cv = ExpandingWindowSplit(n_splits=3, min_train_years=6)
    results = compare_intervals(models, X, y, cv, alpha=0.2)
    by_year = coverage_table(results, X["release_year"])
    by_genre = coverage_table(results, X["genre"])
    return results, by_year, by_genre, metadata


def test_coverage_pivot(interval_setup) -> None:
    results, by_year, _, _ = interval_setup
    wide = coverage_pivot(by_year, "release_year")
    assert list(wide.columns) == ["n", "conformal", "wide"]
    assert wide.index.name == "release_year"
    assert wide["n"].sum() == len(results["conformal"].predictions)
    first = by_year[by_year["method"] == "conformal"].set_index("release_year")
    assert np.allclose(wide["conformal"], first["coverage"])


def test_pit_summary(interval_setup) -> None:
    results, _, _, _ = interval_setup
    summary = pit_summary(pit_table(results))
    assert list(summary.index) == ["conformal", "wide", "expected"]
    assert list(summary.columns) == [
        "[0, 0.1)",
        "[0.1, 0.5)",
        "[0.5, 0.9)",
        "[0.9, 1]",
        "chi_square",
        "p_value",
    ]
    shares = summary.iloc[:, :4]
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)
    np.testing.assert_allclose(shares.loc["expected"], [0.1, 0.4, 0.4, 0.1])
    assert np.isnan(summary.loc["expected", "p_value"])
    histogram = results["wide"].pit_histogram()
    np.testing.assert_allclose(shares.loc["wide"], histogram["share"])
    assert summary.loc["wide", "p_value"] == pytest.approx(
        results["wide"].pit_test()["p_value"]
    )


def test_interval_report(interval_setup, tmp_path: Path) -> None:
    results, by_year, by_genre, metadata = interval_setup
    metadata = {**metadata, "figure": "figures/interval_coverage.png"}
    json_path, md_path = write_interval_report(
        results, by_year, by_genre, tmp_path, metadata
    )
    assert json_path == tmp_path / INTERVALS_JSON
    assert md_path == tmp_path / INTERVALS_MARKDOWN
    record = json.loads(json_path.read_text(encoding="utf-8"))
    assert list(record["methods"]) == ["conformal", "wide"]
    assert record["methods"]["conformal"]["alpha"] == 0.2
    assert len(record["methods"]["conformal"]["per_fold"]) == 3
    pooled = record["methods"]["conformal"]["summary"]["pooled"]
    assert pooled["coverage"] == pytest.approx(
        results["conformal"].summary().loc["pooled", "coverage"]
    )
    rows = record["coverage_by_genre"]
    assert {"method", "genre", "coverage_low", "coverage_high"} <= set(rows[0])
    assert "created" in record["metadata"]

    markdown = md_path.read_text(encoding="utf-8")
    for heading in (
        "# Prediction interval comparison",
        "## Methods",
        "## Folds",
        "## Scores",
        "## Probabilistic calibration",
        "## Coverage by release year",
        "## Coverage by genre",
        "## Reliability figure",
    ):
        assert heading in markdown
    assert "| CRPS3 log pooled |" in markdown
    assert "| method | [0, 0.1) | [0.1, 0.5) | [0.5, 0.9) | [0.9, 1] |" in markdown
    assert "| Expected | 0.100 | 0.400 | 0.400 | 0.100 |  |  |" in markdown
    pit = record["methods"]["conformal"]["pit"]
    assert [row["expected"] for row in pit["histogram"]] == pytest.approx(
        [0.1, 0.4, 0.4, 0.1]
    )
    assert pit["test"]["dof"] == 3
    assert "crps3_log" in record["methods"]["conformal"]["summary"]["pooled"]
    assert "nominal level 80% (alpha = 0.2)" in markdown
    assert "- conformal: split conformal interval" in markdown
    assert "(point model: lightgbm)" in markdown
    assert "- wide\n" in markdown
    assert "The data are synthetic" in markdown
    assert "![Coverage by release year and genre]" in markdown

    without = interval_markdown(results, by_year, by_genre, {"source": "x.csv"})
    assert "Reliability figure" not in without
    assert "synthetic" not in without
    with pytest.raises(ValueError, match="must not be empty"):
        interval_markdown({}, by_year, by_genre)


def test_interval_report_with_backtests(interval_setup, tmp_path: Path) -> None:
    results, by_year, by_genre, metadata = interval_setup
    X = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=500), seed=4), load_config()
    ).development()[0]
    backtests = backtest_table(results, release_order(X), seed=0)
    json_path, md_path = write_interval_report(
        results, by_year, by_genre, tmp_path, metadata, backtests=backtests
    )
    record = json.loads(json_path.read_text(encoding="utf-8"))
    rows = record["backtests"]
    assert [row["method"] for row in rows] == ["conformal", "wide"]
    n = len(results["conformal"].predictions)
    assert all(row["n"] == n for row in rows)
    assert rows[0]["p_cc"] == pytest.approx(backtests.loc["conformal", "p_cc"])
    markdown = md_path.read_text(encoding="utf-8")
    assert "## Backtests of interval misses" in markdown
    assert "Kupiec (1995) for a miss rate of alpha = 0.2" in markdown
    assert "| Method | Releases | Misses | Miss rate | LR uc | p uc |" in markdown
    assert f"| conformal | {n} |" in markdown
    without = interval_markdown(results, by_year, by_genre, metadata)
    assert "Backtests" not in without


def shap_explanation(scale: float) -> ShapExplanation:
    values = pd.DataFrame(
        {
            "console_PS4": [0.2, -0.1, 0.0, 0.1],
            "console_PC": [-0.3, 0.1, 0.0, 0.0],
            "publisher_te": [0.0, 0.2, 0.2, -0.1],
            "critic_score": [0.5, -0.5, 0.1, 0.0],
        }
    )
    sources = {
        "console_PS4": "console",
        "console_PC": "console",
        "publisher_te": "publisher",
        "critic_score": "critic_score",
    }
    return ShapExplanation(
        values=values * scale, data=values.abs(), base_value=0.3, sources=sources
    )


def test_shap_report(tmp_path: Path) -> None:
    explanations = {"lightgbm": shap_explanation(1.0), "xgboost": shap_explanation(2.0)}
    metadata = {
        "source": SYNTHETIC,
        "explained_rows": {"n_rows": 4, "n_available": 10, "seed": 0},
        "tuned_params": {"xgboost": {"max_depth": 4}},
        "config": {"target": {"transform": "log1p"}},
        "figures": {
            name: {
                "importance": f"figures/shap_importance_{name}.png",
                "summary": f"figures/shap_summary_{name}.png",
            }
            for name in explanations
        },
    }
    json_path, md_path = write_shap_report(explanations, tmp_path, metadata, top=3)
    assert json_path == tmp_path / SHAP_JSON
    assert md_path == tmp_path / SHAP_MARKDOWN

    record = json.loads(json_path.read_text(encoding="utf-8"))
    assert list(record["models"]) == ["lightgbm", "xgboost"]
    model = record["models"]["xgboost"]
    assert model["n_rows"] == 4
    assert model["base_value"] == pytest.approx(0.3)
    assert list(model["importance_by_input"]) == [
        "critic_score",
        "publisher",
        "console",
    ]
    assert model["importance_by_input"]["console"] == pytest.approx(2 * 0.2 / 4)
    assert model["importance_by_model_column"]["critic_score"] == pytest.approx(0.55)
    assert record["metadata"]["explained_rows"]["n_available"] == 10
    assert "created" in record["metadata"]

    markdown = md_path.read_text(encoding="utf-8")
    for heading in (
        "# SHAP importance",
        "## Method",
        "## Importance by input column",
        "## Most important model columns (at most 3 per model)",
        "## Figures",
    ):
        assert heading in markdown
    assert "random subsample of 4 of the 10 development rows" in markdown
    assert "(tuned parameters for xgboost)" in markdown
    assert "The data are synthetic" in markdown
    assert "back-transformed" not in markdown
    assert "| critic_score | 0.2750 | 0.5500 |" in markdown
    assert "| 1 | critic_score (0.2750) | critic_score (0.5500) |" in markdown
    assert "![SHAP values of xgboost by row](figures/shap_summary_xgboost.png)" in (
        markdown
    )

    plain = shap_markdown({"lightgbm": explanations["lightgbm"]}, {"source": "x.csv"})
    assert "all 4 development rows" in plain
    assert "## Figures" not in plain
    assert "tuned" not in plain
    with pytest.raises(ValueError, match="must not be empty"):
        shap_markdown({})


def test_shap_report_with_local_explanations(tmp_path: Path) -> None:
    explanations = {"lightgbm": shap_explanation(1.0)}
    contributions = pd.DataFrame(
        {"value": ["PS2", "8.5", ""], "shap": [0.4, -0.1, 0.05]},
        index=pd.Index(["console", "critic_score", "2 other columns"], name="feature"),
    )
    local = [LocalExplanation("game a (PS2, 2004)", 0.2, contributions)]
    metadata = {
        "local_model": "lightgbm",
        "local_selection": "the development rows of the titles in explain.titles",
        "local_figures": ["figures/shap_local_lightgbm_1.png"],
        "dependence_figures": {
            "critic_score": "figures/shap_dependence_lightgbm_critic_score.png"
        },
    }
    json_path, md_path = write_shap_report(
        explanations, tmp_path, metadata, local=local
    )
    record = json.loads(json_path.read_text(encoding="utf-8"))
    (item,) = record["local_explanations"]
    assert item["label"] == "game a (PS2, 2004)"
    assert item["prediction"] == pytest.approx(0.55)
    assert item["predicted_sales"] == pytest.approx(np.expm1(0.55))
    assert item["contributions"][0] == {
        "feature": "console",
        "value": "PS2",
        "shap": 0.4,
    }

    markdown = md_path.read_text(encoding="utf-8")
    assert "## Dependence plots" in markdown
    assert "most important ordered model columns of lightgbm" in markdown
    assert "![Dependence on critic_score]" in markdown
    assert "## Local explanations" in markdown
    assert "prediction for the development rows of the titles" in markdown
    assert "### game a (PS2, 2004)" in markdown
    assert "Predicted sales 0.7333 million units" in markdown
    assert "| feature | input value | shap |" in markdown
    assert "| console | PS2 | 0.4000 |" in markdown
    assert "![Local explanation of game a (PS2, 2004)]" in markdown

    plain = shap_markdown(explanations, {}, local=())
    assert "## Local explanations" not in plain
    assert "## Dependence plots" not in plain


def test_shap_report_with_permutation_importance(tmp_path: Path) -> None:
    explanations = {"lightgbm": shap_explanation(1.0)}
    scores = pd.DataFrame(
        [[0.70, 0.74], [0.50, 0.52], [0.51, 0.49]],
        index=pd.Index(["console", "publisher", "critic_score"], name="group"),
    )
    groups = {
        "console": ("console",),
        "publisher": ("publisher",),
        "critic_score": ("critic_score", "critic_missing"),
    }
    permutation = PermutationResult("rmsle", 0.5, scores, groups)
    metadata = {
        "dataset": {
            "development": {"n_rows": 10, "first_year": 2000, "last_year": 2009},
            "holdout": {
                "n_rows": 4,
                "first_year": 2010,
                "last_year": 2012,
                "n_censored": 1,
            },
        }
    }
    json_path, md_path = write_shap_report(
        explanations, tmp_path, metadata, permutation=permutation
    )
    record = json.loads(json_path.read_text(encoding="utf-8"))["permutation"]
    assert record["model"] == "lightgbm"
    assert record["baseline"] == 0.5
    assert record["n_repeats"] == 2
    rows = {row["group"]: row for row in record["importance"]}
    assert rows["console"]["permutation"] == pytest.approx(0.22)
    assert rows["console"]["permutation_rank"] == 1.0
    assert rows["console"]["shap"] == pytest.approx(0.05)
    assert rows["critic_score"]["columns"] == "critic_score, critic_missing"
    assert rows["critic_score"]["shap"] == pytest.approx(0.275)
    assert record["rank_correlation"] == pytest.approx(-1.0)
    assert record["scores"]["publisher"] == {"0": 0.5, "1": 0.52}

    markdown = md_path.read_text(encoding="utf-8")
    assert "## Permutation importance on the holdout" in markdown
    assert "RMSLE = 0.5000 on 4 holdout rows released 2010 to 2012" in markdown
    assert "| console | console | 0.2200 (0.0283) | 1 | 0.0500 | 3 |" in markdown
    assert "Spearman rank correlation of the two rankings is -1.000" in markdown
    assert "used only for the permutation importance" in markdown
    plain = shap_markdown(explanations, {}, permutation=permutation)
    assert "on the holdout rows." in plain


def test_interval_report_with_coverage_by_generation(interval_setup, tmp_path) -> None:
    results, by_year, by_genre, metadata = interval_setup
    dataset = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=500), seed=4), load_config()
    )
    X, _ = dataset.development()
    by_generation = coverage_table(results, platform_generation(X["console"]))
    json_path, md_path = write_interval_report(
        results, by_year, by_genre, tmp_path, metadata, by_generation
    )
    record = json.loads(json_path.read_text(encoding="utf-8"))
    rows = record["coverage_by_generation"]
    assert {"method", "platform_generation", "coverage"} <= set(rows[0])
    markdown = md_path.read_text(encoding="utf-8")
    assert "## Coverage by console generation" in markdown
    assert "| platform_generation | n | conformal | wide |" in markdown
    without = interval_markdown(results, by_year, by_genre, metadata)
    assert "console generation" not in without


def test_interval_report_with_coverage_by_forecast(interval_setup, tmp_path) -> None:
    results, by_year, by_genre, metadata = interval_setup
    by_forecast = coverage_by_forecast(results, n_bins=4)
    json_path, md_path = write_interval_report(
        results,
        by_year,
        by_genre,
        tmp_path,
        metadata,
        by_forecast=by_forecast,
    )
    record = json.loads(json_path.read_text(encoding="utf-8"))
    section = record["coverage_by_forecast"]
    assert len(section["bins"]) == 2 * 4
    assert {"method", "forecast_bin", "forecast_low", "coverage"} <= set(
        section["bins"][0]
    )
    assert [row["method"] for row in section["tests"]] == ["conformal", "wide"]
    assert section["tests"][0]["dof"] == 3
    markdown = md_path.read_text(encoding="utf-8")
    assert "## Coverage by forecast range" in markdown
    assert "split into 4 bins of equal size" in markdown
    assert "| Method | Bin | Forecast range | n | Coverage (95% CI) |" in markdown
    assert "with 3 degrees of freedom" in markdown
    assert "| Method | Chi-square | dof | p-value | Spread | Max deviation |" in (
        markdown
    )
    without = interval_markdown(results, by_year, by_genre, metadata)
    assert "forecast range" not in without


def test_interval_report_with_calibration_weights(setup, tmp_path: Path) -> None:
    _, metadata = setup
    dataset = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=500), seed=4), load_config()
    )
    X, y = dataset.development()
    ridge = make_pipeline(make_preprocessor(scale=True), Ridge())
    models = {
        "conformal": SplitConformalRegressor(ridge, alpha=0.2),
        "weighted": WeightedConformalRegressor(ridge, alpha=0.2),
    }
    cv = ExpandingWindowSplit(n_splits=3, min_train_years=6)
    results = compare_intervals(models, X, y, cv, alpha=0.2)
    table = diagnostic_table(results)
    assert list(table.columns) == ["method", "fold", "validation years", *DIAGNOSTICS]
    assert set(table["method"]) == {"weighted"}
    assert len(table) == 3
    assert diagnostic_table({"conformal": results["conformal"]}) is None

    by_year = coverage_table(results, X["release_year"])
    by_genre = coverage_table(results, X["genre"])
    settings = {
        **metadata.get("config", {}).get("intervals", {}),
        "point_model": "ridge",
    }
    metadata = {**metadata, "config": {"intervals": settings}}
    json_path, md_path = write_interval_report(
        results, by_year, by_genre, tmp_path, metadata
    )
    record = json.loads(json_path.read_text(encoding="utf-8"))
    assert record["methods"]["weighted"]["diagnostics"] == list(DIAGNOSTICS)
    assert record["methods"]["conformal"]["diagnostics"] == []
    assert "calibration_ess" in record["methods"]["weighted"]["per_fold"][0]
    markdown = md_path.read_text(encoding="utf-8")
    assert "## Calibration weights" in markdown
    assert "| method | fold | validation years | Calibration rows |" in markdown
    assert "logistic regression with C = 1.0 on console, genre" in markdown
    plain = interval_markdown(
        {"conformal": results["conformal"]}, by_year, by_genre, metadata
    )
    assert "## Calibration weights" not in plain


def test_interval_report_sections_per_diagnostic_method(setup) -> None:
    _, metadata = setup
    dataset = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=500), seed=4), load_config()
    )
    X, y = dataset.development()
    ridge = make_pipeline(make_preprocessor(scale=True), Ridge())
    models = {
        "weighted": WeightedConformalRegressor(ridge, alpha=0.2),
        "normalized": NormalizedConformalRegressor(
            ridge, DummyRegressor(), alpha=0.2, scale_folds=None
        ),
    }
    cv = ExpandingWindowSplit(n_splits=2, min_train_years=6)
    results = compare_intervals(models, X, y, cv, alpha=0.2)
    sections = diagnostic_sections(results)
    assert [heading for heading, _, _ in sections] == [
        "Calibration weights",
        "Interval scale",
    ]
    rows = sections[1][2]
    assert list(rows.columns) == [
        "method",
        "fold",
        "validation years",
        *NORMALIZED_DIAGNOSTICS,
    ]
    # A constant scale model gives intervals of constant width.
    np.testing.assert_allclose(rows["scale_spread"], 1.0)
    assert diagnostic_sections({}) == []
    by_year = coverage_table(results, X["release_year"])
    by_genre = coverage_table(results, X["genre"])
    markdown = interval_markdown(results, by_year, by_genre, metadata)
    scale = markdown.split("## Interval scale")[1]
    assert "| method | fold | validation years | Scale P90/P10 | Floored share |" in (
        scale
    )


def test_challenge_report(setup, tmp_path: Path) -> None:
    _, metadata = setup
    rng = np.random.default_rng(9)
    groups = np.repeat(np.arange(60), 2)
    y = np.expm1(rng.normal(0.4, 0.5, groups.size).clip(0.0, None))
    champion = np.expm1(np.log1p(y) + rng.normal(0.0, 0.6, y.size)).clip(0, None)
    challenger = np.expm1(np.log1p(y) + rng.normal(0.0, 0.2, y.size)).clip(0, None)
    comparisons = {
        "all": paired_bootstrap(y, champion, challenger, groups, n_resamples=200),
        "uncensored": paired_bootstrap(
            y[:80], champion[:80], challenger[:80], groups[:80], n_resamples=200
        ),
    }
    json_path, md_path = write_challenge_report(
        "ridge", "lightgbm", comparisons, tmp_path, metadata
    )
    assert challenge_stem("ridge", "lightgbm") == "challenge_ridge_vs_lightgbm"
    assert json_path == tmp_path / "challenge_ridge_vs_lightgbm.json"
    assert md_path == tmp_path / "challenge_ridge_vs_lightgbm.md"
    record = json.loads(json_path.read_text(encoding="utf-8"))
    assert (record["champion"], record["challenger"]) == ("ridge", "lightgbm")
    assert list(record["subsets"]) == ["all", "uncensored"]
    subset = record["subsets"]["all"]
    assert (subset["n_rows"], subset["n_groups"], subset["n_resamples"]) == (
        120,
        60,
        200,
    )
    assert subset["verdict"] == "challenger"
    assert subset["metrics"]["rmsle"]["upper"] < 0
    markdown = md_path.read_text(encoding="utf-8")
    for text in (
        "# Champion and challenger: ridge vs lightgbm",
        "## Design",
        "## All holdout rows",
        "## Uncensored holdout rows",
        "## Limitations",
        "120 rows in 60 title groups.",
        "| metric | Champion | Challenger | Difference | SE | 95% interval |",
        "lightgbm is better than ridge on these holdout titles",
        "The data are synthetic",
    ):
        assert text in markdown
    tie = {"all": paired_bootstrap(y, y, y, groups, n_resamples=10)}
    assert "does not separate lightgbm from ridge" in challenge_markdown(
        "ridge", "lightgbm", tie
    )
    with pytest.raises(ValueError, match="must not be empty"):
        challenge_markdown("ridge", "lightgbm", {})


def test_ablation_report(setup, tmp_path: Path) -> None:
    _, metadata = setup
    config = load_config()
    X, y = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=500), seed=4), config
    ).development()
    sets = ablation_sets({"genre": ["genre"], "critic": ["critic_score"]})
    models = ablation_models("ridge", config, sets)
    results = compare_models(
        models, X, y, ExpandingWindowSplit(n_splits=3, min_train_years=6)
    )
    table = ablation_table(results, sets, "rmsle")
    folds = results["full"].per_fold
    json_path, md_path = write_ablation_report(
        "ridge", table, folds, "rmsle", tmp_path, metadata
    )
    assert ablation_stem("ridge") == "ablation_ridge"
    assert json_path == tmp_path / "ablation_ridge.json"
    record = json.loads(json_path.read_text(encoding="utf-8"))
    assert (record["model"], record["metric"]) == ("ridge", "rmsle")
    assert len(record["folds"]) == 3
    assert list(record["ablations"]) == list(table.index)
    assert record["ablations"]["full"]["p_holm"] is None
    markdown = md_path.read_text(encoding="utf-8")
    for text in (
        "# Feature group ablation: ridge",
        "## Design",
        "## Folds",
        "## Effects",
        "## Interpretation",
        "lower is better, so a positive effect",
        "smallest attainable p-value is 0.2500",
        "| full | none |",
        "| without genre | genre |",
        "The data are synthetic",
    ):
        assert text in markdown


@pytest.fixture(scope="module")
def adaptive_setup():
    dataset = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=500), seed=4), load_config()
    )
    X, y = dataset.development()
    ridge = make_pipeline(make_preprocessor(scale=True), Ridge())
    cv = ExpandingWindowSplit(n_splits=6, min_train_years=6)
    steps = conformal_steps(ridge, X, y, cv, alpha=0.2)
    return compare_adaptive(steps, alpha=0.2, gammas=[0.5, 2.0])


def test_interval_report_with_adaptive_conformal(
    interval_setup, adaptive_setup, tmp_path: Path
) -> None:
    results, by_year, by_genre, metadata = interval_setup
    metadata = {**metadata, "config": {"intervals": {"point_model": "ridge"}}}
    json_path, md_path = write_interval_report(
        results, by_year, by_genre, tmp_path, metadata, adaptive=adaptive_setup
    )
    record = json.loads(json_path.read_text(encoding="utf-8"))["adaptive"]
    assert record["alpha"] == 0.2
    assert [row["method"] for row in record["summary"]] == [
        "split",
        "aci_0.5",
        "aci_2",
    ]
    assert record["summary"][0]["bound"] is None
    assert record["summary"][1]["bound"] == pytest.approx((0.8 + 0.5) / (0.5 * 6))
    assert len(record["per_year"]) == 3 * 6
    assert record == adaptive_record(adaptive_setup)
    markdown = md_path.read_text(encoding="utf-8")
    assert "## Adaptive conformal intervals" in markdown
    assert "over the last 6 development years" in markdown
    assert "point model (ridge)" in markdown
    assert "| release_year | n | split | aci_0.5 | aci_2 |" in markdown
    assert "| release_year | n | aci_0.5 | aci_2 |" in markdown
    without = interval_markdown(results, by_year, by_genre, metadata)
    assert "Adaptive conformal" not in without


def test_adaptive_pivot(adaptive_setup) -> None:
    table = adaptive_table(adaptive_setup)
    wide = adaptive_pivot(table)
    assert wide.index.name == "release_year"
    assert list(wide.columns) == ["n", "split", "aci_0.5", "aci_2"]
    split = adaptive_setup["split"].per_step
    np.testing.assert_allclose(wide["split"], split["coverage"])
    assert wide["n"].tolist() == split["n"].tolist()
    blocks = table.assign(val_end=table["val_start"] + 1)
    assert adaptive_pivot(blocks, "level").index.name == "years"


def slate_evaluation() -> SlateEvaluation:
    rows = []
    for k, (year, observed) in enumerate([(2010, 5.0), (2011, 9.0)]):
        for method, std, lower, upper in (
            ("independent", 0.0, 6.0, 8.0),
            ("year_effect", 0.2, 4.0, 10.0),
        ):
            covered = lower <= observed <= upper
            rows.append(
                {
                    "method": method,
                    "fold": k,
                    "release_year": year,
                    "n_releases": 40,
                    "year_std": std,
                    "observed": observed,
                    "mean": 7.2,
                    "median": 7.0,
                    "lower": lower,
                    "upper": upper,
                    "covered": float(covered),
                    "below": float(observed < lower),
                    "above": float(observed > upper),
                    "width_log": float(np.log1p(upper) - np.log1p(lower)),
                    "interval_score_log": 1.0 if covered else 3.0,
                    "crps_log": 0.2 if covered else 0.4,
                    "pit": 0.3,
                    "log_ratio": float(np.log1p(observed) - np.log1p(7.0)),
                }
            )
    folds = pd.DataFrame(
        {
            "fold": [0, 1],
            "train_start": [2000, 2000],
            "train_end": [2009, 2010],
            "val_start": [2010, 2011],
            "val_end": [2010, 2011],
            "n_train": [300, 340],
            "n_val": [40, 40],
            "n_purged": [0, 0],
        }
    )
    effects = pd.DataFrame(
        {
            "fold": [0, 1],
            "n_years": [4, 4],
            "first_year": [2006, 2007],
            "variance": [0.04, 0.04],
            "std": [0.2, 0.2],
        }
    )
    return SlateEvaluation(
        per_slate=pd.DataFrame(rows).loc[:, list(SLATE_COLUMNS)],
        year_effects=effects,
        alpha=0.1,
        n_draws=1000,
        folds=folds,
    )


def test_slate_report(tmp_path: Path) -> None:
    evaluation = slate_evaluation()
    metadata = {
        "source": "synthetic",
        "config": {
            "intervals": {"point_model": "lightgbm", "scale_model": "ridge"},
            "slate": {"year_effect_years": 4},
        },
    }
    json_path, md_path = write_slate_report(evaluation, tmp_path, metadata)
    assert json_path.name == "slate_forecasts.json"
    record = json.loads(json_path.read_text(encoding="utf-8"))
    assert [row["method"] for row in record["summary"]] == [
        "independent",
        "year_effect",
    ]
    assert len(record["slates"]) == 4
    assert [row["score"] for row in record["paired_tests"]] == [
        "interval_score_log",
        "crps_log",
    ]
    markdown = md_path.read_text(encoding="utf-8")
    assert "(point model: lightgbm; scale model: ridge)" in markdown
    assert "central 90% intervals of the draws" in markdown
    assert "| 0 | 2010 | 2006-2009 | 4 | 0.0400 | 0.2000 |" in markdown
    assert "| Independent | 2 | 0 | 0.00 (0.00, 0.66) |" in markdown
    assert "| Year effect | 2 | 2 | 1.00 (0.34, 1.00) |" in markdown
    assert "| Interval score log | -2.0000 | 2 of 2 |" in markdown
    assert "| 2010 | Independent | 40 | 5.000 | 7.000 | 6.000 to 8.000 | no |" in (
        markdown
    )
    plain = slate_markdown(evaluation)
    assert "(point model: the point model; scale model: the scale model)" in plain
    assert "latest training years" in plain


def test_interval_design_names_the_link_of_the_scale_model() -> None:
    settings = {"point_model": "ridge", "scale_model": "ridge", "scale_folds": 3}
    methods = ["normalized", "conformal_distribution", "gaussian"]
    metadata = {"config": {"intervals": settings}}
    normalized, distribution, gaussian = interval_design(metadata, methods)
    assert "ridge, fitted on absolute residuals" in normalized
    assert "scale model ridge with identity link" in distribution
    assert "fitted on the log of the absolute residuals" in gaussian
    settings["scale_link"] = "log"
    normalized, distribution, _ = interval_design(metadata, methods)
    assert "fitted on the log of the absolute residuals" in normalized
    assert "scale model ridge with log link" in distribution


def test_package_exports_the_writers_of_every_module() -> None:
    assert all(hasattr(reports, name) for name in reports.__all__)
    writers = set()
    for info in pkgutil.iter_modules(reports.__path__):
        module = importlib.import_module(f"{reports.__name__}.{info.name}")
        writers |= {
            name
            for name, value in vars(module).items()
            if name.startswith("write_")
            and name.endswith("_report")
            and value.__module__ == module.__name__
        }
    assert len(writers) >= 19
    assert writers <= set(reports.__all__)
