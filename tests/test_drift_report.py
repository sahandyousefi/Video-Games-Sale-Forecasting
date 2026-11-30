import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

from vgsales.config import config_from_dict
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.dataset import prepare_dataset
from vgsales.evaluation.reports import (
    DRIFT_JSON,
    DRIFT_MARKDOWN,
    SYNTHETIC,
    drift_markdown,
    write_drift_report,
)
from vgsales.evaluation.significance import holm_adjust
from vgsales.monitoring.report import (
    DRIFT_COLUMNS,
    PREDICTION,
    DriftSettings,
    column_drift,
    drift_report,
    largest_change,
    unseen_share,
)

NUMERIC = ["age", "score"]
CATEGORICAL = ["platform", "genre"]


def frame(rng: np.random.Generator, n: int, shift: float = 0.0) -> pd.DataFrame:
    platforms = ["a", "b", "c", "d"]
    weights = [0.4, 0.3, 0.2, 0.1] if shift == 0 else [0.1, 0.2, 0.3, 0.4]
    score = rng.normal(7.0, 1.0, n)
    score[rng.random(n) < 0.2] = np.nan
    return pd.DataFrame(
        {
            "age": rng.gamma(2.0, 1.0, n) + shift,
            "score": score,
            "platform": rng.choice(platforms, size=n, p=weights),
            "genre": rng.choice(["action", "sports", "puzzle"], size=n),
        }
    )


def report_of(reference: pd.DataFrame, current: pd.DataFrame, **kwargs):
    return drift_report(
        reference, current, numeric=NUMERIC, categorical=CATEGORICAL, **kwargs
    )


def test_samples_from_one_distribution_are_stable() -> None:
    rng = np.random.default_rng(0)
    report = report_of(frame(rng, 3000), frame(rng, 500))
    assert list(report.table.columns) == list(DRIFT_COLUMNS)
    assert list(report.table.index) == [*NUMERIC, *CATEGORICAL]
    assert (report.table["status"] == "stable").all()
    assert report.flagged().empty
    summary = report.summary()
    assert summary["status_counts"] == {"stable": 4, "moderate": 0, "major": 0}
    assert summary["prediction"] is None
    assert (summary["n_reference"], summary["n_current"]) == (3000, 500)


def test_shifted_columns_are_flagged_with_holm_adjusted_p_values() -> None:
    rng = np.random.default_rng(1)
    report = report_of(frame(rng, 3000), frame(rng, 500, shift=1.0))
    table = report.table
    assert table.loc["age", "status"] == "major"
    assert table.loc["platform", "status"] == "major"
    assert table.loc["genre", "status"] == "stable"
    np.testing.assert_allclose(table["p_holm"], holm_adjust(table["p_value"]))
    flagged = report.flagged()
    assert set(flagged.index) == {"platform", "age"}
    assert flagged["psi"].is_monotonic_decreasing
    assert report.summary()["flagged"] == list(flagged.index)
    # Shares of a and d swap between 0.4 and 0.1.
    assert table.loc["platform", "largest_change"][:2] in {"a:", "d:"}


def test_prediction_drift_is_tested_on_its_own() -> None:
    rng = np.random.default_rng(2)
    reference, current = frame(rng, 2000), frame(rng, 400)
    report = report_of(
        reference,
        current,
        reference_predictions=rng.lognormal(0.0, 1.0, 2000),
        current_predictions=rng.lognormal(1.0, 1.0, 400),
    )
    table = report.table
    row = table.loc[PREDICTION]
    assert row["kind"] == PREDICTION
    assert row["p_holm"] == row["p_value"]
    assert row["status"] == "major"
    inputs = table.drop(index=PREDICTION)
    np.testing.assert_allclose(inputs["p_holm"], holm_adjust(inputs["p_value"]))
    assert report.summary()["prediction"] == "major"
    assert PREDICTION not in report.summary()["flagged"]


def test_status_needs_both_an_effect_and_a_significant_test() -> None:
    settings = DriftSettings()
    assert settings.status(0.4, 0.2) == "stable"
    assert settings.status(0.05, 1e-6) == "stable"
    assert settings.status(0.15, 1e-6) == "moderate"
    assert settings.status(0.3, 1e-6) == "major"
    assert settings.status(0.3, float("nan")) == "stable"
    with pytest.raises(ValueError, match="alpha"):
        DriftSettings(alpha=1.0)
    with pytest.raises(ValueError, match="thresholds"):
        DriftSettings(moderate=0.3, major=0.2)


def test_column_drift_fills_only_the_statistics_of_its_kind() -> None:
    rng = np.random.default_rng(6)
    current = np.append(rng.normal(size=40), [np.nan] * 20)
    numeric = column_drift(rng.normal(size=200), current, "numeric")
    assert numeric["test"] == "ks"
    assert numeric["missing_current"] == pytest.approx(1 / 3)
    assert np.isnan(numeric["unseen_current"]) and np.isnan(numeric["dof"])
    assert numeric["largest_change"] == ""
    categorical = column_drift(["a", "b", "a"], ["a", "c"], "categorical")
    assert categorical["test"] == "chi2"
    assert categorical["unseen_current"] == pytest.approx(0.5)
    assert np.isnan(categorical["median_reference"])
    with pytest.raises(ValueError, match="unknown column kind"):
        column_drift([1.0], [1.0], "text")


def test_discrete_numeric_columns_use_the_chi_square_test() -> None:
    # A holiday flag that drops from 30% to 0%: the KS test is conservative here.
    reference = pd.Series([1] * 300 + [0] * 700)
    current = pd.Series([0.0] * 60)
    row = column_drift(reference, current, "numeric")
    assert row["test"] == "chi2"
    assert row["dof"] == 1
    assert row["p_value"] < ks_2samp(reference, current).pvalue
    assert row["p_value"] < 1e-4
    same = column_drift(reference, reference.astype(float), "numeric")
    assert same["statistic"] == pytest.approx(0.0)


def test_category_helpers() -> None:
    reference = pd.Series(["a"] * 6 + ["b"] * 4)
    current = pd.Series(["a"] * 2 + ["c"] * 6 + [None] * 2)
    assert unseen_share(reference, current) == pytest.approx(0.75)
    assert np.isnan(unseen_share(reference, pd.Series([None, None])))
    assert largest_change(reference, current, None) == "other: 0.000 to 0.600"


def test_invalid_inputs_are_rejected() -> None:
    rng = np.random.default_rng(3)
    reference, current = frame(rng, 100), frame(rng, 50)
    with pytest.raises(ValueError, match="both frames or for neither"):
        report_of(reference, current, reference_predictions=np.ones(100))
    with pytest.raises(ValueError, match="align"):
        report_of(
            reference,
            current,
            reference_predictions=np.ones(100),
            current_predictions=np.ones(49),
        )
    with pytest.raises(ValueError, match="missing columns"):
        report_of(reference, current.drop(columns="genre"))
    with pytest.raises(ValueError, match="at least one row"):
        report_of(reference, current.iloc[:0])
    with pytest.raises(ValueError, match="no columns"):
        drift_report(reference, current, numeric=[], categorical=[])


def test_default_columns_skip_the_release_year() -> None:
    config = config_from_dict({"seed": 3, "split": {"min_train_years": 5}})
    raw = make_synthetic(SyntheticSpec(n_titles=900), seed=3)
    dataset = prepare_dataset(raw, config)
    X_dev, _ = dataset.development()
    X_test, _ = dataset.holdout()
    report = drift_report(X_dev, X_test)
    assert RELEASE_YEAR not in report.table.index
    assert {"console", "critic_score", "platform_age_years"} <= set(report.table.index)


def test_report_files(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    report = report_of(
        frame(rng, 1000),
        frame(rng, 300, shift=1.0),
        reference_predictions=rng.lognormal(size=1000),
        current_predictions=rng.lognormal(size=300),
        reference_label="fitting years",
        current_label="batch",
    )
    metadata = {"source": SYNTHETIC, "version": "test", "bundle_path": "b.joblib"}
    json_path, md_path = write_drift_report(report, tmp_path, metadata)
    assert (json_path.name, md_path.name) == (DRIFT_JSON, DRIFT_MARKDOWN)
    record = json.loads(json_path.read_text())
    assert set(record["summary"]["flagged"]) == {"platform", "age"}
    assert record["metadata"]["source"] == SYNTHETIC
    columns = {row["column"]: row for row in record["columns"]}
    assert set(columns) == {*NUMERIC, *CATEGORICAL, PREDICTION}
    assert columns["age"]["dof"] is None
    markdown = md_path.read_text()
    assert markdown.startswith("# Drift report: batch against fitting years")
    assert "The data are synthetic" in markdown
    assert "## Numeric inputs and predicted sales" in markdown
    assert "## Categorical inputs" in markdown
    assert "Bundle file: b.joblib" in markdown
    assert "2 of 4 monitored input columns are flagged" in markdown


def test_markdown_without_flags_or_categorical_columns() -> None:
    rng = np.random.default_rng(5)
    report = drift_report(
        frame(rng, 500), frame(rng, 200), numeric=NUMERIC, categorical=[]
    )
    markdown = drift_markdown(report)
    assert "None of the 2 monitored input columns is flagged." in markdown
    assert "## Categorical inputs" not in markdown
    assert "## Numeric inputs\n" in markdown
