import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from vgsales.data.splits import ExpandingWindowSplit
from vgsales.evaluation.interval_cv import cross_validate_intervals
from vgsales.evaluation.reports import scale_link_record
from vgsales.evaluation.scale_links import (
    LINK_SCORES,
    ScaleLinkComparison,
    compare_scale_links,
)
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.conformal import SplitConformalRegressor
from vgsales.models.conformal_distribution import ConformalDistributionRegressor
from vgsales.models.normalized import NormalizedConformalRegressor


class OnX(RegressorMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnX":
        self.model_ = LinearRegression().fit(X[["x"]], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[["x"]])


CV = ExpandingWindowSplit(n_splits=3, min_train_years=5, group_column=GROUP_COLUMN)


def make_frame(n: int = 4000, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Log sales whose spread is the exponential of a linear function of x."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x": x,
            "release_year": rng.integers(2000, 2012, size=n),
            GROUP_COLUMN: [f"title {i // 2}" for i in range(n)],
        }
    )
    z = 3.0 + 0.5 * x + 0.3 * np.exp(0.9 * x) * rng.normal(size=n)
    return frame, np.expm1(np.maximum(z, 0.0))


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, np.ndarray]:
    return make_frame()


@pytest.fixture(scope="module")
def comparison(data: tuple[pd.DataFrame, np.ndarray]) -> ScaleLinkComparison:
    X, y = data
    models = {
        "normalized": NormalizedConformalRegressor(OnX(), OnX()),
        "conformal_distribution": ConformalDistributionRegressor(
            OnX(), OnX(), random_state=0
        ),
    }
    return compare_scale_links(
        models, X, y, CV, groups=X[GROUP_COLUMN], alpha=0.1, n_levels=19, seed=0
    )


def test_log_link_scores_better_on_a_log_linear_spread(
    comparison: ScaleLinkComparison,
) -> None:
    summary = comparison.summary()
    assert list(summary.index) == [
        ("normalized", "identity"),
        ("normalized", "log"),
        ("conformal_distribution", "identity"),
        ("conformal_distribution", "log"),
    ]
    for method in ("normalized", "conformal_distribution"):
        identity, log = summary.loc[(method, "identity")], summary.loc[(method, "log")]
        assert identity["top_floored_share"] > 0.2 > 0.05 > log["top_floored_share"]
        assert log["interval_score_log"] < identity["interval_score_log"]
        assert log["coverage_spread"] < identity["coverage_spread"]
        assert log["in_set"] and not identity["in_set"]
        for row in (identity, log):
            assert row["coverage"] == pytest.approx(0.9, abs=0.03)
    assert summary["crps_grid_log"].isna().tolist() == [True, True, False, False]


def test_paired_tests_compare_the_fold_scores(comparison: ScaleLinkComparison) -> None:
    tests = comparison.paired_tests()
    assert list(tests.loc["normalized"].index) == list(LINK_SCORES[:2])
    assert list(tests.loc["conformal_distribution"].index) == list(LINK_SCORES)
    row = tests.loc[("normalized", "interval_score_log")]
    links = comparison.results["normalized"]
    difference = (
        links["log"].per_fold["interval_score_log"]
        - links["identity"].per_fold["interval_score_log"]
    )
    assert row["median_diff"] == pytest.approx(difference.median())
    assert (row["n_better"], row["n_folds"]) == ((difference < 0).sum(), 3)
    assert row["p_value"] >= row["p_min"] == pytest.approx(0.25)
    assert row["p_titles"] < 0.1
    assert np.isnan(tests.loc[("normalized", "crps3_log"), "p_titles"])


def test_each_link_equals_its_own_cross_validation(
    data: tuple[pd.DataFrame, np.ndarray], comparison: ScaleLinkComparison
) -> None:
    X, y = data
    model = NormalizedConformalRegressor(OnX(), OnX(), scale_link="log")
    expected = cross_validate_intervals(model, X, y, CV, alpha=0.1, n_levels=19)
    result = comparison.results["normalized"]["log"]
    pd.testing.assert_frame_equal(result.predictions, expected.predictions)


def test_record_is_plain_data(comparison: ScaleLinkComparison) -> None:
    record = scale_link_record(comparison)
    assert [row["link"] for row in record["summary"]] == ["identity", "log"] * 2
    assert record["summary"][0]["crps_grid_log"] is None
    assert len(record["paired_tests"]) == 5
    assert set(record["model_sets"]) == {"normalized", "conformal_distribution"}


def test_models_need_a_scale_model(data: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, y = data
    settings = {"groups": X[GROUP_COLUMN], "alpha": 0.1}
    with pytest.raises(ValueError, match="must not be empty"):
        compare_scale_links({}, X, y, CV, **settings)
    models = {
        "conformal": SplitConformalRegressor(OnX()),
        "unscaled": ConformalDistributionRegressor(OnX()),
    }
    with pytest.raises(ValueError, match=r"\['conformal', 'unscaled'\]"):
        compare_scale_links(models, X, y, CV, **settings)
