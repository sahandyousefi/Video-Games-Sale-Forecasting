import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from vgsales.data.splits import ExpandingWindowSplit
from vgsales.evaluation.probabilistic import gaussian_crps
from vgsales.evaluation.slate import (
    SLATE_COLUMNS,
    SLATE_METHODS,
    SUMMARY_COLUMNS,
    YEAR_EFFECT_COLUMNS,
    evaluate_slates,
    sample_crps,
)
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.gaussian import GaussianRegressor


class OnX(RegressorMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnX":
        self.model_ = LinearRegression().fit(X[["x"]], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[["x"]])


def make_frame(
    n_years: int = 30, per_year: int = 60
) -> tuple[pd.DataFrame, np.ndarray]:
    """Log sales with a year effect of sd 0.3 and release noise of sd 0.4."""
    rng = np.random.default_rng(0)
    years = np.repeat(np.arange(2000, 2000 + n_years), per_year)
    x = rng.normal(size=years.size)
    effect = rng.normal(scale=0.3, size=n_years)[years - 2000]
    z = 4.0 + 0.5 * x + effect + rng.normal(scale=0.4, size=years.size)
    frame = pd.DataFrame(
        {
            "x": x,
            "release_year": years,
            GROUP_COLUMN: [f"title {i}" for i in range(years.size)],
        }
    )
    return frame, np.expm1(z)


def gaussian() -> GaussianRegressor:
    return GaussianRegressor(OnX(), OnX(), alpha=0.1, scale_folds=None)


def evaluate(X: pd.DataFrame, y: np.ndarray, **kwargs: object):
    arguments = {
        "alpha": 0.1,
        "year_effect_years": 8,
        "min_train_years": 4,
        "group_column": GROUP_COLUMN,
        "n_draws": 4000,
        "seed": 0,
        **kwargs,
    }
    cv = ExpandingWindowSplit(n_splits=12, min_train_years=12)
    return evaluate_slates(gaussian(), OnX(), X, y, cv, **arguments)


def test_sample_crps_matches_the_double_sum_and_the_gaussian() -> None:
    draws = np.array([0.3, -1.2, 2.0, 0.7, 0.7])
    brute = np.mean(np.abs(draws - 0.5)) - 0.5 * np.mean(
        np.abs(draws[:, None] - draws[None, :])
    )
    assert sample_crps(draws, 0.5) == pytest.approx(brute)
    normal = np.random.default_rng(0).normal(1.0, 2.0, 200_000)
    expected = gaussian_crps([0.4], [1.0], [2.0])
    assert sample_crps(normal, 0.4) == pytest.approx(expected, rel=0.01)
    assert sample_crps([2.0], 2.0) == 0.0
    with pytest.raises(ValueError, match="empty"):
        sample_crps([], 1.0)
    with pytest.raises(ValueError, match="finite"):
        sample_crps([1.0, np.nan], 1.0)


@pytest.fixture(scope="module")
def evaluation():
    X, y = make_frame()
    return X, y, evaluate(X, y)


def test_one_slate_per_validation_year(evaluation) -> None:
    X, y, result = evaluation
    table = result.per_slate
    assert list(table.columns) == list(SLATE_COLUMNS)
    assert len(table) == 2 * 12
    assert table["method"].tolist() == list(SLATE_METHODS) * 12
    assert sorted(table["release_year"].unique()) == list(range(2018, 2030))
    assert (table["n_releases"] == 60).all()
    first = table.iloc[0]
    expected = y[X["release_year"].to_numpy() == first["release_year"]].sum()
    assert first["observed"] == pytest.approx(expected)
    independent = table[table["method"] == "independent"]
    assert (independent["year_std"] == 0.0).all()
    assert (
        (table["lower"] <= table["median"]) & (table["median"] <= table["upper"])
    ).all()
    assert table["pit"].between(0.0, 1.0).all()

    effects = result.year_effects
    assert list(effects.columns) == list(YEAR_EFFECT_COLUMNS)
    assert effects["n_years"].tolist() == [8] * 12
    assert effects["first_year"].tolist() == list(range(2010, 2022))
    shared = table[table["method"] == "year_effect"]
    np.testing.assert_allclose(shared["year_std"], effects["std"])
    assert result.alpha == 0.1
    assert result.n_draws == 4000
    assert result.folds["val_start"].tolist() == list(range(2018, 2030))


def test_the_year_effect_widens_slate_intervals(evaluation) -> None:
    _, _, result = evaluation
    table = result.per_slate
    width = table.pivot_table(
        index="release_year", columns="method", values="width_log"
    )
    assert (width["year_effect"] > width["independent"]).all()
    summary = result.summary()
    assert list(summary.index) == list(SLATE_METHODS)
    assert list(summary.columns) == list(SUMMARY_COLUMNS)
    assert summary["n_slates"].tolist() == [12, 12]
    # Releases of one year share a shock of sd 0.3, so independent draws
    # understate the spread of the total.
    assert summary.loc["independent", "coverage"] < 0.6
    assert summary.loc["year_effect", "coverage"] >= 0.8
    assert (summary["coverage_low"] <= summary["coverage"]).all()

    tests = result.paired_tests()
    assert list(tests.index) == ["interval_score_log", "crps_log"]
    assert tests["n_slates"].tolist() == [12, 12]
    differences = table.pivot_table(
        index="release_year", columns="method", values="interval_score_log"
    )
    expected = (differences["year_effect"] - differences["independent"]).mean()
    assert tests.loc["interval_score_log", "mean_diff"] == pytest.approx(expected)
    assert tests.loc["interval_score_log", "p_min"] == pytest.approx(2.0**-11)


def test_draws_are_reproducible() -> None:
    X, y = make_frame(n_years=20, per_year=30)
    cv = ExpandingWindowSplit(n_splits=2, min_train_years=15)
    arguments = {
        "alpha": 0.2,
        "year_effect_years": 4,
        "min_train_years": 5,
        "n_draws": 500,
        "seed": 3,
    }
    first = evaluate_slates(gaussian(), OnX(), X, y, cv, **arguments)
    second = evaluate_slates(gaussian(), OnX(), X, y, cv, **arguments)
    pd.testing.assert_frame_equal(first.per_slate, second.per_slate)


def test_evaluate_slates_validates_inputs() -> None:
    X, y = make_frame(n_years=20, per_year=30)
    cv = ExpandingWindowSplit(n_splits=2, min_train_years=10)
    with pytest.raises(ValueError, match="year effect of the training years"):
        evaluate_slates(
            gaussian(),
            OnX(),
            X,
            y,
            cv,
            alpha=0.1,
            year_effect_years=15,
            min_train_years=5,
        )
    with pytest.raises(ValueError, match="alpha"):
        evaluate_slates(
            gaussian(),
            OnX(),
            X,
            y,
            cv,
            alpha=1.0,
            year_effect_years=2,
            min_train_years=2,
        )
    with pytest.raises(TypeError, match="no predictive distribution"):
        evaluate_slates(
            OnX(), OnX(), X, y, cv, alpha=0.1, year_effect_years=2, min_train_years=2
        )
    with pytest.raises(ValueError, match="release_year"):
        evaluate_slates(
            gaussian(),
            OnX(),
            X.drop(columns="release_year"),
            y,
            cv,
            alpha=0.1,
            year_effect_years=2,
            min_train_years=2,
        )
