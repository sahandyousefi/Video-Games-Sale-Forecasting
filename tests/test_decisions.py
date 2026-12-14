import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from vgsales.data.splits import ExpandingWindowSplit
from vgsales.evaluation.decisions import (
    FOLD_COLUMNS,
    MARKUP,
    MURPHY_COLUMNS,
    POINT,
    SUMMARY_COLUMNS,
    TEST_COLUMNS,
    critical_fractile,
    evaluate_decisions,
    log_quantiles,
    markup,
    newsvendor_cost,
)
from vgsales.evaluation.murphy import murphy_dominance, murphy_integral
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.conformal_distribution import ConformalDistributionRegressor
from vgsales.models.gaussian import GaussianRegressor
from vgsales.models.recalibration import RecalibratedRegressor


class OnX(RegressorMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnX":
        self.model_ = LinearRegression().fit(X[["x"]], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[["x"]])


class FixedGrid(RegressorMixin, BaseEstimator):
    """Quantile grid model with quantiles equal to the levels themselves."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "FixedGrid":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), 0.5)

    def predict_quantile_grid(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        levels = np.array([0.25, 0.5, 0.75])
        return levels, np.tile(levels, (len(X), 1))


def make_frame(
    n_years: int = 16, per_year: int = 120
) -> tuple[pd.DataFrame, np.ndarray]:
    """Log sales with homoscedastic Gaussian noise of sd 0.6, all positive."""
    rng = np.random.default_rng(0)
    years = np.repeat(np.arange(2000, 2000 + n_years), per_year)
    x = rng.normal(size=years.size)
    z = 3.0 + 0.4 * x + rng.normal(scale=0.6, size=years.size)
    frame = pd.DataFrame(
        {
            "x": x,
            "release_year": years,
            GROUP_COLUMN: [f"title {i}" for i in range(years.size)],
        }
    )
    return frame, np.expm1(np.maximum(z, 0.0))


@pytest.fixture(scope="module")
def evaluation():
    X, y = make_frame()
    cv = ExpandingWindowSplit(n_splits=4, val_years=1, min_train_years=8)
    gaussian = GaussianRegressor(OnX(), OnX(), alpha=0.1, scale_folds=None)
    return evaluate_decisions(
        {"gaussian": gaussian},
        OnX(),
        X,
        y,
        cv,
        underage_costs=(1.0, 9.0),
        overage_cost=1.0,
        calibration_years=2,
    )


def test_critical_fractile_and_cost():
    assert critical_fractile(3.0, 1.0) == pytest.approx(0.75)
    cost = newsvendor_cost([2.0, 2.0, 2.0], [1.0, 2.0, 4.0], 3.0, 0.5)
    np.testing.assert_allclose(cost, [3.0, 0.0, 1.0])
    # The cost is the pinball loss at the critical fractile scaled by cu + co.
    y, q, tau = np.array([5.0, 1.0]), np.array([3.0, 2.0]), 0.75
    pinball = np.maximum(tau * (y - q), (tau - 1) * (y - q))
    np.testing.assert_allclose(newsvendor_cost(y, q, 3.0, 1.0), 4.0 * pinball)
    with pytest.raises(ValueError, match="positive"):
        critical_fractile(0.0, 1.0)
    with pytest.raises(ValueError, match="same shape"):
        newsvendor_cost([1.0], [1.0, 2.0], 1.0, 1.0)


def test_markup_is_the_one_sided_conformal_quantile():
    residuals = np.arange(1.0, 20.0)
    # ceil(20 * 0.9) = 18th smallest of 19 residuals.
    assert markup(residuals, 0.9) == 18.0
    assert markup(residuals, 0.5) == 10.0
    assert markup(residuals, 0.99) == 19.0


def test_log_quantiles_of_a_parametric_distribution_and_a_grid():
    X, y = make_frame(n_years=12, per_year=40)
    model = GaussianRegressor(OnX(), OnX(), alpha=0.1, scale_folds=None)
    model.fit(X, np.log1p(y))
    quantiles = log_quantiles(model, X.head(5), [0.5, 0.9])
    loc, scale = model.predict_distribution(X.head(5))
    np.testing.assert_allclose(quantiles[:, 0], loc)
    np.testing.assert_allclose(quantiles[:, 1], loc + scale * stats.norm.ppf(0.9))
    grid = log_quantiles(FixedGrid(), X.head(3), [0.1, 0.375, 0.6, 0.9])
    np.testing.assert_allclose(grid[0], [0.25, 0.375, 0.6, 0.75])
    with pytest.raises(TypeError, match="no predictive distribution"):
        log_quantiles(OnX().fit(X, y), X.head(2), [0.5])


def test_evaluation_tables(evaluation):
    assert evaluation.rules == (POINT, MARKUP, "gaussian")
    assert evaluation.fractiles == pytest.approx((0.5, 0.9))
    assert tuple(evaluation.per_fold.columns) == FOLD_COLUMNS
    assert len(evaluation.per_fold) == 3 * 2 * 4
    assert set(evaluation.per_fold["n"]) == {120}
    assert len(evaluation.quantities) == 3 * 2 * 4 * 120
    assert len(evaluation.markups) == 2 * 4
    assert (evaluation.markups["n_calibration"] == 240).all()
    point = evaluation.quantities.loc[evaluation.quantities["rule"] == POINT]
    low, high = (point.loc[point["fractile"] == t, "quantity"] for t in (0.5, 0.9))
    np.testing.assert_array_equal(low.to_numpy(), high.to_numpy())
    assert (evaluation.quantities["quantity"] >= 0).all()


def test_summary_and_tests(evaluation):
    summary = evaluation.summary()
    assert tuple(summary.columns) == SUMMARY_COLUMNS
    assert list(summary.index.get_level_values("rule")[:3]) == [
        POINT,
        MARKUP,
        "gaussian",
    ]
    assert (summary.xs(POINT, level="rule")["relative_cost"] == 1.0).all()
    assert summary.loc[(0.9, POINT), "underage_cost"] == 9.0
    # Quantiles at the fractile reach it in stock and beat the point forecast.
    for rule in (MARKUP, "gaussian"):
        row = summary.loc[(0.9, rule)]
        assert abs(row["in_stock"] - 0.9) < 0.05
        assert row["relative_cost"] < 0.85
    tests = evaluation.paired_tests()
    assert tuple(tests.columns) == TEST_COLUMNS
    assert len(tests) == 2 * 2
    assert tests.loc[(0.9, "gaussian"), "n_better"] == 4
    assert math.isclose(tests.loc[(0.9, "gaussian"), "p_min"], 0.125)


def test_murphy_curves_integrate_to_the_costs(evaluation):
    curves = evaluation.murphy_curves()
    assert list(curves.columns) == ["fractile", "threshold", *evaluation.rules]
    assert len(curves) == 2 * evaluation.n_thresholds
    summary = evaluation.summary()
    for fractile, cu in zip(evaluation.fractiles, (1.0, 9.0), strict=True):
        y, quantities = evaluation.fractile_forecasts(fractile)
        assert y.size == 4 * 120
        block = curves[curves["fractile"] == fractile]
        theta = block["threshold"].to_numpy()
        assert theta[0] == pytest.approx(
            min(y.min(), *map(np.min, quantities.values()))
        )
        assert (np.diff(np.log1p(theta)) > 0).all()
        for rule, quantity in quantities.items():
            # Area under the curve times cu + co is the mean newsvendor cost.
            area = murphy_integral(quantity, y, fractile) * (cu + 1.0)
            assert area == pytest.approx(summary.loc[(fractile, rule), "cost"])


def test_murphy_summary_compares_every_rule_with_point(evaluation):
    table = evaluation.murphy_summary()
    assert tuple(table.columns) == MURPHY_COLUMNS
    assert list(table.index) == [
        (t, rule) for t in evaluation.fractiles for rule in (MARKUP, "gaussian")
    ]
    shares = table[["share_below", "share_above"]]
    assert ((shares >= 0) & (shares <= 1)).all().all()
    assert (shares.sum(axis=1) <= 1.0).all()
    y, quantities = evaluation.fractile_forecasts(0.9)
    exact = murphy_dominance(quantities["gaussian"], quantities[POINT], y, 0.9)
    row = table.loc[(0.9, "gaussian")]
    assert row["dominates_point"] == exact.a_dominates
    assert row["max_excess"] == pytest.approx(exact.max_excess_a)
    # At the 0.9 fractile the quantiles of the distribution beat the point
    # forecast at most thresholds.
    assert row["share_below"] > row["share_above"]


def test_invalid_arguments():
    X, y = make_frame(n_years=12, per_year=30)
    cv = ExpandingWindowSplit(n_splits=2, val_years=1, min_train_years=8)
    gaussian = GaussianRegressor(OnX(), OnX(), scale_folds=None)
    with pytest.raises(ValueError, match="reserved"):
        evaluate_decisions({POINT: gaussian}, OnX(), X, y, cv)
    with pytest.raises(ValueError, match="duplicates"):
        evaluate_decisions({"g": gaussian}, OnX(), X, y, cv, underage_costs=(2, 2))
    with pytest.raises(ValueError, match="at least one predictive"):
        evaluate_decisions({}, OnX(), X, y, cv)
    with pytest.raises(TypeError, match="no predictive distribution"):
        evaluate_decisions({"ols": OnX()}, OnX(), X, y, cv)
    with pytest.raises(ValueError, match="n_thresholds"):
        evaluate_decisions({"g": gaussian}, OnX(), X, y, cv, n_thresholds=1)
    with pytest.raises(TypeError, match="n_thresholds"):
        evaluate_decisions({"g": gaussian}, OnX(), X, y, cv, n_thresholds=10.0)


def test_recalibrated_distribution_sets_quantities_from_its_grid():
    X, y = make_frame()
    cv = ExpandingWindowSplit(n_splits=2, val_years=1, min_train_years=8)
    base = GaussianRegressor(OnX(), OnX(), alpha=0.1, scale_folds=None)
    result = evaluate_decisions(
        {"recalibrated": RecalibratedRegressor(base, n_levels=19)},
        OnX(),
        X,
        y,
        cv,
        underage_costs=(1.0, 9.0),
        overage_cost=1.0,
    )
    assert result.rules == (POINT, MARKUP, "recalibrated")
    rows = result.quantities.loc[result.quantities["rule"] == "recalibrated"]
    by_fractile = rows.pivot_table(
        index=rows.index, columns="fractile", values="quantity"
    )
    assert (by_fractile[0.9] > by_fractile[0.5]).all()
    in_stock = result.summary().xs("recalibrated", level="rule")["in_stock"]
    assert in_stock.loc[0.9] > in_stock.loc[0.5]


def test_conformal_distribution_sets_quantities_from_its_grid():
    X, y = make_frame()
    cv = ExpandingWindowSplit(n_splits=2, val_years=1, min_train_years=8)
    model = ConformalDistributionRegressor(OnX(), n_levels=19, random_state=0)
    result = evaluate_decisions(
        {"conformal_distribution": model},
        OnX(),
        X,
        y,
        cv,
        underage_costs=(1.0, 9.0),
        overage_cost=1.0,
    )
    assert result.rules == (POINT, MARKUP, "conformal_distribution")
    rows = result.quantities.loc[result.quantities["rule"] == "conformal_distribution"]
    by_fractile = rows.pivot_table(
        index=rows.index, columns="fractile", values="quantity"
    )
    assert (by_fractile[0.9] > by_fractile[0.5]).all()
    in_stock = result.summary().xs("conformal_distribution", level="rule")["in_stock"]
    assert in_stock.loc[0.9] == pytest.approx(0.9, abs=0.06)
