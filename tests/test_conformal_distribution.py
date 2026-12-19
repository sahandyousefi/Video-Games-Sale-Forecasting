import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from vgsales.evaluation.probabilistic import quantile_grid
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.conformal import calibration_split
from vgsales.models.conformal_distribution import (
    CONFORMAL_DISTRIBUTION_DIAGNOSTICS,
    ConformalDistributionRegressor,
    conformal_pit,
    conformal_ranks,
)
from vgsales.models.normalized import NormalizedConformalRegressor


class OnX(RegressorMixin, BaseEstimator):
    """Linear regression on ``x`` that records its training years."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnX":
        self.model_ = LinearRegression().fit(X[["x"]], y)
        self.years_ = (int(X["release_year"].min()), int(X["release_year"].max()))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[["x"]])


class OnAbsX(RegressorMixin, BaseEstimator):
    """Linear regression on ``|x|``, a scale model for the tests."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnAbsX":
        self.model_ = LinearRegression().fit(np.abs(X[["x"]]), y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(np.abs(X[["x"]]))


def make_frame(
    n: int = 6000,
    seed: int = 0,
    skewed: bool = False,
    heteroscedastic: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Linear signal with Gaussian or right-skewed noise, exchangeable by year."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x": x,
            "release_year": rng.integers(2000, 2010, size=n),
            GROUP_COLUMN: [f"title {seed} {i}" for i in range(n)],
        }
    )
    noise = rng.exponential(size=n) - 1.0 if skewed else rng.normal(size=n)
    scale = 0.2 + 0.6 * np.abs(x) if heteroscedastic else 0.5
    return frame, 1.0 + 0.5 * x + scale * noise


def test_conformal_ranks() -> None:
    levels = quantile_grid(19)
    np.testing.assert_array_equal(conformal_ranks(19, levels), np.arange(1, 20))
    np.testing.assert_array_equal(conformal_ranks(39, [0.05, 0.5, 0.95]), [2, 20, 38])
    # Levels are rounded away from the median: down below it, up from it on.
    np.testing.assert_array_equal(
        conformal_ranks(400, [0.05, 0.25, 0.5, 0.95]), [20, 100, 201, 381]
    )

    with pytest.raises(ValueError, match="at least 19"):
        conformal_ranks(18, levels)
    with pytest.raises(ValueError, match="at least 19"):
        conformal_ranks(18, [0.05])
    with pytest.raises(ValueError, match="at least 19"):
        conformal_ranks(18, [0.95])
    with pytest.raises(ValueError, match="strictly between"):
        conformal_ranks(19, [0.0, 0.5])
    with pytest.raises(ValueError, match="positive integer"):
        conformal_ranks(0, [0.5])


def test_randomized_pit_is_uniform_on_exchangeable_scores() -> None:
    rng = np.random.default_rng(7)
    scores = rng.standard_t(df=3, size=(4000, 9))
    pit = np.array(
        [
            conformal_pit(row[:-1], row[-1:], random_state=i)[0]
            for i, row in enumerate(scores)
        ]
    )
    assert stats.kstest(pit, "uniform").pvalue > 0.01
    # With eight calibration scores, the rank of the new score is uniform.
    counts = np.bincount(np.floor(pit * 9).astype(int), minlength=9)
    assert counts.min() > 380 and counts.max() < 520


def test_pit_breaks_ties_with_uniform_draws() -> None:
    ties = conformal_pit(np.zeros(4), np.zeros(5000), random_state=0)
    assert stats.kstest(ties, "uniform").pvalue > 0.01

    pit = conformal_pit([1.0, 2.0, 3.0], [0.0, 2.5, 9.0], random_state=1)
    assert 0.0 < pit[0] < 0.25
    assert 0.5 < pit[1] < 0.75
    assert 0.75 < pit[2] < 1.0

    with pytest.raises(ValueError, match="non-empty"):
        conformal_pit([], [0.0])
    with pytest.raises(ValueError, match="finite"):
        conformal_pit([0.0, 1.0], [np.nan])


def test_quantiles_are_shifted_order_statistics_of_the_scores() -> None:
    X, z = make_frame(n=3000, seed=1)
    model = ConformalDistributionRegressor(OnX(), calibration_years=2).fit(X, z)
    _, cal_idx = calibration_split(X, 2)
    residuals = np.sort(z[cal_idx] - model.estimator_.predict(X.iloc[cal_idx]))
    np.testing.assert_allclose(model.scores_, residuals)
    assert model.n_calibration_ == cal_idx.size

    levels, quantiles = model.predict_quantile_grid(X.iloc[:50])
    np.testing.assert_allclose(levels, quantile_grid(19))
    n = residuals.size
    scaled = (n + 1) * levels
    ranks = np.where(levels < 0.5, np.floor(scaled), np.ceil(scaled)).astype(int)
    np.testing.assert_array_equal(model.ranks_, ranks)
    expected = model.estimator_.predict(X.iloc[:50])[:, None] + residuals[ranks - 1]
    np.testing.assert_allclose(quantiles, expected)
    assert np.all(np.diff(quantiles, axis=1) >= 0)

    lower, upper = model.predict_interval(X.iloc[:50])
    np.testing.assert_allclose(lower, quantiles[:, 0])
    np.testing.assert_allclose(upper, quantiles[:, -1])
    np.testing.assert_allclose(model.predict(X.iloc[:50]), quantiles[:, 9])


def test_point_model_never_sees_the_calibration_years() -> None:
    X, z = make_frame(n=2000, seed=2)
    model = ConformalDistributionRegressor(OnX(), calibration_years=3).fit(X, z)
    assert model.estimator_.years_ == (2000, 2006)


def test_quantiles_are_calibrated_on_skewed_exchangeable_data() -> None:
    X, z = make_frame(n=8000, seed=3, skewed=True)
    X_new, z_new = make_frame(n=20000, seed=4, skewed=True)
    model = ConformalDistributionRegressor(OnX(), random_state=0).fit(X, z)

    levels, quantiles = model.predict_quantile_grid(X_new)
    below = (z_new[:, None] <= quantiles).mean(axis=0)
    np.testing.assert_allclose(below, levels, atol=0.02)
    lower, upper = model.predict_interval(X_new)
    assert abs(np.mean((z_new >= lower) & (z_new <= upper)) - 0.9) < 0.02

    pit = model.predict_pit(X_new, z_new)
    assert stats.kstest(pit, "uniform").statistic < 0.02
    np.testing.assert_array_equal(pit, model.predict_pit(X_new, z_new))
    # The median moves below the least-squares fit for right-skewed noise.
    diagnostics = model.interval_diagnostics(X_new)
    assert diagnostics["median_offset"] < -0.1
    assert diagnostics["quartile_skewness"] > 0.1


def test_scale_model_standardizes_the_scores() -> None:
    X, z = make_frame(n=8000, seed=5, heteroscedastic=True)
    model = ConformalDistributionRegressor(
        OnX(), OnAbsX(), scale_folds=None, random_state=0
    ).fit(X, z)
    _, cal_idx = calibration_split(X, 2)
    calibration = X.iloc[cal_idx]
    scale = model.predict_scale(calibration)
    expected = (z[cal_idx] - model.estimator_.predict(calibration)) / scale
    np.testing.assert_allclose(model.scores_, np.sort(expected))

    X_new, z_new = make_frame(n=20000, seed=6, heteroscedastic=True)
    lower, upper = model.predict_interval(X_new)
    covered = (z_new >= lower) & (z_new <= upper)
    large = np.abs(X_new["x"].to_numpy()) > 1.5
    assert abs(covered[large].mean() - 0.9) < 0.04
    assert abs(covered[~large].mean() - 0.9) < 0.04

    plain = ConformalDistributionRegressor(OnX()).fit(X, z)
    lower, upper = plain.predict_interval(X_new)
    assert np.mean((z_new >= lower)[large] & (z_new <= upper)[large]) < 0.8
    np.testing.assert_allclose(plain.predict_scale(X_new), 1.0)

    diagnostics = model.interval_diagnostics(X_new)
    assert set(CONFORMAL_DISTRIBUTION_DIAGNOSTICS) <= set(diagnostics)
    assert {"scale_spread", "floored_share"} <= set(diagnostics)
    assert set(plain.interval_diagnostics(X_new)) == set(
        CONFORMAL_DISTRIBUTION_DIAGNOSTICS
    )


def test_invalid_settings_are_rejected() -> None:
    X, z = make_frame(n=400, seed=8)
    with pytest.raises(ValueError, match="does not"):
        ConformalDistributionRegressor(OnX(), n_levels=18).fit(X, z)
    with pytest.raises(ValueError, match="release_year"):
        ConformalDistributionRegressor(OnX()).fit(X.drop(columns="release_year"), z)
    small = X[X["release_year"] < 2002].iloc[:30]
    small = pd.concat([small, X[X["release_year"] == 2009].iloc[:10]])
    with pytest.raises(ValueError, match="unbounded"):
        ConformalDistributionRegressor(OnX(), calibration_years=1).fit(
            small, z[small.index]
        )
    model = ConformalDistributionRegressor(OnX()).fit(X, z)
    with pytest.raises(ValueError, match="values"):
        model.predict_pit(X.iloc[:5], z[:4])


def test_both_tails_of_the_central_interval_are_valid() -> None:
    # 400 calibration rows: (n + 1) alpha / 2 is not an integer, so rounding
    # the lower rank up would put more than alpha / 2 below the interval.
    rng = np.random.default_rng(9)
    n, alpha = 400, 0.1
    low, high = conformal_ranks(n, [alpha / 2, 1 - alpha / 2])
    assert low / (n + 1) <= alpha / 2
    assert 1 - high / (n + 1) <= alpha / 2
    scores = np.sort(rng.normal(size=(20000, n)), axis=1)
    new = rng.normal(size=20000)
    below = np.mean(new < scores[:, low - 1])
    above = np.mean(new > scores[:, high - 1])
    assert below == pytest.approx(low / (n + 1), abs=0.005)
    assert above == pytest.approx(1 - high / (n + 1), abs=0.005)


def test_tail_model_completes_the_distribution_beyond_the_largest_score() -> None:
    X, y = make_frame(skewed=True)
    rows = X.head(4)
    models = {
        tail: ConformalDistributionRegressor(OnX(), tail=tail).fit(X, y)
        for tail in (None, "pareto", "exponential")
    }
    plain = models[None]
    n, largest = plain.n_calibration_, plain.scores_[-1]
    center = plain.conformal_.predict(rows)
    steps = np.array([-0.5, -1e-9, 1e-9, 0.5, 2.0, 20.0])
    points = center[:, None] + largest + steps[None, :]
    constant = 1.0 - plain.predict_cdf(rows, points)
    np.testing.assert_allclose(constant[:, 2:], 0.5 / (n + 1))
    for tail in ("pareto", "exponential"):
        model = models[tail]
        exceedance = 1.0 - model.predict_cdf(rows, points)
        np.testing.assert_allclose(exceedance[:, :2], constant[:, :2])
        # Continuous at the largest score and inside the conformal range.
        np.testing.assert_allclose(exceedance[:, 2], 1.0 / (n + 1), rtol=1e-6)
        assert (np.diff(exceedance, axis=1) <= 1e-12).all()
        assert (exceedance[:, 2:] <= 1.0 / (n + 1) + 1e-12).all()
        assert (exceedance[:, 5] < 0.2 / (n + 1)).all()
        np.testing.assert_allclose(
            model.predict_quantile_grid(rows)[1], plain.predict_quantile_grid(rows)[1]
        )
    # The noise is exponential with mean 0.5 and has no memory.
    beyond = 1.0 - models["exponential"].predict_cdf(rows, points[:, 4])
    np.testing.assert_allclose(beyond, np.exp(-2.0 / 0.5) / (n + 1), rtol=0.5)
    assert models["exponential"].served_tail.shape == 0.0
    assert models["pareto"].served_tail is models["pareto"].tail_
    assert plain.served_tail is None
    assert np.isnan(models["pareto"].tail_floored_share_)


def test_tail_reports_the_scores_at_the_scale_floor() -> None:
    X, y = make_frame(heteroscedastic=True)

    class Zero(OnAbsX):
        """Scale model that falls to the floor on half of the rows."""

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.where(X["x"] > 0, super().predict(X), -1.0)

    regular = ConformalDistributionRegressor(OnX(), OnAbsX(), tail="pareto").fit(X, y)
    floored = ConformalDistributionRegressor(OnX(), Zero(), tail="pareto").fit(X, y)
    assert regular.tail_floored_share_ == 0.0
    assert floored.tail_floored_share_ == 1.0
    logged = ConformalDistributionRegressor(OnX(), OnAbsX(), scale_link="log")
    logged.fit(X, y)
    normalized = NormalizedConformalRegressor(OnX(), OnAbsX(), scale_link="log")
    expected = normalized.fit(X, y).predict_scale(X)
    np.testing.assert_allclose(logged.predict_scale(X), expected)


def test_tail_settings_are_checked() -> None:
    X, y = make_frame(n=300)
    with pytest.raises(ValueError, match="tail must be None or one of"):
        ConformalDistributionRegressor(OnX(), tail="gamma").fit(X, y)
    with pytest.raises(ValueError, match="share must lie"):
        ConformalDistributionRegressor(OnX(), tail="pareto", tail_share=0.9).fit(X, y)
    model = ConformalDistributionRegressor(OnX()).fit(X, y)
    with pytest.raises(ValueError, match="one row per row"):
        model.standardize(X, y[:-1])
