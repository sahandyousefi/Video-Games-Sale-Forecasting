import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from vgsales.evaluation.probabilistic import quantile_grid
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.conformal import SplitConformalRegressor, calibration_split
from vgsales.models.gaussian import GaussianRegressor
from vgsales.models.recalibration import (
    RECALIBRATION_DIAGNOSTICS,
    RecalibratedRegressor,
    recalibrated_levels,
)
from vgsales.models.student_t import StudentTRegressor


class OnX(RegressorMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnX":
        self.model_ = LinearRegression().fit(X[["x"]], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[["x"]])


class Uncalibrated(RegressorMixin, BaseEstimator):
    """A distribution without a calibration_years parameter."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Uncalibrated":
        self.center_ = float(np.mean(y))
        return self

    def predict_distribution(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return np.full(len(X), self.center_), np.ones(len(X))


def make_frame(
    n: int = 12000, seed: int = 0, skewed: bool = False
) -> tuple[pd.DataFrame, np.ndarray]:
    """Linear signal with Gaussian or right-skewed, mean-zero noise."""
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
    return frame, 1.0 + 0.5 * x + 0.5 * noise


def _gaussian(**params: object) -> GaussianRegressor:
    return GaussianRegressor(OnX(), DummyRegressor(), scale_folds=None, **params)


def test_recalibrated_levels_are_the_clipped_empirical_quantiles() -> None:
    rng = np.random.default_rng(3)
    uniform = rng.uniform(size=20000)
    levels = quantile_grid(19)
    np.testing.assert_allclose(recalibrated_levels(uniform, levels), levels, atol=0.01)

    pit = np.array([0.0, 0.2, 0.4, 1.0])
    values = recalibrated_levels(pit, [0.01, 0.5, 0.99])
    np.testing.assert_allclose(values, [0.125, 0.3, 0.875])
    assert np.all(np.diff(recalibrated_levels(rng.beta(2, 5, 300), levels)) >= 0)

    with pytest.raises(ValueError, match="two finite"):
        recalibrated_levels([0.5], levels)
    with pytest.raises(ValueError, match="two finite"):
        recalibrated_levels([0.5, np.nan], levels)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        recalibrated_levels([0.5, 1.2], levels)
    with pytest.raises(ValueError, match="strictly between"):
        recalibrated_levels(pit, [0.0, 0.5])


def test_recalibration_corrects_the_quantiles_of_skewed_residuals() -> None:
    X, z = make_frame(skewed=True)
    X_new, z_new = make_frame(seed=1, skewed=True)
    model = RecalibratedRegressor(_gaussian(), n_levels=19).fit(X, z)
    levels = np.asarray(model.levels_)
    _, quantiles = model.predict_quantile_grid(X_new)
    recalibrated = (z_new[:, None] <= quantiles).mean(axis=0)

    loc, scale = model.estimator_.predict_distribution(X_new)
    gaussian = loc[:, None] + scale[:, None] * stats.norm.ppf(levels)[None, :]
    base = (z_new[:, None] <= gaussian).mean(axis=0)
    # The noise is bounded below, so the lowest Gaussian quantile covers nothing.
    assert base[0] < 0.01
    assert np.abs(recalibrated - levels).max() < 0.035
    assert np.abs(recalibrated - levels).max() < np.abs(base - levels).max() / 3

    lower, upper = model.predict_interval(X_new)
    inside = ((z_new >= lower) & (z_new <= upper)).mean()
    assert inside == pytest.approx(0.9, abs=0.025)
    diagnostics = model.interval_diagnostics(X_new)
    assert diagnostics["lower_level"] > 0.1
    assert diagnostics["pit_ks"] > 0.05


def test_the_map_is_estimated_on_the_calibration_rows_of_the_base() -> None:
    X, z = make_frame(n=4000, seed=2)
    model = RecalibratedRegressor(_gaussian(calibration_years=3)).fit(X, z)
    base = model.estimator_
    _, cal_idx = calibration_split(X, 3)
    assert model.n_calibration_ == base.n_calibration_ == cal_idx.size
    loc, scale = base.predict_distribution(X.iloc[cal_idx])
    expected = np.sort(stats.norm.cdf((z[cal_idx] - loc) / scale))
    np.testing.assert_allclose(model.pit_, expected)
    levels = np.asarray(model.levels_)
    np.testing.assert_allclose(model.recalibrated_levels_, levels, atol=0.04)


def test_predictions_are_read_from_the_grid() -> None:
    X, z = make_frame(n=3000, seed=4, skewed=True)
    base = StudentTRegressor(OnX(), DummyRegressor(), scale_folds=None)
    model = RecalibratedRegressor(base, n_levels=39, alpha=0.1).fit(X, z)
    levels, quantiles = model.predict_quantile_grid(X)
    np.testing.assert_allclose(levels, quantile_grid(39))
    assert quantiles.shape == (len(X), 39)
    assert np.all(np.diff(quantiles, axis=1) >= 0)
    lower, median, upper = model.interval_index_
    np.testing.assert_array_equal(model.predict(X), quantiles[:, median])
    low, high = model.predict_interval(X)
    np.testing.assert_array_equal(low, quantiles[:, lower])
    np.testing.assert_array_equal(high, quantiles[:, upper])
    diagnostics = model.interval_diagnostics(X)
    assert set(RECALIBRATION_DIAGNOSTICS) <= set(diagnostics)
    assert "degrees_of_freedom" in diagnostics
    assert clone(model).get_params()["n_levels"] == 39


def test_invalid_settings_are_rejected() -> None:
    X, z = make_frame(n=600, seed=6)
    with pytest.raises(TypeError, match="no parametric predictive distribution"):
        RecalibratedRegressor(SplitConformalRegressor(OnX())).fit(X, z)
    with pytest.raises(TypeError, match="calibration_years"):
        RecalibratedRegressor(Uncalibrated()).fit(X, z)
    with pytest.raises(ValueError, match="does not contain"):
        RecalibratedRegressor(_gaussian(), n_levels=10).fit(X, z)
    with pytest.raises(ValueError, match="release_year"):
        RecalibratedRegressor(_gaussian()).fit(X.drop(columns="release_year"), z)
    few = X["release_year"].to_numpy() < 2009
    few[np.flatnonzero(~few)[:5]] = True
    with pytest.raises(ValueError, match="too few"):
        RecalibratedRegressor(_gaussian(calibration_years=1)).fit(X.loc[few], z[few])
