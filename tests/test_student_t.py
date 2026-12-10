import math

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from vgsales.evaluation.probabilistic import (
    gaussian_crps,
    gaussian_pit,
    standard_quantiles,
    student_t_crps,
    student_t_pit,
)
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.conformal import conformal_quantile
from vgsales.models.gaussian import GaussianRegressor
from vgsales.models.student_t import DF_BOUNDS, StudentTRegressor, fit_student_t


class OnX(RegressorMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnX":
        self.model_ = LinearRegression().fit(X[["x"]], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[["x"]])


class GenreMean(RegressorMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "GenreMean":
        self.means_ = pd.Series(y, index=X["genre"].to_numpy()).groupby(level=0).mean()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["genre"].map(self.means_).to_numpy(dtype=np.float64)


def make_frame(
    n: int = 4000, seed: int = 0, tails: float | None = None
) -> tuple[pd.DataFrame, np.ndarray]:
    """Two genres with different noise; unit-variance Student t noise with tails."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x": x,
            "genre": rng.choice(["Action", "Sports"], size=n),
            "release_year": rng.integers(2000, 2010, size=n),
            GROUP_COLUMN: [f"title {seed} {i}" for i in range(n)],
        }
    )
    if tails is None:
        noise = rng.normal(size=n)
    else:
        noise = rng.standard_t(tails, size=n) / np.sqrt(tails / (tails - 2.0))
    scale = np.where(frame["genre"] == "Action", 0.2, 1.0)
    return frame, 1.0 + 0.5 * x + noise * scale


def integrated_crps(z: float, loc: float, scale: float, df: float) -> float:
    def below(x: float) -> float:
        return stats.t.cdf(x, df, loc, scale) ** 2

    def above(x: float) -> float:
        return stats.t.sf(x, df, loc, scale) ** 2

    lower = integrate.quad(below, -np.inf, z, limit=200)[0]
    upper = integrate.quad(above, z, np.inf, limit=200)[0]
    return lower + upper


@pytest.mark.parametrize("df", [1.5, 3.0, 12.0])
def test_student_t_crps_matches_the_integral(df: float) -> None:
    for z, loc, scale in ((-2.0, 0.3, 0.8), (0.4, 0.3, 0.8), (5.0, 1.0, 2.0)):
        expected = integrated_crps(z, loc, scale, df)
        assert student_t_crps([z], loc, scale, df) == pytest.approx(expected, rel=1e-6)


def test_student_t_crps_tends_to_the_gaussian_score() -> None:
    z = np.array([-1.2, 0.1, 2.5])
    gaussian = gaussian_crps(z, 0.2, 0.9)
    assert student_t_crps(z, 0.2, 0.9, 1e7) == pytest.approx(gaussian, rel=1e-6)
    assert student_t_crps(z, 0.2, 0.9, math.inf) == gaussian
    np.testing.assert_allclose(
        student_t_pit(z, 0.2, 0.9, 4.0), stats.t.cdf(z, 4.0, 0.2, 0.9)
    )
    np.testing.assert_array_equal(
        student_t_pit(z, 0.2, 0.9, math.inf), gaussian_pit(z, 0.2, 0.9)
    )
    for df in (1.0, 0.5, [3.0, np.nan, 3.0]):
        with pytest.raises(ValueError, match="df must exceed 1"):
            student_t_crps(z, 0.0, 1.0, df)
    with pytest.raises(ValueError, match="boolean"):
        student_t_pit(z, 0.0, 1.0, True)
    with pytest.raises(ValueError, match="positive"):
        student_t_crps(z, 0.0, 0.0, 3.0)


def test_student_t_scores_take_one_df_per_row() -> None:
    z = np.array([-1.2, 0.1, 2.5])
    df = np.array([3.0, math.inf, 8.0])
    rows = [student_t_crps(z[i : i + 1], 0.2, 0.9, df[i]) for i in range(3)]
    assert student_t_crps(z, 0.2, 0.9, df) == pytest.approx(np.mean(rows))
    expected = [student_t_pit(z[i : i + 1], 0.2, 0.9, df[i])[0] for i in range(3)]
    np.testing.assert_allclose(student_t_pit(z, 0.2, 0.9, df), expected)
    np.testing.assert_allclose(
        standard_quantiles([0.05, 0.5], 4.0), stats.t.ppf([0.05, 0.5], 4.0)
    )
    np.testing.assert_allclose(
        standard_quantiles([0.05, 0.5], math.inf), stats.norm.ppf([0.05, 0.5])
    )


def test_fit_student_t_recovers_scale_and_tails() -> None:
    rng = np.random.default_rng(1)
    residuals = 0.7 * rng.standard_t(3.0, size=8000)
    scale, df = fit_student_t(residuals)
    assert scale == pytest.approx(0.7, rel=0.05)
    assert df == pytest.approx(3.0, abs=0.4)
    assert fit_student_t(np.abs(residuals)) == pytest.approx((scale, df))

    gaussian = rng.normal(scale=0.5, size=8000)
    scale, df = fit_student_t(gaussian)
    # The likelihood is nearly flat in df once the tails are close to the
    # Gaussian, so the optimizer stops at different large values across SciPy
    # releases; only the separation from heavy tails is stable.
    assert df > 20
    assert scale == pytest.approx(0.5 * np.sqrt((df - 2.0) / df), rel=0.03)

    with pytest.raises(ValueError, match="three finite"):
        fit_student_t([0.1, np.nan, 0.2])
    with pytest.raises(ValueError, match="all zero"):
        fit_student_t(np.zeros(5))
    with pytest.raises(ValueError, match="df_bounds"):
        fit_student_t(residuals, df_bounds=(1.0, 10.0))


def _model(**params: object) -> StudentTRegressor:
    return StudentTRegressor(OnX(), GenreMean(), **params)


def test_student_t_interval_and_distribution() -> None:
    X, z = make_frame(tails=3.0)
    model = _model(alpha=0.1).fit(X, z)
    low, high = DF_BOUNDS
    assert low <= model.df_ <= high
    scale, df = fit_student_t(model.scores_)
    assert (model.scale_factor_, model.df_) == pytest.approx((scale, df))
    assert model.quantile_ == pytest.approx(stats.t.ppf(0.95, df) * scale)
    assert model.conformal_quantile_ == pytest.approx(
        conformal_quantile(model.scores_, 0.1)
    )
    loc, spread = model.predict_distribution(X)
    np.testing.assert_allclose(loc, model.predict(X))
    lower, upper = model.predict_interval(X)
    half = stats.t.ppf(0.95, model.df_) * spread
    np.testing.assert_allclose(lower, loc - half)
    np.testing.assert_allclose(upper, loc + half)
    diagnostics = model.interval_diagnostics(X)
    assert diagnostics["degrees_of_freedom"] == model.df_
    assert diagnostics["scale_factor"] == model.scale_factor_


def test_heavy_tails_lower_the_degrees_of_freedom() -> None:
    heavy = _model(alpha=0.1).fit(*make_frame(tails=3.0, seed=2))
    light = _model(alpha=0.1).fit(*make_frame(seed=2))
    assert heavy.df_ < 10 < light.df_
    gaussian = GaussianRegressor(OnX(), GenreMean(), alpha=0.1)
    gaussian.fit(*make_frame(tails=3.0, seed=2))
    # The Gaussian matches the variance, so its 90% interval is wider than
    # the t interval of heavy-tailed residuals with the same calibration rows.
    assert heavy.quantile_ < gaussian.quantile_
    assert heavy.interval_diagnostics(make_frame()[0])["tail_ratio"] == pytest.approx(
        heavy.conformal_quantile_ / heavy.quantile_
    )
