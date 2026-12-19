import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression

from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.conformal import conformal_quantile
from vgsales.models.gaussian import GAUSSIAN_DIAGNOSTICS, GaussianRegressor
from vgsales.models.normalized import DIAGNOSTICS, NormalizedConformalRegressor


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


NOISE = {"Action": 0.2, "Sports": 1.0}


def make_frame(
    n: int = 4000, seed: int = 0, tails: float | None = None
) -> tuple[pd.DataFrame, np.ndarray]:
    """Two genres whose noise differs fivefold; Student t noise when tails is set."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x": x,
            "genre": rng.choice(list(NOISE), size=n),
            "release_year": rng.integers(2000, 2010, size=n),
            GROUP_COLUMN: [f"title {seed} {i}" for i in range(n)],
        }
    )
    if tails is None:
        noise = rng.normal(size=n)
    else:
        # Unit variance, so that only the tails differ from the Gaussian case.
        noise = rng.standard_t(tails, size=n) / np.sqrt(tails / (tails - 2.0))
    scale = frame["genre"].map(NOISE).to_numpy()
    return frame, 1.0 + 0.5 * x + noise * scale


def _model(**params: object) -> GaussianRegressor:
    return GaussianRegressor(OnX(), GenreMean(), **params)


def test_scale_factor_gives_unit_mean_square_on_the_calibration_rows() -> None:
    X, z = make_frame()
    model = _model(alpha=0.1).fit(X, z)
    latest = (X["release_year"] >= 2008).to_numpy()
    mean, std = model.predict_distribution(X[latest])
    standardized = (z[latest] - mean) / std
    assert np.mean(standardized**2) == pytest.approx(1.0)
    expected = np.sqrt(np.mean(model.scores_**2))
    assert model.scale_factor_ == pytest.approx(expected)
    assert model.conformal_quantile_ == pytest.approx(
        conformal_quantile(model.scores_, 0.1)
    )


def test_interval_is_the_central_gaussian_interval() -> None:
    X, z = make_frame()
    model = _model(alpha=0.2).fit(X, z)
    mean, std = model.predict_distribution(X)
    np.testing.assert_allclose(mean, model.predict(X))
    lower, upper = model.predict_interval(X)
    np.testing.assert_allclose(lower, stats.norm.ppf(0.1, mean, std))
    np.testing.assert_allclose(upper, stats.norm.ppf(0.9, mean, std))
    np.testing.assert_allclose(std, model.scale_factor_ * model.predict_scale(X))


def test_scale_model_is_fitted_on_log_absolute_residuals() -> None:
    X, z = make_frame()
    gaussian = _model(alpha=0.1, scale_folds=None).fit(X, z)
    normalized = NormalizedConformalRegressor(
        OnX(), GenreMean(), alpha=0.1, scale_folds=None
    ).fit(X, z)
    assert (gaussian.scale_link, normalized.scale_link) == ("log", "identity")
    logged = clone(normalized).set_params(scale_link="log").fit(X, z)
    np.testing.assert_allclose(gaussian.predict_scale(X), logged.predict_scale(X))
    np.testing.assert_allclose(gaussian.predict(X), normalized.predict(X))
    proper = (X["release_year"] < 2008).to_numpy()
    residuals = np.abs(z - gaussian.predict(X))[proper]
    floor = gaussian.scale_floor_
    assert floor == pytest.approx(gaussian.scale_floor * residuals.mean())
    log_residuals = np.log(np.maximum(residuals, floor))
    by_genre = pd.Series(log_residuals).groupby(X.loc[proper, "genre"].to_numpy())
    rows = X.drop_duplicates("genre")
    expected = np.exp(rows["genre"].map(by_genre.mean()).to_numpy())
    np.testing.assert_allclose(gaussian.predict_scale(rows), expected)
    # The normalized method keeps the absolute residuals as its scale target.
    absolute = pd.Series(residuals).groupby(X.loc[proper, "genre"].to_numpy())
    expected = rows["genre"].map(absolute.mean()).to_numpy()
    np.testing.assert_allclose(normalized.predict_scale(rows), expected)


def test_gaussian_noise_is_calibrated_within_groups() -> None:
    X, z = make_frame(seed=0)
    X_new, z_new = make_frame(n=8000, seed=1)
    model = _model(alpha=0.1).fit(X, z)
    # exp(E log |Z|) of a standard normal Z is exp(-(gamma + log 2) / 2).
    expected = np.exp((np.euler_gamma + np.log(2.0)) / 2.0)
    assert model.scale_factor_ == pytest.approx(expected, rel=0.1)
    mean, std = model.predict_distribution(X_new)
    pit = stats.norm.cdf(z_new, mean, std)
    for genre in NOISE:
        rows = (X_new["genre"] == genre).to_numpy()
        lower, upper = np.quantile(pit[rows], [0.05, 0.95])
        assert lower == pytest.approx(0.05, abs=0.02)
        assert upper == pytest.approx(0.95, abs=0.02)
    diagnostics = model.interval_diagnostics(X_new)
    assert tuple(diagnostics) == (*DIAGNOSTICS, *GAUSSIAN_DIAGNOSTICS)
    assert diagnostics["tail_ratio"] == pytest.approx(1.0, abs=0.1)


def test_heavy_tails_raise_the_tail_ratio() -> None:
    X, z = make_frame(seed=2, tails=3.0)
    model = _model(alpha=0.02).fit(X, z)
    assert model.interval_diagnostics(X)["tail_ratio"] > 1.1
    X_new, z_new = make_frame(n=8000, seed=3, tails=3.0)
    lower, upper = model.predict_interval(X_new)
    coverage = np.mean((z_new >= lower) & (z_new <= upper))
    assert coverage < 0.98


def test_clone_and_validation_follow_the_normalized_method() -> None:
    model = _model(alpha=0.1, scale_folds=None)
    copy = clone(model)
    assert copy.get_params()["scale_folds"] is None
    assert not hasattr(copy, "scale_factor_")
    X, z = make_frame(n=500)
    with pytest.raises(ValueError, match="scale_floor"):
        _model(scale_floor=0.0).fit(X, z)
    with pytest.raises(ValueError, match="scale estimator"):
        GaussianRegressor(OnX()).fit(X, z)
    with pytest.raises(ValueError, match="zero"):
        GaussianRegressor(OnX(), GenreMean()).fit(X, np.ones(len(X)))
