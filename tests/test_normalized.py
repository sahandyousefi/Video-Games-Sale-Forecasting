import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.conformal import SplitConformalRegressor, conformal_quantile
from vgsales.models.normalized import (
    DIAGNOSTICS,
    NormalizedConformalRegressor,
    cross_fitted_residuals,
)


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


class Constant(RegressorMixin, BaseEstimator):
    def __init__(self, value: float = -1.0) -> None:
        self.value = value

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Constant":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.value)


class OnXNearest(RegressorMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnXNearest":
        self.model_ = KNeighborsRegressor(n_neighbors=1).fit(X[["x"]], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[["x"]])


NOISE = {"Action": 0.2, "Sports": 1.0}


def make_frame(
    n: int = 4000, seed: int = 0, years: tuple[int, int] = (2000, 2010)
) -> tuple[pd.DataFrame, np.ndarray]:
    """Two genres of equal size whose noise differs fivefold."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x": x,
            "genre": rng.choice(list(NOISE), size=n),
            "release_year": rng.integers(*years, size=n),
            GROUP_COLUMN: [f"title {seed} {i}" for i in range(n)],
        }
    )
    scale = frame["genre"].map(NOISE).to_numpy()
    return frame, 1.0 + 0.5 * x + rng.normal(size=n) * scale


def _covered(model, X: pd.DataFrame, z: np.ndarray) -> np.ndarray:
    lower, upper = model.predict_interval(X)
    return (z >= lower) & (z <= upper)


def test_scores_and_quantile_follow_the_definition() -> None:
    X, z = make_frame()
    model = NormalizedConformalRegressor(OnX(), GenreMean(), alpha=0.1).fit(X, z)
    latest = (X["release_year"] >= 2008).to_numpy()
    residuals = np.abs(z - model.predict(X))[latest]
    expected = residuals / model.predict_scale(X[latest])
    np.testing.assert_allclose(np.sort(model.scores_), np.sort(expected))
    assert model.quantile_ == pytest.approx(conformal_quantile(expected, 0.1))
    lower, upper = model.predict_interval(X)
    np.testing.assert_allclose(
        upper - lower, 2 * model.quantile_ * model.predict_scale(X)
    )


def test_width_follows_the_noise_and_coverage_holds_within_groups() -> None:
    X, z = make_frame(seed=0)
    X_new, z_new = make_frame(n=6000, seed=1)
    normalized = NormalizedConformalRegressor(OnX(), GenreMean(), alpha=0.1).fit(X, z)
    pooled = SplitConformalRegressor(OnX(), alpha=0.1).fit(X, z)
    scale = normalized.predict_scale(X_new)
    action = (X_new["genre"] == "Action").to_numpy()
    assert scale[~action].mean() / scale[action].mean() == pytest.approx(5.0, rel=0.15)
    covered = _covered(normalized, X_new, z_new)
    baseline = _covered(pooled, X_new, z_new)
    assert covered.mean() == pytest.approx(0.9, abs=0.02)
    for group in (action, ~action):
        assert covered[group].mean() == pytest.approx(0.9, abs=0.03)
    # The constant-width interval over-covers the quiet genre and under-covers
    # the noisy one.
    assert baseline[action].mean() > 0.97
    assert baseline[~action].mean() < 0.85


def test_constant_scale_reproduces_the_split_conformal_interval() -> None:
    X, z = make_frame()
    normalized = NormalizedConformalRegressor(
        OnX(), Constant(-1.0), alpha=0.2, scale_folds=None
    ).fit(X, z)
    pooled = SplitConformalRegressor(OnX(), alpha=0.2).fit(X, z)
    np.testing.assert_allclose(normalized.predict_scale(X), normalized.scale_floor_)
    assert normalized.scale_floor_ == pytest.approx(
        0.05 * normalized.mean_abs_residual_
    )
    for ours, theirs in zip(
        normalized.predict_interval(X), pooled.predict_interval(X), strict=True
    ):
        np.testing.assert_allclose(ours, theirs)
    diagnostics = normalized.interval_diagnostics(X)
    assert tuple(diagnostics) == DIAGNOSTICS
    assert diagnostics == {
        "scale_spread": pytest.approx(1.0),
        "floored_share": 1.0,
        "top_floored_share": 1.0,
    }


def test_log_link_fits_the_log_of_the_floored_residuals() -> None:
    X, z = make_frame()
    model = NormalizedConformalRegressor(
        OnX(), GenreMean(), scale_folds=None, scale_link="log"
    ).fit(X, z)
    earlier = (X["release_year"] < 2008).to_numpy()
    residuals = np.abs(z - model.predict(X))[earlier]
    target = np.log(np.maximum(residuals, model.scale_floor_))
    expected = GenreMean().fit(X[earlier], target).predict(X)
    np.testing.assert_allclose(model.predict_scale(X), np.exp(expected))
    X_new, z_new = make_frame(n=6000, seed=1)
    action = (X_new["genre"] == "Action").to_numpy()
    scale = model.predict_scale(X_new)
    # The floor raises the small log residuals, most often those of the quiet
    # genre, so the fitted ratio stays below the true one.
    assert 4.0 < scale[~action].mean() / scale[action].mean() < 5.0
    covered = _covered(model, X_new, z_new)
    assert covered.mean() == pytest.approx(0.9, abs=0.02)
    for group in (action, ~action):
        assert covered[group].mean() == pytest.approx(0.9, abs=0.05)


def test_log_link_keeps_the_top_scores_away_from_the_floor() -> None:
    rng = np.random.default_rng(12)
    X, _ = make_frame(seed=2)
    # The spread grows with the exponential of x, so the linear scale model
    # predicts negative scales for the releases with small x.
    noise = rng.normal(size=len(X)) * np.exp(1.2 * X["x"].to_numpy())
    z = 1.0 + 0.5 * X["x"].to_numpy() + noise
    fits = {
        link: NormalizedConformalRegressor(OnX(), OnX(), scale_link=link).fit(X, z)
        for link in ("identity", "log")
    }
    shares = {link: fit.interval_diagnostics(X) for link, fit in fits.items()}
    assert shares["identity"]["floored_share"] > 0.1
    assert shares["identity"]["top_floored_share"] > 0.5
    assert shares["log"]["top_floored_share"] < 0.05

    latest = (X["release_year"] >= 2008).to_numpy()
    identity = fits["identity"]
    order = np.argsort(identity.scores_)[-int(np.ceil(0.1 * latest.sum())) :]
    at_floor = identity.predict_scale(X[latest]) <= identity.scale_floor_
    assert identity.top_floored_share_ == pytest.approx(at_floor[order].mean())


def test_estimators_pickled_before_the_link_option_keep_the_identity() -> None:
    X, z = make_frame(n=500)
    model = NormalizedConformalRegressor(OnX(), GenreMean()).fit(X, z)
    expected = model.predict_scale(X)
    del model.__dict__["scale_link"]
    np.testing.assert_allclose(model.predict_scale(X), expected)


def test_cross_fitting_keeps_the_rows_of_a_title_together() -> None:
    X, z = make_frame(n=300)
    twins = pd.concat([X, X], ignore_index=True)
    target = np.concatenate([z, z])
    # A nearest-neighbour model reproduces any row it has seen, so residuals
    # are zero unless both copies of a title are held out together.
    residuals = cross_fitted_residuals(OnXNearest(), twins, target, n_folds=3)
    assert (residuals > 0).mean() > 0.95
    with pytest.raises(ValueError, match="too few"):
        cross_fitted_residuals(OnXNearest(), twins.head(4), target[:4], n_folds=5)


def test_in_sample_residuals_of_an_interpolating_model_are_rejected() -> None:
    X, z = make_frame(n=500)
    model = NormalizedConformalRegressor(OnXNearest(), GenreMean(), scale_folds=None)
    with pytest.raises(ValueError, match="all zero"):
        model.fit(X, z)
    model.set_params(scale_folds=3).fit(X, z)
    assert model.mean_abs_residual_ > 0


def test_empty_batch_diagnostics() -> None:
    X, z = make_frame(n=500)
    model = NormalizedConformalRegressor(OnX(), GenreMean()).fit(X, z)
    diagnostics = model.interval_diagnostics(X.head(0))
    assert all(np.isnan(value) for value in diagnostics.values())


@pytest.mark.parametrize(
    ("params", "error", "match"),
    [
        ({"scale_estimator": None}, ValueError, "scale estimator"),
        ({"scale_folds": 1}, ValueError, "scale_folds"),
        ({"scale_folds": True}, ValueError, "scale_folds"),
        ({"scale_floor": 0.0}, ValueError, "scale_floor"),
        ({"scale_floor": 1.5}, ValueError, "scale_floor"),
        ({"scale_floor": "low"}, TypeError, "scale_floor"),
        ({"scale_link": "sqrt"}, ValueError, "scale_link"),
    ],
)
def test_invalid_parameters(params: dict, error: type, match: str) -> None:
    X, z = make_frame(n=200)
    settings = {"estimator": OnX(), "scale_estimator": GenreMean(), **params}
    with pytest.raises(error, match=match):
        NormalizedConformalRegressor(**settings).fit(X, z)
