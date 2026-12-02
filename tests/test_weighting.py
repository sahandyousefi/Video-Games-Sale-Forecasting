import math

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from vgsales.config import load_config
from vgsales.models.registry import make_model
from vgsales.models.weighting import (
    RecencyWeightedRegressor,
    accepts_sample_weight,
    check_half_life,
    effective_sample_size,
    recency_weights,
    sample_weight_params,
)


class OnX(RegressorMixin, BaseEstimator):
    """Linear regression on ``x`` that keeps the weights it was given."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight=None) -> "OnX":
        self.model_ = LinearRegression().fit(X[["x"]], y, sample_weight=sample_weight)
        self.sample_weight_ = sample_weight
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[["x"]])


def drifting_frame(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Rows whose intercept moves from 0 to 2 in the last three years."""
    rng = np.random.default_rng(seed)
    years = rng.integers(1995, 2015, size=n)
    x = rng.normal(size=n)
    level = np.where(years >= 2012, 2.0, 0.0)
    z = level + 0.5 * x + rng.normal(scale=0.1, size=n)
    return pd.DataFrame({"x": x, "release_year": years}), z


def test_weights_halve_every_half_life_and_have_mean_one() -> None:
    weights = recency_weights([2000, 2004, 2008, 2008], half_life=4)
    assert weights.mean() == pytest.approx(1.0)
    assert weights[1] / weights[0] == pytest.approx(2.0)
    assert weights[2] / weights[1] == pytest.approx(2.0)
    assert weights[2] == weights[3]
    np.testing.assert_array_equal(recency_weights([2000, 2010], None), [1.0, 1.0])
    np.testing.assert_array_equal(recency_weights([2000, 2010], math.inf), [1.0, 1.0])


def test_reference_year_caps_the_weight_of_later_rows() -> None:
    weights = recency_weights([2000, 2004, 2006], half_life=4, reference_year=2004)
    assert weights[1] == weights[2]
    assert weights[1] / weights[0] == pytest.approx(2.0)


def test_weights_stay_finite_over_long_histories() -> None:
    weights = recency_weights(np.arange(1900, 2021), half_life=0.5)
    assert np.isfinite(weights).all()
    assert weights[-1] == pytest.approx(len(weights) * (1 - 2**-2), rel=1e-6)


@pytest.mark.parametrize(
    ("half_life", "error"),
    [(0, ValueError), (-2.0, ValueError), (math.nan, ValueError), (True, TypeError)],
)
def test_invalid_half_lives_are_rejected(half_life: object, error: type) -> None:
    with pytest.raises(error, match="half_life"):
        check_half_life(half_life)  # type: ignore[arg-type]


def test_invalid_years_are_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        recency_weights([], 4)
    with pytest.raises(ValueError, match="finite"):
        recency_weights([2000.0, np.nan], 4)


def test_effective_sample_size() -> None:
    assert effective_sample_size(np.ones(10)) == pytest.approx(10.0)
    assert effective_sample_size([0.0, 0.0, 5.0]) == pytest.approx(1.0)
    weights = recency_weights(np.arange(2000, 2020), half_life=2)
    assert 1.0 < effective_sample_size(weights) < 20.0
    with pytest.raises(ValueError, match="non-negative"):
        effective_sample_size([1.0, -1.0])
    with pytest.raises(ValueError, match="sum to zero"):
        effective_sample_size([0.0, 0.0])


def test_weights_are_routed_to_the_last_pipeline_step() -> None:
    config = load_config()
    ridge = make_model("ridge", config)
    weights = np.ones(3)
    assert accepts_sample_weight(ridge)
    assert list(sample_weight_params(ridge, weights)) == ["ridge__sample_weight"]
    assert accepts_sample_weight(DummyRegressor())
    assert list(sample_weight_params(OnX(), weights)) == ["sample_weight"]
    group_median = make_model("group_median", config)
    assert not accepts_sample_weight(group_median)
    with pytest.raises(TypeError, match="does not accept sample weights"):
        sample_weight_params(group_median, weights)


def test_weighted_fit_equals_an_explicitly_weighted_fit() -> None:
    X, z = drifting_frame()
    model = RecencyWeightedRegressor(OnX(), half_life=3).fit(X, z)
    weights = recency_weights(X["release_year"], 3)
    reference = LinearRegression().fit(X[["x"]], z, sample_weight=weights)
    np.testing.assert_allclose(model.predict(X), reference.predict(X[["x"]]))
    assert model.reference_year_ == 2014
    assert model.effective_size_ == pytest.approx(effective_sample_size(weights))
    assert model.effective_size_ < len(X)


def test_no_half_life_fits_without_weights() -> None:
    X, z = drifting_frame()
    model = RecencyWeightedRegressor(OnX()).fit(X, z)
    assert model.regressor_.sample_weight_ is None
    assert model.effective_size_ == pytest.approx(len(X))
    group_median = make_model("group_median", load_config())
    with pytest.raises(TypeError, match="does not accept sample weights"):
        RecencyWeightedRegressor(group_median, half_life=4).fit(X, z)


def test_short_half_lives_follow_the_recent_level() -> None:
    X, z = drifting_frame()
    query = pd.DataFrame({"x": [0.0], "release_year": [2015]})
    levels = [
        RecencyWeightedRegressor(OnX(), half_life=h).fit(X, z).predict(query)[0]
        for h in (None, 8.0, 2.0, 0.5)
    ]
    assert np.all(np.diff(levels) > 0)
    assert levels[-1] == pytest.approx(2.0, abs=0.2)


def test_estimator_clones_and_checks_its_input() -> None:
    model = RecencyWeightedRegressor(OnX(), half_life=5)
    params = clone(model).get_params(deep=False)
    assert params["half_life"] == 5
    assert isinstance(params["regressor"], OnX)
    X, z = drifting_frame()
    with pytest.raises(ValueError, match="release_year"):
        model.fit(X.drop(columns="release_year"), z)
    with pytest.raises(ValueError, match="regressor must be given"):
        RecencyWeightedRegressor(half_life=5).fit(X, z)
    with pytest.raises(ValueError, match="positive"):
        RecencyWeightedRegressor(OnX(), half_life=0.0).fit(X, z)
