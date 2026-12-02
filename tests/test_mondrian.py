import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression

from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.conformal import SplitConformalRegressor, conformal_quantile
from vgsales.models.mondrian import (
    MISSING,
    MondrianConformalRegressor,
    category_keys,
)


class OnX(RegressorMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnX":
        self.model_ = LinearRegression().fit(X[["x"]], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[["x"]])


NOISE = {"Action": 0.2, "Sports": 1.0, "Puzzle": 0.5}


def make_frame(n: int = 4000, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Two large genres with different noise and one rare genre."""
    rng = np.random.default_rng(seed)
    genre = rng.choice(["Action", "Sports", "Puzzle"], size=n, p=[0.5, 0.48, 0.02])
    x = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x": x,
            "genre": genre,
            "console": rng.choice(["PS4", "X360"], size=n),
            "release_year": rng.integers(2000, 2010, size=n),
            GROUP_COLUMN: [f"title {i}" for i in range(n)],
        }
    )
    scale = frame["genre"].map(NOISE).to_numpy()
    return frame, 1.0 + 0.5 * x + rng.normal(size=n) * scale


def test_category_keys_join_columns_and_derive_platforms() -> None:
    X = pd.DataFrame({"genre": ["Action", None], "console": ["PS4", "Wii"]})
    keys = category_keys(X, ["genre", "platform_generation"])
    assert keys.tolist() == ["Action / gen8", f"{MISSING} / gen7"]
    with pytest.raises(ValueError, match="grouping columns"):
        category_keys(X, ["publisher"])
    with pytest.raises(ValueError, match="at least one"):
        category_keys(X, [])


def test_group_quantiles_are_conformal_quantiles_within_groups() -> None:
    X, z = make_frame()
    model = MondrianConformalRegressor(OnX(), alpha=0.1, min_group_size=30).fit(X, z)
    pooled = SplitConformalRegressor(OnX(), alpha=0.1).fit(X, z)
    assert model.quantile_ == pytest.approx(pooled.quantile_)
    keys = model.categories(X)
    latest = (X["release_year"] >= 2008).to_numpy()
    residuals = np.abs(z - model.predict(X))
    for genre in ("Action", "Sports"):
        expected = conformal_quantile(residuals[latest & (keys == genre)], 0.1)
        assert model.group_quantiles_[genre] == pytest.approx(expected)
    assert model.group_quantiles_["Action"] < model.quantile_
    assert model.group_quantiles_["Sports"] > model.quantile_
    assert model.group_sizes_.sum() == model.n_calibration_


def test_small_and_unseen_groups_use_the_pooled_quantile() -> None:
    X, z = make_frame()
    model = MondrianConformalRegressor(OnX(), min_group_size=30).fit(X, z)
    assert "Puzzle" in model.group_sizes_.index
    assert "Puzzle" not in model.group_quantiles_.index
    query = pd.DataFrame(
        {"x": [0.0, 0.0, 0.0], "genre": ["Action", "Puzzle", "Racing"]}
    )
    half_width = model.interval_quantiles(query)
    assert half_width[0] == pytest.approx(model.group_quantiles_["Action"])
    assert half_width[1:] == pytest.approx([model.quantile_] * 2)
    assert model.calibrated(query).tolist() == [True, False, False]
    lower, upper = model.predict_interval(query)
    np.testing.assert_allclose(upper - lower, 2 * half_width)
    table = model.calibration_table()
    assert table.index.name == "category"
    assert bool(table.loc["Puzzle", "pooled"])
    assert table.loc["Puzzle", "quantile"] == pytest.approx(model.quantile_)
    assert not table.loc["Sports", "pooled"]


def test_mondrian_intervals_cover_each_group() -> None:
    X, z = make_frame(n=8000)
    train = (X["release_year"] < 2009).to_numpy()
    model = MondrianConformalRegressor(OnX(), min_group_size=30).fit(X[train], z[train])
    pooled = SplitConformalRegressor(OnX()).fit(X[train], z[train])
    test = ~train
    for name, fitted in (("mondrian", model), ("pooled", pooled)):
        lower, upper = fitted.predict_interval(X[test])
        inside = (z[test] >= lower) & (z[test] <= upper)
        by_genre = pd.Series(inside).groupby(X.loc[test, "genre"].to_numpy()).mean()
        if name == "mondrian":
            assert by_genre["Action"] == pytest.approx(0.9, abs=0.05)
            assert by_genre["Sports"] == pytest.approx(0.9, abs=0.05)
        else:
            assert by_genre["Action"] > 0.97
            assert by_genre["Sports"] < 0.85


def test_minimum_size_never_drops_below_the_rank_requirement() -> None:
    X, z = make_frame()
    model = MondrianConformalRegressor(OnX(), alpha=0.05, min_group_size=1).fit(X, z)
    assert (model.group_sizes_[model.group_quantiles_.index] >= 19).all()


def test_one_category_reproduces_the_pooled_interval() -> None:
    X, z = make_frame()
    X = X.assign(segment="all")
    model = MondrianConformalRegressor(OnX(), by=["segment"], min_group_size=5)
    model.fit(X, z)
    pooled = SplitConformalRegressor(OnX()).fit(X, z)
    for a, b in zip(model.predict_interval(X), pooled.predict_interval(X), strict=True):
        np.testing.assert_allclose(a, b)


def test_invalid_parameters_and_cloning() -> None:
    X, z = make_frame(n=600)
    with pytest.raises(ValueError, match="non-empty sequence"):
        MondrianConformalRegressor(OnX(), by="genre").fit(X, z)
    with pytest.raises(ValueError, match="min_group_size"):
        MondrianConformalRegressor(OnX(), min_group_size=0).fit(X, z)
    with pytest.raises(ValueError, match="grouping columns"):
        MondrianConformalRegressor(OnX(), by=["publisher"]).fit(X, z)
    model = MondrianConformalRegressor(OnX(), by=["genre", "console"], min_group_size=7)
    params = clone(model).get_params(deep=False)
    assert params["by"] == ["genre", "console"]
    assert params["min_group_size"] == 7
