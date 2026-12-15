import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin, clone

from vgsales.config import AVERAGE_WEIGHTINGS, config_from_dict
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.evaluation.decisions import evaluate_decisions
from vgsales.evaluation.interval_cv import GRID_METRICS, cross_validate_intervals
from vgsales.evaluation.probabilistic import quantile_crps, quantile_grid
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.combination import COMBINED, METHODS
from vgsales.models.conformal_distribution import ConformalDistributionRegressor
from vgsales.models.gaussian import GaussianRegressor
from vgsales.models.intervals import interval_dependency, make_interval_model
from vgsales.models.quantile_average import (
    QuantileAverageRegressor,
    crps_simplex_weights,
)

LEVELS = quantile_grid(19)


class Normal(RegressorMixin, BaseEstimator):
    """Gaussian forecast around ``x`` with a fixed shift and spread."""

    def __init__(self, shift: float = 0.0, spread: float = 0.5) -> None:
        self.shift = shift
        self.spread = spread

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Normal":
        self.last_year_ = int(X["release_year"].max())
        self.n_rows_ = len(X)
        return self

    def predict_distribution(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        loc = X["x"].to_numpy(dtype=float) + self.shift
        return loc, np.full(len(X), self.spread)


class Center(RegressorMixin, BaseEstimator):
    """Point forecast equal to ``x``."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Center":
        self.fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["x"].to_numpy(dtype=float)


class NormalGrid(Normal):
    """The same forecast given by its quantiles on a grid."""

    def predict_quantile_grid(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        loc, scale = self.predict_distribution(X)
        return LEVELS, loc[:, None] + scale[:, None] * stats.norm.ppf(LEVELS)


def make_frame(n: int = 1500, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Gaussian outcomes with standard deviation 0.5 around ``x``, far from zero."""
    rng = np.random.default_rng(seed)
    x = 6.0 + rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x": x,
            "release_year": rng.integers(2000, 2012, size=n),
            GROUP_COLUMN: [f"title {i}" for i in range(n)],
        }
    )
    return frame, x + 0.5 * rng.normal(size=n)


def gaussian_quantiles(loc: np.ndarray, scale: float) -> np.ndarray:
    return loc[:, None] + scale * stats.norm.ppf(LEVELS)


def test_crps_weights_minimize_the_grid_score() -> None:
    rng = np.random.default_rng(3)
    z = rng.standard_t(4, size=250)
    models = [
        gaussian_quantiles(0.4 * z + 0.3, 0.8),
        gaussian_quantiles(0.2 * z - 0.5, 1.2),
        gaussian_quantiles(np.zeros_like(z), 1.5),
    ]
    Q = np.stack(models, axis=2)
    weights = crps_simplex_weights(Q, z, LEVELS)
    assert (weights >= 0).all() and weights.sum() == pytest.approx(1.0)
    best = quantile_crps(z, Q @ weights, LEVELS)
    for candidate in rng.dirichlet(np.ones(3), size=300):
        assert best <= quantile_crps(z, Q @ candidate, LEVELS) + 1e-10
    # Small moves along the simplex do not improve the score either.
    for a, b in [(0, 1), (1, 2), (2, 0)]:
        moved = weights.copy()
        step = min(1e-3, moved[a])
        moved[a] -= step
        moved[b] += step
        assert best <= quantile_crps(z, Q @ moved, LEVELS) + 1e-10


def test_crps_weights_select_the_calibrated_model() -> None:
    rng = np.random.default_rng(1)
    loc = rng.normal(size=2000)
    z = loc + 0.5 * rng.normal(size=2000)
    Q = np.stack(
        [gaussian_quantiles(loc, 0.5), gaussian_quantiles(loc + 2.0, 0.5)], axis=2
    )
    np.testing.assert_allclose(crps_simplex_weights(Q, z, LEVELS), [1, 0], atol=0.03)
    assert crps_simplex_weights(Q[:, :, :1], z, LEVELS).tolist() == [1.0]


@pytest.mark.parametrize(
    ("quantiles", "target", "levels"),
    [
        (np.zeros((3, 2)), np.zeros(3), [0.25, 0.75]),
        (np.zeros((3, 2, 2)), np.zeros(4), [0.25, 0.75]),
        (np.zeros((3, 2, 2)), np.zeros(3), [0.5]),
        (np.full((3, 2, 2), np.nan), np.zeros(3), [0.25, 0.75]),
        (np.zeros((3, 2, 2)), np.zeros(3), [0.0, 0.75]),
    ],
)
def test_crps_weights_validate_input(
    quantiles: np.ndarray, target: np.ndarray, levels: list[float]
) -> None:
    with pytest.raises(ValueError):
        crps_simplex_weights(quantiles, target, levels)


def test_average_of_gaussians_is_gaussian() -> None:
    X, z = make_frame()
    model = QuantileAverageRegressor(
        [("narrow", Normal(-0.4, 0.3)), ("wide", NormalGrid(0.2, 0.9))]
    ).fit(X, z)
    levels, quantiles = model.predict_quantile_grid(X)
    np.testing.assert_allclose(levels, LEVELS)
    expected = gaussian_quantiles(X["x"].to_numpy() - 0.1, 0.6)
    np.testing.assert_allclose(quantiles, expected)
    np.testing.assert_allclose(model.predict(X), expected[:, 9])
    lower, upper = model.predict_interval(X)
    np.testing.assert_allclose(lower, expected[:, 0])
    np.testing.assert_allclose(upper, expected[:, 18])
    assert model.interval_diagnostics(X) == {"weight_narrow": 0.5, "weight_wide": 0.5}
    assert model.inner_scores_ is None and model.inner_years_ is None


def test_average_scores_no_worse_than_the_mean_component() -> None:
    X, z = make_frame()
    model = QuantileAverageRegressor(
        [("low", Normal(-0.8, 0.4)), ("high", Normal(0.8, 0.4))]
    ).fit(X, z)
    parts = [quantile_crps(z, q, LEVELS) for q in model.component_quantiles(X).values()]
    _, quantiles = model.predict_quantile_grid(X)
    score = quantile_crps(z, quantiles, LEVELS)
    assert score <= np.mean(parts)
    # The two biases cancel, so the average also beats both components.
    assert score < min(parts)


def test_stacked_weights_use_the_latest_years_out_of_fold() -> None:
    X, z = make_frame()
    components = [("good", Normal(0.0, 0.5)), ("biased", Normal(1.5, 0.5))]
    model = QuantileAverageRegressor(components, method="stacked", inner_folds=3)
    model.fit(X, z)
    assert model.inner_years_ == (2009, 2010, 2011)
    weights = model.weight_table()
    assert weights["good"] > 0.95 and weights.sum() == pytest.approx(1.0)
    scores = model.inner_scores_
    assert list(scores.index) == ["good", "biased", COMBINED]
    assert scores[COMBINED] <= scores.drop(COMBINED).min() + 1e-9
    held_out = (X["release_year"] >= 2009).to_numpy()
    rows, target = X[held_out], z[held_out]
    expected = gaussian_quantiles(rows["x"].to_numpy(), 0.5)
    assert scores["good"] == pytest.approx(quantile_crps(target, expected, LEVELS))
    # The components themselves are refitted on every training row.
    assert [m.n_rows_ for m in model.estimators_] == [len(X), len(X)]


def test_quantiles_are_raised_to_zero_before_averaging() -> None:
    X, z = make_frame(n=40)
    low = X.assign(x=0.1)
    model = QuantileAverageRegressor(
        [("a", Normal(0.0, 0.5)), ("b", Normal(0.5, 0.5))]
    ).fit(X, z)
    _, quantiles = model.predict_quantile_grid(low)
    a = np.maximum(0.1 + 0.5 * stats.norm.ppf(LEVELS), 0.0)
    b = np.maximum(0.6 + 0.5 * stats.norm.ppf(LEVELS), 0.0)
    np.testing.assert_allclose(quantiles[0], (a + b) / 2)
    assert (np.diff(quantiles, axis=1) >= 0).all()


def test_stacking_falls_back_to_equal_weights_on_short_histories() -> None:
    X, z = make_frame()
    recent = (X["release_year"] >= 2008).to_numpy()
    components = [("a", Normal(0.0)), ("b", Normal(1.0))]
    model = QuantileAverageRegressor(components, method="stacked")
    with pytest.warns(UserWarning, match="equal weights"):
        model.fit(X[recent], z[recent])
    np.testing.assert_allclose(model.weights_, [0.5, 0.5])
    assert model.inner_scores_ is None


def test_clone_keeps_the_components_unfitted() -> None:
    X, z = make_frame(n=300)
    model = QuantileAverageRegressor([("a", Normal()), ("b", Normal(0.3))])
    clone(model).fit(X, z)
    assert not hasattr(model, "estimators_")
    assert not hasattr(model.estimators[0][1], "last_year_")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"estimators": []},
        {"estimators": [("a", Normal()), ("a", Normal())]},
        {"method": "median"},
        {"inner_folds": 0},
        {"min_train_years": True},
        {"n_levels": 10},
    ],
)
def test_invalid_parameters_are_rejected(kwargs: dict) -> None:
    X, z = make_frame(n=60)
    params = {"estimators": [("a", Normal()), ("b", Normal(0.3))], **kwargs}
    with pytest.raises(ValueError):
        QuantileAverageRegressor(**params).fit(X, z)


def test_components_must_give_a_distribution() -> None:
    class PointOnly(RegressorMixin, BaseEstimator):
        pass

    X, z = make_frame(n=60)
    with pytest.raises(TypeError, match="predictive distribution"):
        QuantileAverageRegressor([("a", PointOnly())]).fit(X, z)


def test_method_is_built_from_the_interval_configuration() -> None:
    assert METHODS == AVERAGE_WEIGHTINGS
    settings = {
        "point_model": "ridge",
        "scale_model": "ridge",
        "average_components": ["gaussian", "conformal_distribution"],
        "average_weighting": "mean",
        "average_inner_folds": 2,
        "average_min_train_years": 6,
    }
    config = config_from_dict({"intervals": settings})
    assert interval_dependency("quantile_average", config) is None
    model = make_interval_model("quantile_average", config)
    assert isinstance(model, QuantileAverageRegressor)
    names, components = zip(*model.estimators, strict=True)
    assert names == ("gaussian", "conformal_distribution")
    assert isinstance(components[0], GaussianRegressor)
    assert isinstance(components[1], ConformalDistributionRegressor)
    assert (model.method, model.inner_folds, model.min_train_years) == ("mean", 2, 6)
    assert (model.n_levels, model.alpha) == (19, 0.1)
    mismatched = config_from_dict({"intervals": {**settings, "n_levels": 20}})
    with pytest.raises(ValueError, match="does not contain the level"):
        make_interval_model("quantile_average", mismatched)


def test_dependency_names_the_first_missing_component(monkeypatch) -> None:
    monkeypatch.setattr(
        "vgsales.models.intervals.missing_dependency",
        lambda name, config=None: f"{name} missing" if name == "lightgbm" else None,
    )
    settings = {"point_model": "ridge", "scale_model": "ridge"}
    config = config_from_dict({"intervals": settings})
    assert interval_dependency("quantile_average", config) == "lightgbm missing"
    with pytest.raises(ImportError, match="quantile_average"):
        make_interval_model("quantile_average", config)
    core = {**settings, "average_components": ["gaussian", "student_t"]}
    config = config_from_dict({"intervals": core})
    assert interval_dependency("quantile_average", config) is None


def test_weights_are_reported_by_fold() -> None:
    X, z = make_frame()
    model = QuantileAverageRegressor(
        [("good", Normal(0.0, 0.5)), ("biased", Normal(1.0, 0.5))],
        method="stacked",
        inner_folds=2,
    )
    cv = ExpandingWindowSplit(n_splits=3, min_train_years=8)
    result = cross_validate_intervals(model, X, np.expm1(z), cv, alpha=0.1, n_levels=19)
    assert result.diagnostics == ("weight_good", "weight_biased")
    weights = result.per_fold[list(result.diagnostics)]
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    assert (weights["weight_good"] > 0.9).all()
    assert result.has_grid and set(GRID_METRICS) <= set(result.metrics)
    assert result.summary().loc["pooled", "coverage"] == pytest.approx(0.9, abs=0.06)


def test_average_sets_quantities_from_its_grid() -> None:
    X, z = make_frame()
    model = QuantileAverageRegressor([("a", Normal(0.1)), ("b", Normal(-0.1))])
    result = evaluate_decisions(
        {"quantile_average": model},
        Center(),
        X,
        np.expm1(z),
        ExpandingWindowSplit(n_splits=2, min_train_years=8),
        underage_costs=(1.0, 9.0),
    )
    in_stock = result.summary().xs("quantile_average", level="rule")["in_stock"]
    assert in_stock.loc[0.9] == pytest.approx(0.9, abs=0.06)
    assert in_stock.loc[0.5] == pytest.approx(0.5, abs=0.1)
