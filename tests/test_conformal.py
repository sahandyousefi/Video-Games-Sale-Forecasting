import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression

from vgsales.config import config_from_dict, load_config
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import prepare_dataset
from vgsales.evaluation.interval_cv import cross_validate_intervals
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.baselines import make_baseline
from vgsales.models.conformal import (
    ConformalQuantileRegressor,
    SplitConformalRegressor,
    calibration_split,
    conformal_quantile,
    min_calibration_size,
)
from vgsales.models.conformal_distribution import ConformalDistributionRegressor
from vgsales.models.gaussian import GaussianRegressor
from vgsales.models.group_conformal import GroupConformalRegressor
from vgsales.models.intervals import (
    INTERVAL_METHODS,
    POINT_MODEL_METHODS,
    conformal_interval,
    interval_dependency,
    make_interval_model,
)
from vgsales.models.mondrian import MondrianConformalRegressor
from vgsales.models.normalized import NormalizedConformalRegressor
from vgsales.models.quantile import (
    QuantileGridRegressor,
    QuantileIntervalRegressor,
    predict_sales_interval,
)
from vgsales.models.recalibration import RecalibratedRegressor
from vgsales.models.registry import is_available
from vgsales.models.student_t import StudentTRegressor
from vgsales.models.target import with_target_transform
from vgsales.models.weighted_conformal import (
    WeightedConformalRegressor,
    l2_logistic_regression,
)


class OnX(RegressorMixin, BaseEstimator):
    """Linear regression on the column ``x`` that records its training years."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnX":
        self.model_ = LinearRegression().fit(X[["x"]], y)
        self.years_ = (int(X["release_year"].min()), int(X["release_year"].max()))
        self.n_rows_ = len(X)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[["x"]])


class Band(OnX):
    """Regression on ``x`` with a band of fixed half-width around it."""

    def __init__(self, alpha: float = 0.1, half_width: float = 0.1) -> None:
        self.alpha = alpha
        self.half_width = half_width

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        center = self.predict(X)
        return center - self.half_width, center + self.half_width


def make_frame(rng: np.random.Generator, n: int, years: tuple[int, int]) -> tuple:
    x = rng.normal(size=n)
    frame = pd.DataFrame(
        {"x": x, "release_year": rng.integers(years[0], years[1] + 1, size=n)}
    )
    return frame, 1.0 + 0.5 * x + rng.standard_t(df=4, size=n) * 0.3


def test_conformal_quantile_rank() -> None:
    scores = np.arange(19, 0, -1, dtype=float)
    assert conformal_quantile(scores, 0.1) == 18.0
    assert conformal_quantile(scores, 0.5) == 10.0
    assert conformal_quantile(np.arange(1.0, 10.0), 0.1) == 9.0
    assert min_calibration_size(0.1) == 9
    assert min_calibration_size(0.05) == 19
    with pytest.raises(ValueError, match="at least 9"):
        conformal_quantile(np.arange(1.0, 9.0), 0.1)
    with pytest.raises(ValueError, match="between 0 and 1"):
        conformal_quantile(scores, 0.0)
    with pytest.raises(ValueError, match="finite"):
        conformal_quantile([1.0, np.nan], 0.5)


def test_marginal_coverage_on_exchangeable_data() -> None:
    rng = np.random.default_rng(0)
    covered, bounds = [], []
    for _ in range(200):
        X, z = make_frame(rng, 120, (2000, 2005))
        model = SplitConformalRegressor(OnX(), alpha=0.2, calibration_years=2).fit(X, z)
        X_new, z_new = make_frame(rng, 200, (2006, 2006))
        lower, upper = model.predict_interval(X_new)
        covered.append(np.mean((z_new >= lower) & (z_new <= upper)))
        bounds.append(1 - 0.2 + 1 / (model.n_calibration_ + 1))
    # The mean over 200 replications has a standard error near 0.004.
    assert 0.8 - 0.015 <= np.mean(covered) <= np.mean(bounds) + 0.015


def test_point_model_never_sees_the_calibration_years() -> None:
    rng = np.random.default_rng(1)
    X, z = make_frame(rng, 300, (2000, 2009))
    model = SplitConformalRegressor(OnX(), alpha=0.1, calibration_years=3).fit(X, z)
    assert model.calibration_years_ == (2007, 2009)
    assert model.estimator_.years_[1] == 2006
    assert model.n_calibration_ == int((X["release_year"] >= 2007).sum())
    assert model.n_train_ + model.n_calibration_ == len(X)
    assert model.scores_.shape == (model.n_calibration_,)
    assert model.quantile_ == conformal_quantile(model.scores_, 0.1)

    lower, upper = model.predict_interval(X)
    center = model.predict(X)
    assert np.allclose(center - lower, model.quantile_)
    assert np.allclose(upper - center, model.quantile_)


def test_titles_with_calibration_rows_are_purged() -> None:
    rng = np.random.default_rng(2)
    X, z = make_frame(rng, 200, (2000, 2009))
    X[GROUP_COLUMN] = [f"t{i}" for i in range(len(X))]
    late = X.index[X["release_year"] == 2009][0]
    early = X.index[X["release_year"] == 2001][0]
    X.loc[early, GROUP_COLUMN] = X.loc[late, GROUP_COLUMN]
    train_idx, cal_idx = calibration_split(X, 2)
    assert early not in X.index[train_idx]
    assert early not in X.index[cal_idx]
    assert late in X.index[cal_idx]
    model = SplitConformalRegressor(OnX(), calibration_years=2).fit(X, z)
    assert model.estimator_.n_rows_ == len(X) - model.n_calibration_ - 1


def test_invalid_settings() -> None:
    rng = np.random.default_rng(3)
    X, z = make_frame(rng, 100, (2000, 2002))
    with pytest.raises(ValueError, match="point estimator"):
        SplitConformalRegressor().fit(X, z)
    with pytest.raises(ValueError, match="calibration set"):
        SplitConformalRegressor(OnX(), calibration_years=3).fit(X, z)
    with pytest.raises(ValueError, match=">= 1"):
        SplitConformalRegressor(OnX(), calibration_years=0).fit(X, z)
    with pytest.raises(TypeError, match="integer"):
        SplitConformalRegressor(OnX(), calibration_years=1.5).fit(X, z)
    with pytest.raises(ValueError, match="between 0 and 1"):
        SplitConformalRegressor(OnX(), alpha=1.5).fit(X, z)
    with pytest.raises(ValueError, match="release_year"):
        SplitConformalRegressor(OnX()).fit(X.drop(columns="release_year"), z)
    small, z_small = make_frame(rng, 40, (2000, 2010))
    with pytest.raises(ValueError, match="too few"):
        SplitConformalRegressor(OnX(), alpha=0.01, calibration_years=1).fit(
            small, z_small
        )
    params = clone(SplitConformalRegressor(OnX(), alpha=0.3)).get_params()
    assert params["alpha"] == 0.3
    assert params["calibration_years"] == 2


def test_cqr_scores_and_adjusted_bounds() -> None:
    rng = np.random.default_rng(5)
    X, z = make_frame(rng, 300, (2000, 2009))
    model = ConformalQuantileRegressor(Band(half_width=0.1), alpha=0.2).fit(X, z)
    assert model.estimator_.alpha == 0.2
    assert model.estimator.alpha == 0.1
    cal = (X["release_year"] >= 2008).to_numpy()
    center = model.estimator_.predict(X[cal])
    expected = np.maximum(center - 0.1 - z[cal], z[cal] - center - 0.1)
    assert np.allclose(model.scores_, expected)
    assert model.quantile_ == conformal_quantile(expected, 0.2)
    assert model.quantile_ > 0

    lower, upper = model.predict_interval(X)
    point = model.predict(X)
    assert np.allclose(lower, point - 0.1 - model.quantile_)
    assert np.allclose(upper, point + 0.1 + model.quantile_)


def test_cqr_shrinks_wide_intervals_without_emptying_them() -> None:
    rng = np.random.default_rng(6)
    X, z = make_frame(rng, 300, (2000, 2009))
    model = ConformalQuantileRegressor(Band(half_width=5.0), alpha=0.2).fit(X, z)
    assert model.quantile_ < 0
    lower, upper = model.predict_interval(X)
    point = model.predict(X)
    assert np.allclose(upper - lower, 2 * (5.0 + model.quantile_))
    assert (lower <= point).all()
    assert (point <= upper).all()

    # A test row whose band is narrower than 2|Q| collapses to its point forecast.
    model.estimator_.half_width = 0.5
    assert 0.5 + model.quantile_ < 0
    lower, upper = model.predict_interval(X)
    assert np.allclose(lower, point)
    assert np.allclose(upper, point)


def test_cqr_restores_coverage_of_a_narrow_band() -> None:
    rng = np.random.default_rng(7)
    raw, calibrated = [], []
    for _ in range(100):
        X, z = make_frame(rng, 150, (2000, 2005))
        model = ConformalQuantileRegressor(Band(), alpha=0.2).fit(X, z)
        X_new, z_new = make_frame(rng, 200, (2006, 2006))
        lower, upper = model.estimator_.predict_interval(X_new)
        raw.append(np.mean((z_new >= lower) & (z_new <= upper)))
        lower, upper = model.predict_interval(X_new)
        calibrated.append(np.mean((z_new >= lower) & (z_new <= upper)))
    assert np.mean(raw) < 0.4
    assert 0.78 <= np.mean(calibrated) <= 0.86


def test_cqr_needs_an_interval_model() -> None:
    rng = np.random.default_rng(8)
    X, z = make_frame(rng, 100, (2000, 2005))
    with pytest.raises(TypeError, match="does not predict intervals"):
        ConformalQuantileRegressor(OnX()).fit(X, z)
    with pytest.raises(ValueError, match="point estimator"):
        ConformalQuantileRegressor().fit(X, z)


@pytest.fixture(scope="module")
def dataset():
    return prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=600), seed=4), load_config()
    )


def test_sales_intervals_are_multiplicative_bands(dataset) -> None:
    X, y = dataset.development()
    X_test, _ = dataset.holdout()
    point = make_baseline("ridge", load_config().features, alpha=1.0)
    model = with_target_transform(SplitConformalRegressor(point), "log1p").fit(X, y)
    lower, upper = predict_sales_interval(model, X_test)
    y_hat = model.predict(X_test)
    q = model.regressor_.quantile_
    assert np.allclose(lower, (1 + y_hat) * np.exp(-q) - 1)
    assert np.allclose(upper, (1 + y_hat) * np.exp(q) - 1)


def test_conformal_intervals_on_the_folds(dataset) -> None:
    X, y = dataset.development()
    config = config_from_dict({"intervals": {"point_model": "ridge"}})
    model = make_interval_model("conformal", config)
    splitter = ExpandingWindowSplit(n_splits=3, min_train_years=6)
    result = cross_validate_intervals(model, X, y, splitter, alpha=0.1)
    assert len(result.per_fold) == 3
    widths = result.per_fold["width_log"]
    assert (widths > 0).all()
    assert 0.0 < result.summary().loc["pooled", "coverage"] <= 1.0


def test_interval_methods_registry() -> None:
    config = load_config()
    assert INTERVAL_METHODS == (
        "quantile",
        "conformal",
        "mondrian",
        "group_conformal",
        "weighted",
        "normalized",
        "gaussian",
        "student_t",
        "recalibrated",
        "conformal_distribution",
        "quantile_grid",
        "mlp_quantile_grid",
        "mlp_mixture",
        "quantile_average",
        "cqr",
    )
    assert set(config.intervals.methods) <= set(INTERVAL_METHODS)
    ridge = config_from_dict({"intervals": {"point_model": "ridge"}})
    assert interval_dependency("conformal", ridge) is None
    model = make_interval_model("conformal", ridge)
    assert isinstance(model, SplitConformalRegressor)
    assert model.alpha == ridge.intervals.alpha
    assert model.calibration_years == 2
    with pytest.raises(ValueError, match="unknown interval method"):
        make_interval_model("bootstrap", config)
    settings = {"point_model": "ridge", "mondrian_by": ["genre", "platform_generation"]}
    mondrian_config = config_from_dict(
        {"intervals": {**settings, "min_group_size": 20}}
    )
    assert interval_dependency("mondrian", mondrian_config) is None
    mondrian = make_interval_model("mondrian", mondrian_config)
    assert isinstance(mondrian, MondrianConformalRegressor)
    assert mondrian.by == ("genre", "platform_generation")
    assert mondrian.min_group_size == 20
    assert mondrian.alpha == mondrian_config.intervals.alpha
    group_config = config_from_dict(
        {
            "intervals": {
                "point_model": "ridge",
                "group_by": ["platform_family"],
                "group_forecast_bins": 4,
                "min_group_size": 30,
            }
        }
    )
    assert interval_dependency("group_conformal", group_config) is None
    group = make_interval_model("group_conformal", group_config)
    assert isinstance(group, GroupConformalRegressor)
    assert (group.by, group.forecast_bins) == (("platform_family",), 4)
    assert group.min_group_size == 30
    settings = {
        "point_model": "ridge",
        "weighted_categorical": ["genre"],
        "weighted_numeric": ["critic_score"],
        "weighted_C": 0.5,
        "weighted_clip": 0.05,
        "weighted_min_batch": 25,
    }
    weighted_config = config_from_dict({"intervals": settings})
    assert interval_dependency("weighted", weighted_config) is None
    weighted = make_interval_model("weighted", weighted_config)
    assert isinstance(weighted, WeightedConformalRegressor)
    assert (weighted.clip, weighted.min_batch) == (0.05, 25)
    encoder = weighted.classifier.steps[0][1]
    assert [cols for _, _, cols in encoder.transformers] == [
        ["genre"],
        ["critic_score"],
    ]
    penalty = weighted.classifier.steps[-1][1].get_params()
    expected = l2_logistic_regression(0.5).get_params()
    assert penalty == expected != l2_logistic_regression(1.0).get_params()
    settings = {"point_model": "ridge", "scale_folds": None, "scale_floor": 0.2}
    normalized_config = config_from_dict({"intervals": settings})
    assert interval_dependency("normalized", normalized_config) is None
    normalized = make_interval_model("normalized", normalized_config)
    assert isinstance(normalized, NormalizedConformalRegressor)
    assert (normalized.scale_folds, normalized.scale_floor) == (None, 0.2)
    assert type(normalized.scale_estimator.steps[-1][1]).__name__ == "Ridge"
    assert normalized.alpha == normalized_config.intervals.alpha
    assert interval_dependency("gaussian", normalized_config) is None
    gaussian = make_interval_model("gaussian", normalized_config)
    assert isinstance(gaussian, GaussianRegressor)
    assert (
        gaussian.get_params(deep=False).keys()
        == normalized.get_params(deep=False).keys()
    )
    for key in ("alpha", "calibration_years", "scale_folds", "scale_floor"):
        assert getattr(gaussian, key) == getattr(normalized, key)
    assert type(gaussian.estimator.steps[-1][1]).__name__ == "Ridge"
    student = make_interval_model("student_t", normalized_config)
    assert isinstance(student, StudentTRegressor)
    params = student.get_params(deep=False)
    assert params.keys() == gaussian.get_params(deep=False).keys()
    for key in ("alpha", "calibration_years", "scale_folds", "scale_floor"):
        assert getattr(student, key) == getattr(normalized, key)
    assert interval_dependency("recalibrated", normalized_config) is None
    recalibrated = make_interval_model("recalibrated", normalized_config)
    assert isinstance(recalibrated, RecalibratedRegressor)
    assert isinstance(recalibrated.estimator, StudentTRegressor)
    for key in ("alpha", "calibration_years", "scale_folds", "scale_floor"):
        assert getattr(recalibrated.estimator, key) == getattr(student, key)
    assert recalibrated.n_levels == normalized_config.intervals.n_levels
    assert recalibrated.alpha == normalized_config.intervals.alpha
    gaussian_base = config_from_dict(
        {"intervals": {**settings, "recalibration_base": "gaussian"}}
    )
    base = make_interval_model("recalibrated", gaussian_base).estimator
    assert type(base) is GaussianRegressor
    assert interval_dependency("conformal_distribution", normalized_config) is None
    distribution = make_interval_model("conformal_distribution", normalized_config)
    assert isinstance(distribution, ConformalDistributionRegressor)
    assert distribution.scale_estimator is not None
    for key in ("alpha", "calibration_years", "scale_folds", "scale_floor"):
        assert getattr(distribution, key) == getattr(normalized, key)
    assert distribution.scale_link == normalized.scale_link == "identity"
    assert gaussian.scale_link == student.scale_link == "log"
    logged = config_from_dict({"intervals": {**settings, "scale_link": "log"}})
    for method in ("normalized", "conformal_distribution", "gaussian"):
        assert make_interval_model(method, logged).scale_link == "log"
    assert distribution.n_levels == normalized_config.intervals.n_levels
    assert distribution.random_state == normalized_config.seed
    assert (distribution.tail, distribution.tail_share) == ("pareto", 0.1)
    unscaled = config_from_dict(
        {"intervals": {**settings, "conformal_distribution_scaled": False}}
    )
    plain = make_interval_model("conformal_distribution", unscaled)
    assert plain.scale_estimator is None
    mismatched = config_from_dict({"intervals": {**settings, "n_levels": 20}})
    with pytest.raises(ValueError, match="does not contain the level"):
        make_interval_model("conformal_distribution", mismatched)
    unknown = config_from_dict({"intervals": {"point_model": "forest"}})
    with pytest.raises(ValueError, match="unknown model"):
        make_interval_model("conformal", unknown)
    if is_available("lightgbm"):
        quantile = make_interval_model("quantile", config)
        assert isinstance(quantile, QuantileIntervalRegressor)
        assert quantile.random_state == config.seed
        cqr = make_interval_model("cqr", config)
        assert isinstance(cqr, ConformalQuantileRegressor)
        assert isinstance(cqr.estimator, QuantileIntervalRegressor)
        assert cqr.estimator.get_params() == quantile.get_params()
        assert cqr.calibration_years == config.intervals.calibration_years
        grid = make_interval_model("quantile_grid", config)
        assert isinstance(grid, QuantileGridRegressor)
        assert (grid.n_levels, grid.alpha) == (19, config.intervals.alpha)
        assert grid.random_state == config.seed
        coarse = config_from_dict({"intervals": {"n_levels": 9, "alpha": 0.2}})
        assert make_interval_model("quantile_grid", coarse).n_levels == 9
        mismatched = config_from_dict({"intervals": {"n_levels": 20}})
        with pytest.raises(ValueError, match="does not contain the level"):
            make_interval_model("quantile_grid", mismatched)
    else:
        for method in ("quantile", "quantile_grid", "cqr"):
            with pytest.raises(ImportError, match="lightgbm"):
                make_interval_model(method, config)


def test_conformal_interval_wraps_any_point_model() -> None:
    config = config_from_dict(
        {"intervals": {"mondrian_by": ["platform_family"], "scale_folds": None}}
    )
    point = OnX()
    types = {
        "conformal": SplitConformalRegressor,
        "mondrian": MondrianConformalRegressor,
        "group_conformal": GroupConformalRegressor,
        "weighted": WeightedConformalRegressor,
        "normalized": NormalizedConformalRegressor,
    }
    assert set(types) == set(POINT_MODEL_METHODS)
    for method, kind in types.items():
        model = conformal_interval(method, point, config)
        assert type(model) is kind
        assert model.estimator is point
        assert (model.alpha, model.calibration_years) == (0.1, 2)
    assert conformal_interval("mondrian", point, config).by == ("platform_family",)
    scale = OnX()
    normalized = conformal_interval("normalized", point, config, scale=scale)
    assert normalized.scale_estimator is scale
    assert normalized.scale_folds is None
    with pytest.raises(ValueError, match="does not wrap a point model"):
        conformal_interval("cqr", point, config)


@pytest.mark.skipif(not is_available("lightgbm"), reason="lightgbm is not installed")
def test_cqr_with_lightgbm_quantiles_on_the_folds(dataset) -> None:
    X, y = dataset.development()
    fast = {"n_estimators": 150, "early_stopping_rounds": 20, "validation_years": 2}
    config = config_from_dict({"intervals": {"quantile_params": fast}})
    model = make_interval_model("cqr", config)
    splitter = ExpandingWindowSplit(n_splits=2, min_train_years=8)
    result = cross_validate_intervals(model, X, y, splitter, alpha=0.1)
    frame = result.predictions
    assert (frame["lower"] <= frame["y_pred"] + 1e-9).all()
    assert (frame["y_pred"] <= frame["upper"] + 1e-9).all()
    assert 0.0 < result.summary().loc["pooled", "coverage"] <= 1.0


def test_normalized_dependency_names_the_scale_model(monkeypatch) -> None:
    config = config_from_dict(
        {"intervals": {"point_model": "ridge", "scale_model": "lightgbm"}}
    )
    monkeypatch.setattr(
        "vgsales.models.intervals.missing_dependency",
        lambda name, config=None: (
            "lightgbm is not installed" if name == "lightgbm" else None
        ),
    )
    assert interval_dependency("conformal", config) is None
    assert interval_dependency("normalized", config) == "lightgbm is not installed"
    assert interval_dependency("gaussian", config) == "lightgbm is not installed"
    assert interval_dependency("student_t", config) == "lightgbm is not installed"
    assert interval_dependency("recalibrated", config) == "lightgbm is not installed"
    assert (
        interval_dependency("conformal_distribution", config)
        == "lightgbm is not installed"
    )
    unscaled = config_from_dict(
        {
            "intervals": {
                "point_model": "ridge",
                "scale_model": "lightgbm",
                "conformal_distribution_scaled": False,
            }
        }
    )
    assert interval_dependency("conformal_distribution", unscaled) is None
    with pytest.raises(ImportError, match="normalized"):
        make_interval_model("normalized", config)


def test_quantile_network_method(monkeypatch) -> None:
    config = config_from_dict(
        {
            "intervals": {"alpha": 0.2, "n_levels": 9},
            "models": {"params": {"mlp": {"hidden": [16], "max_epochs": 5}}},
        }
    )
    monkeypatch.setattr(
        "vgsales.models.intervals.missing_dependency",
        lambda name, config=None: "torch is not installed" if name == "mlp" else None,
    )
    assert interval_dependency("mlp_quantile_grid", config) == "torch is not installed"
    with pytest.raises(ImportError, match="mlp_quantile_grid"):
        make_interval_model("mlp_quantile_grid", config)
    monkeypatch.undo()
    pytest.importorskip("torch")
    model = make_interval_model("mlp_quantile_grid", config)
    assert (model.n_levels, model.alpha) == (9, 0.2)
    assert (tuple(model.hidden), model.max_epochs) == ((16,), 5)
    assert model.random_state == config.seed
    uneven = config_from_dict({"intervals": {"alpha": 0.2, "n_levels": 8}})
    with pytest.raises(ValueError, match="does not contain"):
        make_interval_model("mlp_quantile_grid", uneven)


def test_mixture_network_method(monkeypatch) -> None:
    config = config_from_dict(
        {
            "intervals": {
                "alpha": 0.2,
                "n_levels": 9,
                "mixture_components": 2,
                "mixture_min_scale": 0.05,
            },
            "models": {"params": {"mlp": {"hidden": [16], "max_epochs": 5}}},
        }
    )
    monkeypatch.setattr(
        "vgsales.models.intervals.missing_dependency",
        lambda name, config=None: "torch is not installed" if name == "mlp" else None,
    )
    assert interval_dependency("mlp_mixture", config) == "torch is not installed"
    with pytest.raises(ImportError, match="mlp_mixture"):
        make_interval_model("mlp_mixture", config)
    monkeypatch.undo()
    pytest.importorskip("torch")
    model = make_interval_model("mlp_mixture", config)
    assert (model.n_components, model.min_scale) == (2, 0.05)
    assert (model.n_levels, model.alpha) == (9, 0.2)
    assert (tuple(model.hidden), model.max_epochs) == ((16,), 5)
    assert model.random_state == config.seed
    uneven = config_from_dict({"intervals": {"alpha": 0.2, "n_levels": 8}})
    with pytest.raises(ValueError, match="does not contain"):
        make_interval_model("mlp_mixture", uneven)


def test_normalized_intervals_on_the_folds(dataset) -> None:
    X, y = dataset.development()
    config = config_from_dict({"intervals": {"point_model": "ridge"}})
    model = make_interval_model("normalized", config)
    splitter = ExpandingWindowSplit(n_splits=3, min_train_years=6)
    result = cross_validate_intervals(model, X, y, splitter, alpha=0.1)
    assert result.diagnostics == ("scale_spread", "floored_share", "top_floored_share")
    folds = result.per_fold
    assert (folds["scale_spread"] >= 1.0).all()
    assert folds["floored_share"].between(0.0, 1.0).all()
    assert 0.0 < result.summary().loc["pooled", "coverage"] <= 1.0
