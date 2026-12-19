import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.linear_model import LinearRegression, LogisticRegression

from vgsales.config import load_config
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import prepare_dataset
from vgsales.evaluation.interval_cv import cross_validate_intervals
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.conformal import SplitConformalRegressor, conformal_quantile
from vgsales.models.registry import make_model
from vgsales.models.weighted_conformal import (
    DIAGNOSTICS,
    WeightedConformalRegressor,
    l2_logistic_regression,
    likelihood_ratios,
    make_domain_classifier,
    weighted_conformal_quantiles,
)


class OnX(RegressorMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnX":
        self.model_ = LinearRegression().fit(X[["x"]], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[["x"]])


class Indifferent(ClassifierMixin, BaseEstimator):
    """Assigns every row the share of forecast rows, so all ratios are one."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Indifferent":
        self.classes_ = np.array([0, 1])
        self.share_ = float(np.mean(y))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.full(len(X), self.share_)
        return np.column_stack([1.0 - p, p])


def shifted_frame(n: int, share_b: float, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Genre B has four times the noise of genre A."""
    rng = np.random.default_rng(seed)
    genre = np.where(rng.random(n) < share_b, "B", "A")
    x = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x": x,
            "genre": genre,
            "release_year": rng.integers(2000, 2010, size=n),
            GROUP_COLUMN: [f"title {seed}-{i}" for i in range(n)],
        }
    )
    scale = np.where(genre == "B", 1.0, 0.25)
    return frame, 0.5 * x + rng.normal(size=n) * scale


@pytest.mark.parametrize("n", [9, 20, 57, 200])
@pytest.mark.parametrize("alpha", [0.1, 0.2])
def test_equal_weights_give_the_split_conformal_quantile(n: int, alpha: float) -> None:
    scores = np.random.default_rng(n).exponential(size=n)
    quantiles = weighted_conformal_quantiles(scores, np.ones(n), np.ones(3), alpha)
    np.testing.assert_allclose(quantiles, conformal_quantile(scores, alpha))


def test_weights_move_the_quantile_and_can_make_it_unbounded() -> None:
    scores = np.arange(1.0, 21.0)
    flat = weighted_conformal_quantiles(scores, np.ones(20), [1.0], 0.1)
    tilted = weighted_conformal_quantiles(scores, np.linspace(0.1, 2.0, 20), [1.0], 0.1)
    assert tilted[0] >= flat[0]
    heavy = weighted_conformal_quantiles(scores, np.ones(20), [1.0, 5.0], 0.1)
    assert np.isfinite(heavy[0]) and np.isinf(heavy[1])
    assert np.isinf(weighted_conformal_quantiles(scores[:5], np.ones(5), [1.0], 0.1))
    with pytest.raises(ValueError, match="aligned"):
        weighted_conformal_quantiles(scores, np.ones(3), [1.0], 0.1)
    with pytest.raises(ValueError, match="non-negative"):
        weighted_conformal_quantiles(scores, -np.ones(20), [1.0], 0.1)


@pytest.mark.parametrize("C", [0.05, 1.0, 20.0])
def test_logistic_regression_minimises_the_documented_objective(C: float) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    labels = rng.random(300) < 1.0 / (1.0 + np.exp(-(0.3 + X @ [1.0, -0.5, 0.0])))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        model = l2_logistic_regression(C).fit(X, labels)
    residuals = labels - model.predict_proba(X)[:, 1]
    # Stationarity of the penalised log-likelihood; the intercept is not penalised.
    np.testing.assert_allclose(X.T @ residuals, model.coef_[0] / C, atol=2e-2)
    assert residuals.sum() == pytest.approx(0.0, abs=2e-2)


def test_logistic_regression_names_the_penalty_by_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Earlier(LogisticRegression):
        def __init__(self, C=1.0, solver="lbfgs", max_iter=100):
            self.C, self.solver, self.max_iter = C, solver, max_iter

    class Later(LogisticRegression):
        def __init__(self, alpha=1.0, solver="auto", max_iter=100):
            self.alpha, self.solver, self.max_iter = alpha, solver, max_iter

    module = "vgsales.models.weighted_conformal.LogisticRegression"
    monkeypatch.setattr(module, Earlier)
    assert l2_logistic_regression(4.0).C == 4.0
    monkeypatch.setattr(module, Later)
    assert l2_logistic_regression(4.0).alpha == 0.25
    for invalid in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="positive and finite"):
            l2_logistic_regression(invalid)


def test_likelihood_ratios_follow_the_shift() -> None:
    cal, _ = shifted_frame(600, share_b=0.1, seed=1)
    new, _ = shifted_frame(300, share_b=0.8, seed=2)
    classifier = make_domain_classifier(categorical=["genre"], numeric=["x"])
    w_cal, w_new = likelihood_ratios(classifier, cal, new)
    is_b = (cal["genre"] == "B").to_numpy()
    # The true ratios are 0.8 / 0.1 = 8 for genre B and 0.2 / 0.9 for genre A.
    assert np.median(w_cal[is_b]) == pytest.approx(8.0, rel=0.35)
    assert np.median(w_cal[~is_b]) == pytest.approx(0.2 / 0.9, rel=0.35)
    assert w_new.shape == (300,)
    with pytest.raises(ValueError, match="clip"):
        likelihood_ratios(classifier, cal, new, clip=0.6)
    with pytest.raises(ValueError, match="both"):
        likelihood_ratios(classifier, cal, new.iloc[:0])


def test_indifferent_classifier_reproduces_split_conformal() -> None:
    X, z = shifted_frame(1500, share_b=0.3, seed=3)
    weighted = WeightedConformalRegressor(OnX(), classifier=Indifferent()).fit(X, z)
    pooled = SplitConformalRegressor(OnX()).fit(X, z)
    query, _ = shifted_frame(50, share_b=0.3, seed=4)
    for a, b in zip(
        weighted.predict_interval(query), pooled.predict_interval(query), strict=True
    ):
        np.testing.assert_allclose(a, b)
    assert weighted.calibration_effective_size(query) == pytest.approx(
        weighted.n_calibration_
    )
    diagnostics = weighted.interval_diagnostics(query)
    assert tuple(diagnostics) == DIAGNOSTICS
    assert diagnostics["n_calibration"] == weighted.n_calibration_
    assert diagnostics["calibration_ess"] == pytest.approx(weighted.n_calibration_)
    assert diagnostics["unbounded_share"] == 0.0


def test_small_batches_receive_equal_weights() -> None:
    X, z = shifted_frame(1500, share_b=0.1, seed=5)
    classifier = make_domain_classifier(categorical=["genre"], numeric=["x"])
    model = WeightedConformalRegressor(OnX(), classifier=classifier, min_batch=20)
    model.fit(X, z)
    query, _ = shifted_frame(10, share_b=0.9, seed=6)
    lower, upper = model.predict_interval(query)
    np.testing.assert_allclose(upper - lower, 2 * model.quantile_)


def test_weighting_restores_coverage_under_covariate_shift() -> None:
    X, z = shifted_frame(6000, share_b=0.1, seed=7)
    query, z_query = shifted_frame(2000, share_b=0.8, seed=8)
    classifier = make_domain_classifier(categorical=["genre"], numeric=["x"])
    weighted = WeightedConformalRegressor(OnX(), classifier=classifier).fit(X, z)
    pooled = SplitConformalRegressor(OnX()).fit(X, z)
    coverage = {}
    for name, model in (("weighted", weighted), ("pooled", pooled)):
        lower, upper = model.predict_interval(query)
        coverage[name] = np.mean((z_query >= lower) & (z_query <= upper))
    assert coverage["pooled"] < 0.8
    assert coverage["weighted"] == pytest.approx(0.9, abs=0.04)
    assert not weighted.unbounded(query).any()
    assert weighted.calibration_effective_size(query) < weighted.n_calibration_


def test_unbounded_rows_receive_the_largest_score() -> None:
    X, z = shifted_frame(400, share_b=0.02, seed=9)
    query, _ = shifted_frame(40, share_b=1.0, seed=10)
    classifier = make_domain_classifier(categorical=["genre"], numeric=["x"])
    model = WeightedConformalRegressor(OnX(), classifier=classifier, clip=0.001)
    model.fit(X, z)
    mask = model.unbounded(query)
    assert mask.any()
    lower, upper = model.predict_interval(query)
    assert np.isfinite(lower).all() and np.isfinite(upper).all()
    np.testing.assert_allclose((upper - lower)[mask] / 2, model.scores_.max())
    diagnostics = model.interval_diagnostics(query)
    assert diagnostics["unbounded_share"] == pytest.approx(mask.mean())
    assert diagnostics["calibration_ess"] == pytest.approx(
        model.calibration_effective_size(query)
    )
    assert diagnostics["calibration_ess"] < diagnostics["n_calibration"]
    assert model.interval_diagnostics(query.iloc[:0])["unbounded_share"] == 0.0


def test_invalid_parameters_and_cloning() -> None:
    X, z = shifted_frame(600, share_b=0.3, seed=11)
    with pytest.raises(ValueError, match="clip"):
        WeightedConformalRegressor(OnX(), clip=0.0).fit(X, z)
    with pytest.raises(ValueError, match="min_batch"):
        WeightedConformalRegressor(OnX(), min_batch=0).fit(X, z)
    with pytest.raises(ValueError, match="at least one column"):
        make_domain_classifier(categorical=[], numeric=[])
    params = clone(WeightedConformalRegressor(OnX(), clip=0.05)).get_params(deep=False)
    assert params["clip"] == 0.05


def test_weighted_intervals_on_release_year_folds() -> None:
    config = load_config()
    raw = make_synthetic(SyntheticSpec(n_titles=1500), seed=config.seed)
    X, y = prepare_dataset(raw, config).development()
    model = WeightedConformalRegressor(make_model("ridge", config), alpha=0.1)
    cv = ExpandingWindowSplit(n_splits=3, min_train_years=8, group_column=GROUP_COLUMN)
    result = cross_validate_intervals(model, X, y, cv, alpha=0.1)
    assert len(result.per_fold) == 3
    assert (result.per_fold["width_log"] > 0).all()
    assert 0.0 < result.summary().loc["pooled", "coverage"] <= 1.0
    assert result.diagnostics == DIAGNOSTICS
    folds = result.per_fold
    assert (folds["calibration_ess"] > 0).all()
    assert (folds["calibration_ess"] <= folds["n_calibration"] + 1e-9).all()
    assert folds["unbounded_share"].between(0.0, 1.0).all()
    assert not set(DIAGNOSTICS) & set(result.summary().columns)
