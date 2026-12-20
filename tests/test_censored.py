import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vgsales.config import config_from_dict
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.data.temporal import CENSORED
from vgsales.dataset import Dataset, prepare_dataset
from vgsales.evaluation.cv import compare_models
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.censored import (
    CensoredRegressor,
    TobitRidge,
    censoring_flags,
    check_censored,
    inverse_mills_ratio,
    make_censored,
)
from vgsales.models.registry import make_model
from vgsales.models.target import with_target_transform

COEF = np.array([0.8, -0.5, 0.0])
INTERCEPT, SCALE = 1.5, 0.6


def simulate(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, COEF.size))
    return X, INTERCEPT + X @ COEF + SCALE * rng.normal(size=n)


def censor(z: np.ndarray, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Censor ``z`` at points drawn independently of it."""
    points = np.random.default_rng(seed).normal(INTERCEPT + 0.3, 0.8, size=z.size)
    return np.minimum(z, points), z > points


def objective(
    params: np.ndarray, X: np.ndarray, y: np.ndarray, flags: np.ndarray, alpha: float
) -> float:
    coef, intercept, scale = params[:-2], params[-2], np.exp(params[-1])
    location = intercept + X @ coef
    loss = -norm.logpdf(y[~flags], location[~flags], scale).sum()
    loss -= norm.logsf(y[flags], location[flags], scale).sum()
    return loss + alpha * coef @ coef / (2.0 * scale**2)


def test_fit_without_censoring_is_ridge_regression() -> None:
    X, z = simulate(200)
    weights = np.random.default_rng(2).uniform(0.2, 2.0, size=z.size)
    for sample_weight in (None, weights):
        ridge = Ridge(alpha=5.0).fit(X, z, sample_weight=sample_weight)
        tobit = TobitRidge(alpha=5.0).fit(X, z, sample_weight=sample_weight)
        np.testing.assert_allclose(tobit.coef_, ridge.coef_, rtol=1e-7)
        assert tobit.intercept_ == pytest.approx(ridge.intercept_)
        np.testing.assert_allclose(tobit.predict(X), ridge.predict(X), rtol=1e-7)
        w = np.ones(z.size) if sample_weight is None else sample_weight
        squared = w @ (z - ridge.predict(X)) ** 2 + 5.0 * ridge.coef_ @ ridge.coef_
        assert tobit.scale_ == pytest.approx(np.sqrt(squared / w.sum()), rel=1e-6)
        assert tobit.n_censored_ == 0


def test_estimate_minimizes_the_penalized_likelihood() -> None:
    X, z = simulate(150)
    y, flags = censor(z)
    tobit = TobitRidge(alpha=3.0).fit(X, y, censored=flags)
    fitted = np.concatenate([tobit.coef_, [tobit.intercept_, np.log(tobit.scale_)]])
    value = objective(fitted, X, y, flags, 3.0)
    assert tobit.objective_ == pytest.approx(value)
    start = np.zeros(COEF.size + 2)
    reference = minimize(objective, start, args=(X, y, flags, 3.0), tol=1e-10)
    assert value <= reference.fun + 1e-8
    np.testing.assert_allclose(fitted, reference.x, atol=1e-4)


def test_independent_censoring_is_corrected() -> None:
    X, z = simulate(20_000)
    y, flags = censor(z)
    assert 0.3 < flags.mean() < 0.5
    tobit = TobitRidge(alpha=1e-3).fit(X, y, censored=flags)
    np.testing.assert_allclose(tobit.coef_, COEF, atol=0.02)
    assert tobit.intercept_ == pytest.approx(INTERCEPT, abs=0.02)
    assert tobit.scale_ == pytest.approx(SCALE, abs=0.02)

    as_final = Ridge(alpha=1e-3).fit(X, y)
    left_out = Ridge(alpha=1e-3).fit(X[~flags], y[~flags])
    assert as_final.intercept_ < INTERCEPT - 0.1
    assert left_out.intercept_ < INTERCEPT - 0.1


def test_recorded_sales_that_grow_with_the_outcome_bias_the_fit_upwards() -> None:
    X, z = simulate(20_000)
    rng = np.random.default_rng(4)
    shortfall = rng.uniform(0.0, 0.6, size=z.size)
    intercepts = []
    for share in (0.1, 0.5):
        flags = rng.random(z.size) < share
        y = np.where(flags, z - shortfall, z)
        tobit = TobitRidge(alpha=1e-3).fit(X, y, censored=flags)
        as_final = Ridge(alpha=1e-3).fit(X, y)
        assert as_final.intercept_ < INTERCEPT < tobit.intercept_
        intercepts.append(tobit.intercept_)
    assert intercepts[0] < INTERCEPT + 0.1 < intercepts[1]


def test_bounds_that_settle_nothing_leave_the_fit_unchanged() -> None:
    X, z = simulate(300)
    flags = np.zeros(z.size, dtype=bool)
    flags[:100] = True
    low = np.where(flags, -50.0, z)
    subset = TobitRidge().fit(X[~flags], z[~flags])
    tobit = TobitRidge().fit(X, low, censored=flags)
    np.testing.assert_allclose(tobit.coef_, subset.coef_, atol=1e-6)
    assert tobit.scale_ == pytest.approx(subset.scale_, rel=1e-6)

    high = np.where(flags, z + 1.0, z)
    raised = TobitRidge().fit(X, high, censored=flags)
    assert raised.intercept_ > subset.intercept_ + 0.2


def test_weights_count_rows() -> None:
    X, z = simulate(80)
    y, flags = censor(z)
    counts = np.random.default_rng(3).integers(0, 3, size=z.size)
    repeated = np.repeat(np.arange(z.size), counts)
    weighted = TobitRidge().fit(X, y, sample_weight=counts, censored=flags)
    copies = TobitRidge().fit(X[repeated], y[repeated], censored=flags[repeated])
    np.testing.assert_allclose(weighted.coef_, copies.coef_, rtol=1e-6)
    assert weighted.scale_ == pytest.approx(copies.scale_, rel=1e-6)


def test_category_with_censored_rows_only_stays_finite() -> None:
    X, z = simulate(200)
    flags = np.zeros(z.size, dtype=bool)
    flags[:20] = True
    X = np.column_stack([X, flags])
    tobit = TobitRidge().fit(X, np.where(flags, z + 2.0, z), censored=flags)
    assert 0.0 < tobit.coef_[-1] < 10.0


def test_flags_reach_the_last_step_of_a_pipeline() -> None:
    X, z = simulate(100)
    y, flags = censor(z)
    model = make_pipeline(StandardScaler(), TobitRidge(alpha=2.0))
    model.fit(X, y, tobitridge__censored=flags)
    scaled = StandardScaler().fit_transform(X)
    direct = TobitRidge(alpha=2.0).fit(scaled, y, censored=flags)
    np.testing.assert_allclose(model.predict(X), direct.predict(scaled))
    assert clone(model[-1]).get_params() == model[-1].get_params()


def test_inverse_mills_ratio_is_stable_in_the_tail() -> None:
    v = np.array([-3.0, 0.0, 2.0])
    np.testing.assert_allclose(inverse_mills_ratio(v), norm.pdf(v) / norm.cdf(v))
    tail = np.array([-1e2, -1e6])
    # Asymptotic expansion -v - 1 / v.
    np.testing.assert_allclose(inverse_mills_ratio(tail), -tail - 1 / tail, rtol=1e-7)
    assert inverse_mills_ratio(60.0) == 0.0


def test_invalid_input_is_rejected() -> None:
    X, z = simulate(30)
    flags = np.zeros(z.size, dtype=bool)
    with pytest.raises(ValueError, match="alpha"):
        TobitRidge(alpha=0.0).fit(X, z)
    with pytest.raises(ValueError, match="max_iter"):
        TobitRidge(max_iter=0).fit(X, z)
    with pytest.raises(ValueError, match="tol"):
        TobitRidge(tol=0.0).fit(X, z)
    with pytest.raises(ValueError, match="30 values"):
        TobitRidge().fit(X, z, censored=flags[:-1])
    with pytest.raises(ValueError, match="booleans"):
        check_censored(np.full(z.size, 2), z.size)
    with pytest.raises(ValueError, match="sample_weight"):
        TobitRidge().fit(X, z, sample_weight=-np.ones(z.size))
    with pytest.raises(ValueError, match="two uncensored rows"):
        TobitRidge().fit(X, z, censored=~flags)
    with pytest.raises(ValueError, match="exactly"):
        TobitRidge().fit(np.zeros((5, 1)), np.ones(5))
    with pytest.raises(ValueError, match="columns"):
        TobitRidge().fit(X, z).predict(X[:, :2])


def test_early_stop_warns() -> None:
    X, z = simulate(100)
    y, flags = censor(z)
    with pytest.warns(ConvergenceWarning, match="1 Newton steps"):
        TobitRidge(max_iter=1).fit(X, y, censored=flags)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert TobitRidge().fit(X, y, censored=flags).n_iter_ < 15


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    """Dataset whose development rows hold censored releases."""
    config = config_from_dict(
        {"data": {"censoring_window_years": 5}, "split": {"holdout_years": 1}}
    )
    raw = make_synthetic(SyntheticSpec(n_titles=900), seed=5)
    return prepare_dataset(raw, config)


def test_registered_model_reads_the_flags_of_the_frame(dataset: Dataset) -> None:
    X, y = dataset.development()
    assert 0 < X[CENSORED].sum() < len(X)
    config = config_from_dict({})
    tobit = make_model("tobit", config).fit(X, np.log1p(y))
    assert tobit.n_censored_ == tobit.regressor_[-1].n_censored_ == X[CENSORED].sum()
    X_test, _ = dataset.holdout()
    predicted = tobit.predict(X_test)
    unflagged = tobit.predict(X_test.drop(columns=CENSORED))
    np.testing.assert_array_equal(predicted, unflagged)

    ridge = make_model("ridge", config).fit(X, np.log1p(y))
    recent = X[CENSORED].to_numpy()
    assert (tobit.predict(X) - ridge.predict(X))[recent].mean() > 0
    final = X.assign(**{CENSORED: False})
    same = make_model("tobit", config).fit(final, np.log1p(y))
    np.testing.assert_allclose(same.predict(X), ridge.predict(X), atol=1e-6)


def test_flags_stay_aligned_in_cross_validation_and_weighting(
    dataset: Dataset,
) -> None:
    X, y = dataset.development()
    config = config_from_dict({})
    cv = ExpandingWindowSplit(n_splits=3, min_train_years=5, group_column=GROUP_COLUMN)
    names = ("ridge", "tobit")
    results = compare_models({n: make_model(n, config) for n in names}, X, y, cv)
    folds = [X.iloc[train] for train, _ in cv.split(X)]
    ridge, tobit = (results[n].per_fold["rmsle"].to_numpy() for n in names)
    has_censored = np.array([fold[CENSORED].any() for fold in folds])
    assert has_censored[-1] and not has_censored[0]
    np.testing.assert_allclose(tobit[~has_censored], ridge[~has_censored], rtol=1e-6)
    assert (tobit[has_censored] != ridge[has_censored]).all()

    weighted = make_model("tobit", config, half_life=4.0).fit(X, np.log1p(y))
    inner = weighted.regressor_
    assert isinstance(inner, CensoredRegressor)
    assert inner.n_censored_ == X[CENSORED].sum()
    wrapped = with_target_transform(
        make_model("tobit", config), "log1p", retransform="smearing"
    ).fit(X, y)
    assert wrapped.smearing_factor_ > 0


def test_flags_are_required_while_fitting(dataset: Dataset) -> None:
    X, y = dataset.development()
    model = make_censored("tobit")
    with pytest.raises(ValueError, match="'censored' column"):
        model.fit(X.drop(columns=CENSORED), np.log1p(y))
    with pytest.raises(ValueError, match="'censored' column"):
        censoring_flags(np.ones((3, 1)))
    with pytest.raises(ValueError, match="booleans"):
        censoring_flags(pd.DataFrame({CENSORED: [True, None]}))
    with pytest.raises(ValueError, match="regressor"):
        CensoredRegressor().fit(X, y)
    with pytest.raises(ValueError, match="unknown model"):
        make_censored("heckit")
