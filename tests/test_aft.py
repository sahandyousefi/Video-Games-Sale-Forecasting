from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.base import clone

from vgsales.config import Config, config_from_dict
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.data.temporal import CENSORED
from vgsales.dataset import Dataset, prepare_dataset
from vgsales.evaluation.cv import compare_models
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.aft import AFTBooster, XGBoostAFTRegressor, make_aft
from vgsales.models.registry import make_model

pytest.importorskip("xgboost")

ROUNDS = {"n_estimators": 60, "early_stopping_rounds": 10}


@pytest.fixture(scope="module")
def config() -> Config:
    return config_from_dict(
        {"data": {"censoring_window_years": 5}, "split": {"holdout_years": 1}}
    )


@pytest.fixture(scope="module")
def dataset(config: Config) -> Dataset:
    """Dataset whose development rows hold censored releases."""
    return prepare_dataset(make_synthetic(SyntheticSpec(n_titles=900), seed=5), config)


@pytest.mark.parametrize("weighted", [False, True])
def test_without_censored_rows_it_is_xgboost(
    config: Config, dataset: Dataset, weighted: bool
) -> None:
    X, y = dataset.development()
    z = np.log1p(y)
    weights = None
    if weighted:
        weights = np.random.default_rng(0).uniform(0.5, 2.0, size=len(z))
    aft = make_model("xgboost_aft", config, **ROUNDS)
    aft.fit(X.assign(**{CENSORED: False}), z, sample_weight=weights)
    squared = make_model("xgboost", config, **ROUNDS).fit(X, z, sample_weight=weights)
    assert aft.n_estimators_ == squared.n_estimators_
    assert aft.validation_rmse_ == pytest.approx(squared.validation_rmse_, rel=1e-5)
    np.testing.assert_allclose(aft.predict(X), squared.predict(X), atol=1e-5)


def test_lower_bounds_raise_the_forecasts_of_recent_releases(
    config: Config, dataset: Dataset, tmp_path: Path
) -> None:
    X, y = dataset.development()
    z, recent = np.log1p(y), X[CENSORED].to_numpy()
    assert 0 < recent.sum() < len(X)
    aft = make_model("xgboost_aft", config, **ROUNDS).fit(X, z)
    squared = make_model("xgboost", config, **ROUNDS).fit(X, z)
    assert (aft.predict(X) - squared.predict(X))[recent].mean() > 0
    X_test, _ = dataset.holdout()
    predicted = aft.predict(X_test.drop(columns=CENSORED))
    joblib.dump(aft, tmp_path / "aft.joblib")
    restored = joblib.load(tmp_path / "aft.joblib")
    np.testing.assert_array_equal(restored.predict(X_test), predicted)
    with pytest.raises(ValueError, match="'censored' column"):
        clone(aft).fit(X.drop(columns=CENSORED), z)


def test_independent_censoring_is_corrected() -> None:
    rng = np.random.default_rng(1)
    X = rng.uniform(-1.0, 1.0, size=(4000, 2))
    location = 1.5 + np.where(X[:, 0] > 0, 0.6, -0.6)
    z = location + 0.3 * rng.normal(size=len(X))
    points = rng.normal(1.8, 0.8, size=len(X))
    censored = z > points
    assert 0.3 < censored.mean() < 0.5
    recorded = np.minimum(z, points)
    params = {
        "objective": "survival:aft",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 1.0,
        "base_score": 1.0,
        "max_depth": 2,
        "learning_rate": 0.1,
    }
    errors = []
    for upper in (np.where(censored, np.inf, recorded), recorded):
        booster = AFTBooster(params, n_estimators=100)
        booster.fit(X, np.column_stack([recorded, upper]))
        errors.append(float(np.mean(booster.predict(X) - location)))
    corrected, as_final = errors
    assert abs(corrected) < 0.05
    assert as_final < -0.1


def test_it_takes_the_options_of_the_boosting_models(
    config: Config, dataset: Dataset
) -> None:
    X, y = dataset.development()
    z = np.log1p(y)
    model = make_aft(validation_years=1, refit=False, max_depth=3, **ROUNDS)
    assert isinstance(model, XGBoostAFTRegressor)
    assert model.params == {"max_depth": 3}
    model.fit(X, z)
    assert model.booster_.best_iteration == model.n_estimators_ - 1
    with pytest.raises(ValueError, match="must not set"):
        make_aft(objective="reg:squarederror").fit(X, z)

    monotone = make_aft(monotone={"critic_score": 1}, **ROUNDS).fit(X, z)
    rows = X.iloc[:20].assign(critic_missing=0)
    paths = [
        monotone.predict(rows.assign(critic_score=score))
        for score in np.linspace(1.0, 10.0, 8)
    ]
    assert (np.diff(paths, axis=0) >= -1e-6).all()

    cv = ExpandingWindowSplit(n_splits=2, min_train_years=5, group_column=GROUP_COLUMN)
    weighted = make_model("xgboost_aft", config, half_life=4.0, **ROUNDS)
    results = compare_models({"aft": weighted}, X, y, cv)
    assert np.isfinite(results["aft"].per_fold["rmsle"]).all()


def test_a_scale_that_overflows_the_labels_is_rejected() -> None:
    X = np.repeat([0.0, 1.0], 10_000)[:, None]
    z = 100.0 * X[:, 0] + np.random.default_rng(0).normal(scale=1e-3, size=20_000)
    with pytest.raises(ValueError, match="too small for the range"):
        AFTBooster({}, n_estimators=1).fit(X, np.column_stack([z, z]))
