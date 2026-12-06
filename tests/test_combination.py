import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from vgsales.config import load_config
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import prepare_dataset
from vgsales.models.combination import (
    COMBINED,
    CombinedRegressor,
    simplex_weights,
)
from vgsales.models.registry import make_model


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, np.ndarray]:
    config = load_config()
    raw = make_synthetic(SyntheticSpec(n_titles=700, franchise_share=0.3), seed=11)
    X, y = prepare_dataset(raw, config).development()
    return X, np.log1p(np.asarray(y, dtype=float))


def _components() -> list[tuple[str, object]]:
    config = load_config()
    return [
        (name, make_model(name, config))
        for name in ("global_median", "group_median", "ridge")
    ]


def test_simplex_weights_recover_a_convex_combination() -> None:
    rng = np.random.default_rng(0)
    P = rng.normal(size=(400, 3))
    z = 0.7 * P[:, 0] + 0.3 * P[:, 1]
    np.testing.assert_allclose(simplex_weights(P, z), [0.7, 0.3, 0.0], atol=1e-6)


def test_simplex_weights_stay_on_the_simplex() -> None:
    rng = np.random.default_rng(1)
    P = rng.normal(size=(300, 2))
    weights = simplex_weights(P, 1.5 * P[:, 0] - 0.5 * P[:, 1])
    assert (weights >= 0).all()
    assert weights.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(weights, [1.0, 0.0], atol=1e-6)
    assert simplex_weights(P[:, :1], P[:, 0]).tolist() == [1.0]


@pytest.mark.parametrize(
    ("predictions", "target"),
    [
        (np.zeros((3, 2)), np.zeros(4)),
        (np.zeros(3), np.zeros(3)),
        (np.array([[0.0, np.nan]]), np.zeros(1)),
    ],
)
def test_simplex_weights_validate_input(
    predictions: np.ndarray, target: np.ndarray
) -> None:
    with pytest.raises(ValueError):
        simplex_weights(predictions, target)


def test_mean_combination_averages_the_components(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    model = CombinedRegressor(_components()).fit(X, z)
    np.testing.assert_allclose(model.weights_, np.full(3, 1 / 3))
    assert model.inner_scores_ is None and model.inner_years_ is None
    parts = model.component_predictions(X.head(20))
    assert list(parts.columns) == ["global_median", "group_median", "ridge"]
    np.testing.assert_allclose(model.predict(X.head(20)), parts.mean(axis=1))


def test_stacked_weights_come_from_the_latest_training_years(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    model = CombinedRegressor(_components(), method="stacked", inner_folds=3)
    model.fit(X, z)
    last = int(X["release_year"].max())
    assert model.inner_years_ == (last - 2, last - 1, last)
    weights = model.weight_table()
    assert (weights >= 0).all() and weights.sum() == pytest.approx(1.0)
    scores = model.inner_scores_
    assert list(scores.index) == [*weights.index, COMBINED]
    # Every vertex of the simplex is feasible, so the fitted weights do at
    # least as well as each component on the out-of-fold rows.
    assert scores[COMBINED] <= scores.drop(COMBINED).min() + 1e-9
    expected = model.component_predictions(X).to_numpy() @ weights.to_numpy()
    np.testing.assert_allclose(model.predict(X), expected)


def test_stacking_falls_back_to_equal_weights_on_short_histories(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    recent = (X["release_year"] >= X["release_year"].max() - 3).to_numpy()
    model = CombinedRegressor(_components(), method="stacked", min_train_years=5)
    with pytest.warns(UserWarning, match="equal weights"):
        model.fit(X[recent], z[recent])
    np.testing.assert_allclose(model.weights_, np.full(3, 1 / 3))
    assert model.inner_scores_ is None


def test_single_component_needs_no_inner_folds(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = CombinedRegressor(_components()[2:], method="stacked").fit(X, z)
    assert model.weights_.tolist() == [1.0]
    np.testing.assert_allclose(
        model.predict(X), model.estimators_[0].predict(X), rtol=1e-12
    )


def test_clone_keeps_the_components_unfitted(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    model = CombinedRegressor(_components(), method="stacked")
    copy = clone(model)
    assert copy.get_params()["method"] == "stacked"
    assert [name for name, _ in copy.estimators] == [
        "global_median",
        "group_median",
        "ridge",
    ]
    copy.fit(X, z)
    assert not hasattr(model, "estimators_")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"estimators": []},
        {"method": "median"},
        {"inner_folds": 0},
        {"min_train_years": True},
    ],
)
def test_invalid_parameters_are_rejected(
    data: tuple[pd.DataFrame, np.ndarray], kwargs: dict
) -> None:
    X, z = data
    params = {"estimators": _components(), **kwargs}
    with pytest.raises(ValueError):
        CombinedRegressor(**params).fit(X, z)
    duplicated = [("a", make_model("ridge", load_config()))] * 2
    with pytest.raises(ValueError, match="distinct"):
        CombinedRegressor(duplicated).fit(X, z)
