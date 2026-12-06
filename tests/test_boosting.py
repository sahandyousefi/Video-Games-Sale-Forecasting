from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from vgsales.config import load_config
from vgsales.data.cleaning import clean
from vgsales.data.schema import TARGET
from vgsales.data.splits import ExpandingWindowSplit, holdout_split
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.data.temporal import apply_release_scope
from vgsales.evaluation.cv import cross_validate
from vgsales.features.pipeline import make_preprocessor
from vgsales.features.prerelease import GROUP_COLUMN, build_prerelease_features
from vgsales.models.boosting import (
    BOOSTING_NAMES,
    CatBoostRegressor,
    LightGBMRegressor,
    TemporalBoostingRegressor,
    XGBoostRegressor,
    _require,
    check_monotone,
    chronological_order,
    make_boosting,
    monotone_vector,
)


class RecordingBooster:
    """Predicts the training mean and records what it was fitted on."""

    def __init__(self, n_estimators: int, best: int) -> None:
        self.n_estimators = n_estimators
        self.best = best
        self.calls: list[dict[str, Any]] = []

    def fit(
        self, X: np.ndarray, y: np.ndarray, eval_set: Any, sample_weight: Any = None
    ) -> None:
        self.calls.append({"n_train": len(X), "eval_set": eval_set})
        self.sample_weight_ = sample_weight
        self.mean_ = float(np.average(y, weights=sample_weight))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.mean_)

    def set_params(self, **params: Any) -> None:
        self.set_params_ = params


class RecordingRegressor(TemporalBoostingRegressor):
    best: int = 7

    def _make_preprocessor(self) -> Pipeline:
        return make_preprocessor(self.config)

    def _make_booster(self, n_estimators: int, early_stopping: bool) -> Any:
        self._booster_params({"n_estimators": n_estimators})
        return RecordingBooster(n_estimators, min(self.best, n_estimators))

    def _fit_booster(
        self, booster: Any, X: Any, y: Any, eval_set: Any, sample_weight: Any = None
    ) -> None:
        booster.fit(X, y, eval_set, sample_weight)

    def _best_n_estimators(self, booster: Any) -> int:
        return booster.best


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, np.ndarray]:
    raw = make_synthetic(SyntheticSpec(n_titles=800), seed=5)
    scoped, _ = apply_release_scope(clean(raw)[0], load_config().data)
    return build_prerelease_features(scoped), np.log1p(scoped[TARGET].to_numpy())


def test_inner_fold_holds_the_latest_years_with_purging(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    model = RecordingRegressor(validation_years=3, refit=False).fit(X, z)
    train_idx, val_idx = holdout_split(X["release_year"], 3, X[GROUP_COLUMN])
    last = int(X["release_year"].max())
    assert model.early_stopping_years_ == (last - 2, last)
    (call,) = model.booster_.calls
    assert call["n_train"] == train_idx.size
    X_val, z_val = call["eval_set"]
    assert len(X_val) == val_idx.size
    np.testing.assert_array_equal(z_val, z[val_idx])
    assert model.validation_rmse_ == pytest.approx(
        np.sqrt(np.mean((z_val - z[train_idx].mean()) ** 2))
    )


def test_refit_uses_all_rows_and_the_selected_rounds(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    model = RecordingRegressor(n_estimators=50).fit(X, z)
    assert model.n_estimators_ == 7
    assert model.booster_.n_estimators == 7
    (call,) = model.booster_.calls
    assert call == {"n_train": len(X), "eval_set": None}
    np.testing.assert_allclose(model.predict(X), z.mean())


def test_zero_validation_years_disables_early_stopping(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    model = RecordingRegressor(n_estimators=30, validation_years=0).fit(X, z)
    assert model.early_stopping_years_ is None
    assert np.isnan(model.validation_rmse_)
    assert model.n_estimators_ == 30
    assert model.booster_.calls[0]["eval_set"] is None


def test_too_few_years_falls_back_with_a_warning(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    last = X["release_year"].max()
    recent = (X["release_year"] >= last - 1).to_numpy()
    with pytest.warns(UserWarning, match="early stopping is skipped"):
        model = RecordingRegressor(validation_years=2).fit(X[recent], z[recent])
    assert model.early_stopping_years_ is None


def test_sample_weights_are_subset_and_rescaled_for_each_fit(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    weights = np.linspace(1.0, 5.0, len(X))
    model = RecordingRegressor(validation_years=3, refit=False)
    model.fit(X, z, sample_weight=weights)
    train_idx, _ = holdout_split(X["release_year"], 3, X[GROUP_COLUMN])
    inner = model.booster_.sample_weight_
    assert inner.mean() == pytest.approx(1.0)
    np.testing.assert_allclose(inner, weights[train_idx] / weights[train_idx].mean())

    refitted = RecordingRegressor(validation_years=3).fit(X, z, sample_weight=weights)
    np.testing.assert_allclose(refitted.booster_.sample_weight_, weights / 3.0)
    np.testing.assert_allclose(refitted.predict(X), np.average(z, weights=weights))
    unweighted = RecordingRegressor().fit(X, z)
    assert unweighted.booster_.sample_weight_ is None


def test_invalid_sample_weights_are_rejected(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    with pytest.raises(ValueError, match="must hold"):
        RecordingRegressor().fit(X, z, sample_weight=np.ones(3))
    with pytest.raises(ValueError, match="non-negative"):
        RecordingRegressor().fit(X, z, sample_weight=-np.ones(len(X)))
    with pytest.raises(ValueError, match="positive sum"):
        RecordingRegressor(validation_years=0).fit(X, z, sample_weight=np.zeros(len(X)))


@pytest.mark.parametrize("name", BOOSTING_NAMES)
def test_libraries_take_rescaled_sample_weights(
    name: str, data: tuple[pd.DataFrame, np.ndarray]
) -> None:
    pytest.importorskip(name)
    X, z = data
    params = {"n_estimators": 60, "early_stopping_rounds": 10, "random_state": 2}
    plain = make_boosting(name, **params).fit(X, z)
    constant = make_boosting(name, **params).fit(
        X, z, sample_weight=np.full(len(X), 4.0)
    )
    np.testing.assert_allclose(constant.predict(X), plain.predict(X), rtol=1e-6)
    recent = np.where(X["release_year"] >= X["release_year"].max() - 3, 10.0, 0.1)
    weighted = make_boosting(name, **params).fit(X, z, sample_weight=recent)
    assert not np.allclose(weighted.predict(X), plain.predict(X))


def test_invalid_arguments_are_rejected(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    with pytest.raises(ValueError, match="must not set"):
        RecordingRegressor(params={"n_estimators": 5}).fit(X, z)
    with pytest.raises(ValueError, match="validation_years"):
        RecordingRegressor(validation_years=-1).fit(X, z)
    with pytest.raises(ValueError, match="learning_rate"):
        RecordingRegressor(learning_rate=0.0).fit(X, z)
    with pytest.raises(ValueError, match="release_year"):
        RecordingRegressor().fit(X.drop(columns="release_year"), z)
    with pytest.raises(ValueError, match="finite"):
        RecordingRegressor().fit(X, np.full(len(X), np.nan))


def test_leakage_columns_are_rejected(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    with pytest.raises(ValueError, match="na_sales"):
        RecordingRegressor().fit(X.assign(na_sales=0.0), z)


def test_factory_splits_wrapper_and_booster_arguments() -> None:
    model = make_boosting("xgboost", n_estimators=10, validation_years=1, max_depth=3)
    assert isinstance(model, XGBoostRegressor)
    assert (model.n_estimators, model.validation_years) == (10, 1)
    assert model.params == {"max_depth": 3}
    assert clone(model).get_params()["params"] == {"max_depth": 3}
    assert BOOSTING_NAMES == ("xgboost", "lightgbm", "catboost")
    assert isinstance(make_boosting("lightgbm"), LightGBMRegressor)
    assert isinstance(make_boosting("catboost"), CatBoostRegressor)
    with pytest.raises(ValueError, match="unknown boosting model"):
        make_boosting("adaboost")


def test_monotone_constraints_are_validated_and_mapped_to_model_columns(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    assert check_monotone(None) == {}
    assert check_monotone({"critic_score": 1, "n_platforms": -1}) == {
        "critic_score": 1,
        "n_platforms": -1,
    }
    for bad, error in (
        ({"critic_score": 2}, ValueError),
        ({"critic_score": True}, ValueError),
        ({"": 1}, TypeError),
        ([("critic_score", 1)], TypeError),
    ):
        with pytest.raises(error):
            check_monotone(bad)
    assert monotone_vector(["a", "b", "c"], {"c": 1, "a": -1}) == [-1, 0, 1]
    with pytest.raises(ValueError, match="not model inputs"):
        monotone_vector(["a"], {"publisher": 1})

    X, z = data
    model = RecordingRegressor(monotone={"critic_score": 1}).fit(X, z)
    names = list(model.preprocessor_.get_feature_names_out())
    expected = [int(name == "critic_score") for name in names]
    assert model.monotone_constraints_ == expected
    assert model.booster_.set_params_ == {"monotone_constraints": expected}
    assert RecordingRegressor().fit(X, z).monotone_constraints_ is None
    assert clone(model).get_params()["monotone"] == {"critic_score": 1}
    with pytest.raises(ValueError, match="not model inputs"):
        RecordingRegressor(monotone={"title": 1}).fit(X, z)
    with pytest.raises(ValueError, match="must not set"):
        RecordingRegressor(params={"monotone_constraints": [1]}).fit(X, z)
    factory = make_boosting("lightgbm", monotone={"critic_score": 1}, num_leaves=7)
    assert factory.monotone == {"critic_score": 1}
    assert factory.params == {"num_leaves": 7}


@pytest.mark.parametrize("name", BOOSTING_NAMES)
def test_libraries_fit_monotone_constraints(
    name: str, data: tuple[pd.DataFrame, np.ndarray]
) -> None:
    pytest.importorskip(name)
    X, z = data
    params = {"n_estimators": 80, "early_stopping_rounds": 10, "random_state": 2}
    model = make_boosting(name, monotone={"critic_score": 1}, **params).fit(X, z)
    assert model.monotone_constraints_.count(1) == 1
    rows = X.iloc[:40].assign(critic_missing=0)
    grid = np.linspace(1.0, 10.0, 12)
    paths = np.column_stack(
        [model.predict(rows.assign(critic_score=score)) for score in grid]
    )
    assert (np.diff(paths, axis=1) >= -1e-9).all()
    decreasing = make_boosting(name, monotone={"critic_score": -1}, **params)
    decreasing.fit(X, z)
    paths = np.column_stack(
        [decreasing.predict(rows.assign(critic_score=score)) for score in grid]
    )
    assert (np.diff(paths, axis=1) <= 1e-9).all()


def test_chronological_order_sorts_by_year_then_month_stably() -> None:
    X = pd.DataFrame(
        {
            "release_year": [2001, 2000, 2001, 2000, 2001],
            "release_month": [3, 11, 1, 11, 3],
        }
    )
    np.testing.assert_array_equal(chronological_order(X), [1, 3, 2, 0, 4])
    np.testing.assert_array_equal(
        chronological_order(X[["release_year"]]), [1, 3, 0, 2, 4]
    )
    with pytest.raises(ValueError, match="release_year"):
        chronological_order(X[["release_month"]])


def test_missing_library_names_the_extra() -> None:
    with pytest.raises(ImportError, match=r"vgsales\[gbm\]"):
        _require("vgsales_missing_module")


def test_xgboost_stops_on_the_inner_fold(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    pytest.importorskip("xgboost")
    X, z = data
    model = make_boosting(
        "xgboost",
        n_estimators=400,
        learning_rate=0.3,
        early_stopping_rounds=10,
        refit=False,
    ).fit(X, z)
    curve = model.booster_.evals_result()["validation_0"]["rmse"]
    assert model.n_estimators_ < 400
    assert model.n_estimators_ == int(np.argmin(curve)) + 1
    assert model.validation_rmse_ == pytest.approx(min(curve), rel=1e-5)


def test_xgboost_refit_is_deterministic(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    pytest.importorskip("xgboost")
    X, z = data
    params = {"n_estimators": 200, "learning_rate": 0.2, "early_stopping_rounds": 10}
    first = make_boosting("xgboost", random_state=3, **params).fit(X, z)
    second = make_boosting("xgboost", random_state=3, **params).fit(X, z)
    assert first.booster_.get_booster().num_boosted_rounds() == first.n_estimators_
    np.testing.assert_array_equal(first.predict(X), second.predict(X))


def test_xgboost_under_cross_validation(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    pytest.importorskip("xgboost")
    X, z = data
    model = make_boosting(
        "xgboost", n_estimators=100, learning_rate=0.2, early_stopping_rounds=10
    )
    cv = ExpandingWindowSplit(n_splits=3, min_train_years=5, group_column=GROUP_COLUMN)
    result = cross_validate(model, X, np.expm1(z), cv)
    assert np.isfinite(result.per_fold["rmsle"]).all()
    assert len(result.predictions) == sum(f.val_idx.size for f in cv.folds(X))


def _split_kinds(model: LightGBMRegressor) -> set[tuple[int, str]]:
    def walk(node: dict[str, Any]) -> None:
        if "split_index" in node:
            kinds.add((node["split_feature"], node["decision_type"]))
            walk(node["left_child"])
            walk(node["right_child"])

    kinds: set[tuple[int, str]] = set()
    for tree in model.booster_.booster_.dump_model()["tree_info"]:
        walk(tree["tree_structure"])
    return kinds


def test_lightgbm_splits_console_and_genre_natively(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    pytest.importorskip("lightgbm")
    X, z = data
    model = make_boosting(
        "lightgbm",
        n_estimators=200,
        learning_rate=0.1,
        early_stopping_rounds=20,
        refit=False,
        min_child_samples=5,
        min_data_per_group=5,
    ).fit(X, z)
    curve = model.booster_.evals_result_["valid_0"]["rmse"]
    assert model.n_estimators_ == int(np.argmin(curve)) + 1
    assert model.validation_rmse_ == pytest.approx(min(curve), rel=1e-6)
    kinds = _split_kinds(model)
    # Columns 0 and 1 hold the console and genre codes.
    assert {feature for feature, kind in kinds if kind == "=="} <= {0, 1}
    assert any(kind == "==" for _, kind in kinds)


def test_lightgbm_handles_unseen_categories_and_missing_values(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    pytest.importorskip("lightgbm")
    X, z = data
    params = {"n_estimators": 100, "early_stopping_rounds": 10, "random_state": 1}
    model = make_boosting("lightgbm", **params).fit(X, z)
    again = make_boosting("lightgbm", **params).fit(X, z)
    assert model.booster_.n_estimators == model.n_estimators_
    np.testing.assert_array_equal(model.predict(X), again.predict(X))
    query = X.head(5).assign(console="unreleased console", critic_score=np.nan)
    assert np.isfinite(model.predict(query)).all()


def test_catboost_uses_release_order_for_ordered_statistics(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    pytest.importorskip("catboost")
    X, z = data
    model = make_boosting(
        "catboost",
        n_estimators=300,
        learning_rate=0.1,
        early_stopping_rounds=20,
        refit=False,
    ).fit(X, z)
    params = model.booster_.get_params()
    assert params["has_time"] is True
    assert params["cat_features"] == [
        "console",
        "genre",
        "publisher",
        "developer",
        "franchise_key",
    ]
    curve = model.booster_.get_evals_result()["validation"]["RMSE"]
    assert model.n_estimators_ == int(np.argmin(curve)) + 1
    assert model.booster_.tree_count_ == model.n_estimators_
    assert model.validation_rmse_ == pytest.approx(min(curve), rel=1e-6)


def test_catboost_refit_is_deterministic_and_handles_new_categories(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    pytest.importorskip("catboost")
    X, z = data
    params = {"n_estimators": 100, "early_stopping_rounds": 10, "random_state": 1}
    model = make_boosting("catboost", **params).fit(X, z)
    again = make_boosting("catboost", **params).fit(X, z)
    assert model.booster_.tree_count_ == model.n_estimators_
    np.testing.assert_array_equal(model.predict(X), again.predict(X))
    query = X.head(5).assign(
        console="unreleased console", publisher=None, critic_score=np.nan
    )
    assert np.isfinite(model.predict(query)).all()


def test_catboost_requires_the_release_year_feature(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    pytest.importorskip("catboost")
    X, z = data
    config = load_config().features
    numeric = tuple(c for c in config.numeric if c != "release_year")
    model = make_boosting(
        "catboost",
        config=replace(config, numeric=numeric),
        validation_years=0,
        n_estimators=5,
    )
    with pytest.raises(ValueError, match="ordered in time"):
        model.fit(X, z)
