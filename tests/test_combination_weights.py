import json

import numpy as np
import pandas as pd
import pytest

from vgsales.config import load_config
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import prepare_dataset
from vgsales.evaluation.combination import (
    WEIGHT_COLUMNS,
    WeightRecorder,
    combination_rows,
    weight_matrix,
)
from vgsales.evaluation.cv import compare_models
from vgsales.evaluation.reports import cv_markdown, cv_record, to_jsonable
from vgsales.evaluation.retransform import compare_with_smearing
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.combination import COMBINED, CombinedRegressor
from vgsales.models.registry import make_model
from vgsales.models.target import with_target_transform

COMPONENTS = ("group_median", "ridge")


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, np.ndarray]:
    raw = make_synthetic(SyntheticSpec(n_titles=600), seed=5)
    X, y = prepare_dataset(raw, load_config()).development()
    return X, np.asarray(y, dtype=float)


def _combination(method: str, **params: object) -> CombinedRegressor:
    config = load_config()
    estimators = [(name, make_model(name, config)) for name in COMPONENTS]
    return CombinedRegressor(estimators, method=method, **params)


def _splitter() -> ExpandingWindowSplit:
    return ExpandingWindowSplit(
        n_splits=3, min_train_years=10, group_column=GROUP_COLUMN
    )


def test_rows_hold_the_weights_and_inner_scores_of_a_stacked_fit(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, y = data
    model = with_target_transform(_combination("stacked", inner_folds=2), "log1p")
    model.fit(X, y)
    rows = pd.DataFrame(combination_rows("stacked", 4, model))
    assert tuple(rows.columns) == WEIGHT_COLUMNS
    assert rows["component"].tolist() == [*COMPONENTS, COMBINED]
    assert (rows["model"] == "stacked").all()
    assert (rows["fold"] == 4).all()
    last = int(X["release_year"].max())
    assert (rows["inner_years"] == f"{last - 1}-{last}").all()
    weights = rows["weight"].iloc[:-1]
    assert weights.sum() == pytest.approx(1.0)
    assert np.isnan(rows["weight"].iloc[-1])
    scores = model.regressor_.inner_scores_
    np.testing.assert_allclose(rows["inner_rmse"], scores[rows["component"]])
    # The fitted weights minimise the inner squared error over the simplex.
    assert rows["inner_rmse"].iloc[-1] <= rows["inner_rmse"].iloc[:-1].min() + 1e-9


def test_only_stacked_combinations_produce_rows(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, y = data
    z = np.log1p(y)
    assert combination_rows("mean", 0, _combination("mean").fit(X, z)) == []
    ridge = make_model("ridge", load_config()).fit(X, z)
    assert combination_rows("ridge", 0, ridge) == []


def test_equal_weight_fallback_has_no_inner_scores(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, y = data
    recent = (X["release_year"] >= X["release_year"].max() - 2).to_numpy()
    model = _combination("stacked", min_train_years=5)
    with pytest.warns(UserWarning, match="equal weights"):
        model.fit(X[recent], np.log1p(y[recent]))
    rows = pd.DataFrame(combination_rows("stacked", 0, model))
    assert (rows["inner_years"] == "").all()
    assert rows["weight"].iloc[:-1].tolist() == [0.5, 0.5]
    assert rows["inner_rmse"].isna().all()


def test_recorder_collects_weights_on_the_comparison_folds(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, y = data
    recorder = WeightRecorder()
    models = {
        "ridge": make_model("ridge", load_config()),
        "mean": _combination("mean"),
        "stacked": _combination("stacked"),
    }
    results = compare_models(models, X, y, _splitter(), on_fold=recorder)
    table = recorder.table()
    assert set(table["model"]) == {"stacked"}
    matrix = weight_matrix(table, "stacked")
    assert matrix.index.tolist() == results["stacked"].per_fold["fold"].tolist()
    assert list(matrix.columns) == [
        "inner_years",
        *COMPONENTS,
        *(f"rmse {name}" for name in (*COMPONENTS, COMBINED)),
    ]
    np.testing.assert_allclose(matrix.loc[:, list(COMPONENTS)].sum(axis=1), 1.0)
    # The inner years end where the training window of each fold ends.
    train_end = results["stacked"].per_fold["train_end"].astype(int).tolist()
    assert [int(y.split("-")[1]) for y in matrix["inner_years"]] == train_end
    with pytest.raises(ValueError, match="no stacked weights"):
        weight_matrix(table, "ridge")
    assert WeightRecorder().table().columns.tolist() == list(WEIGHT_COLUMNS)


def test_recorder_sees_one_fit_per_fold_under_smearing(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, y = data
    recorder = WeightRecorder()
    models = {"stacked": _combination("stacked")}
    results = compare_with_smearing(models, X, y, _splitter(), on_fold=recorder)
    assert set(results) == {"stacked", "stacked+smearing"}
    table = recorder.table()
    assert table["fold"].tolist() == np.repeat([0, 1, 2], len(COMPONENTS) + 1).tolist()


def test_reports_carry_the_weights(data: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, y = data
    recorder = WeightRecorder()
    models = {"ridge": make_model("ridge", load_config())}
    models["stacked"] = _combination("stacked")
    results = compare_models(models, X, y, _splitter(), on_fold=recorder)
    weights = recorder.table()
    text = cv_markdown(results, {"source": "synthetic"}, weights)
    assert "## Stacked combination weights" in text
    assert "### stacked" in text
    assert "| fold | inner_years | group_median | ridge |" in text
    assert "## Stacked combination weights" not in cv_markdown(results)
    record = cv_record(results, None, weights)
    assert len(record["combination_weights"]) == len(weights)
    json.dumps(to_jsonable(record), allow_nan=False)
    assert "combination_weights" not in cv_record(results)
