import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor

from vgsales.config import load_config
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import prepare_dataset
from vgsales.evaluation.monotonicity import (
    CONSTRAINED,
    UNCONSTRAINED,
    VIOLATION_STATISTICS,
    compare_monotone,
    constrained_pair,
    monotone_parameter,
    monotone_table,
    prediction_paths,
    value_grid,
    violation_summary,
)
from vgsales.evaluation.reports import (
    MONOTONE_JSON,
    MONOTONE_MARKDOWN,
    write_monotone_report,
)
from vgsales.models.boosting import make_boosting
from vgsales.models.registry import make_model
from vgsales.models.weighting import RecencyWeightedRegressor


class SlopeOnX(RegressorMixin, BaseEstimator):
    """Least squares on ``x``, with the slope clipped at zero when constrained."""

    def __init__(self, monotone: Mapping[str, int] | None = None) -> None:
        self.monotone = monotone

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "SlopeOnX":
        x = X["x"].to_numpy(dtype=np.float64)
        slope = np.polyfit(x, y, 1)[0]
        if (self.monotone or {}).get("x") == 1:
            slope = max(slope, 0.0)
        self.slope_ = float(slope)
        self.intercept_ = float(np.mean(y) - slope * np.mean(x))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        shift = X["shift"].to_numpy(dtype=np.float64) if "shift" in X else 0.0
        return self.intercept_ + self.slope_ * X["x"].to_numpy() + shift


@pytest.fixture(scope="module")
def toy() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(4)
    years = np.repeat(np.arange(2000, 2012), 30)
    x = rng.uniform(0.0, 10.0, years.size)
    X = pd.DataFrame(
        {"release_year": years, "x": x, "title_key": np.arange(years.size)}
    )
    # Sales fall with x, so the unconstrained slope is negative.
    y = np.expm1(3.0 - 0.2 * x + rng.normal(0.0, 0.1, years.size))
    return X, y


def test_value_grid_takes_distinct_quantiles() -> None:
    grid = value_grid([1.0, 2.0, np.nan, 3.0, 4.0, 5.0], n_points=5)
    np.testing.assert_allclose(grid, [1.0, 2.0, 3.0, 4.0, 5.0])
    assert value_grid([1.0, 1.0, 2.0], n_points=10).size <= 10
    with pytest.raises(ValueError, match="two distinct"):
        value_grid([3.0, 3.0, np.nan])
    with pytest.raises(ValueError, match="two distinct"):
        value_grid([np.nan])
    with pytest.raises(ValueError, match="n_points"):
        value_grid([1.0, 2.0], n_points=1)


def test_prediction_paths_vary_one_column(toy: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, y = toy
    model = SlopeOnX().fit(X, y)
    rows = X.iloc[:4].assign(shift=[0.0, 1.0, 2.0, 3.0])
    paths = prediction_paths(model, rows, "x", [0.0, 5.0, 10.0])
    assert paths.shape == (4, 3)
    np.testing.assert_allclose(paths[:, 1] - paths[:, 0], 5.0 * model.slope_)
    np.testing.assert_allclose(paths[:, 0], model.intercept_ + rows["shift"])
    fixed = prediction_paths(model, rows, "x", [0.0, 5.0], fixed={"shift": 0.0})
    np.testing.assert_allclose(fixed[:, 0], model.intercept_)
    wrapped = TransformedTargetRegressor(
        regressor=SlopeOnX(), func=np.log1p, inverse_func=np.expm1
    ).fit(X, y)
    on_log_scale = prediction_paths(wrapped, X.iloc[:2], "x", [0.0, 1.0])
    np.testing.assert_allclose(
        on_log_scale, prediction_paths(wrapped.regressor_, X.iloc[:2], "x", [0, 1])
    )
    with pytest.raises(ValueError, match="increasing"):
        prediction_paths(model, rows, "x", [1.0, 1.0])
    with pytest.raises(ValueError, match="no columns"):
        prediction_paths(model, rows, "z", [0.0, 1.0])


def test_violation_summary_by_hand() -> None:
    paths = np.array([[0.0, 0.1, 0.05, 0.2], [0.0, 0.1, 0.2, 0.3]])
    summary = violation_summary(paths)
    assert tuple(summary) == VIOLATION_STATISTICS
    assert summary["violating_rows"] == pytest.approx(0.5)
    assert summary["violating_steps"] == pytest.approx(1 / 6)
    assert summary["max_drop"] == pytest.approx(0.05)
    assert summary["mean_drop"] == pytest.approx(0.025)
    decreasing = violation_summary(-paths[1:], direction=-1)
    assert decreasing["violating_rows"] == 0.0
    assert violation_summary(paths, tolerance=0.1)["violating_rows"] == 0.0
    empty = violation_summary(np.empty((0, 3)))
    assert all(np.isnan(value) for value in empty.values())
    with pytest.raises(ValueError, match="direction"):
        violation_summary(paths, direction=0)
    with pytest.raises(ValueError, match="two-dimensional"):
        violation_summary(paths[0])


def test_monotone_parameter_is_found_in_nested_models() -> None:
    config = load_config()
    # Built without the registry, which needs the boosting libraries.
    assert monotone_parameter(make_boosting("lightgbm")) == "monotone"
    wrapped = RecencyWeightedRegressor(make_boosting("xgboost"), half_life=4)
    assert monotone_parameter(wrapped) == "regressor__monotone"
    with pytest.raises(TypeError, match="no monotone constraints"):
        monotone_parameter(make_model("ridge", config))
    pair = constrained_pair(SlopeOnX(monotone={"x": -1}), {"x": 1})
    assert pair[UNCONSTRAINED].monotone is None
    assert pair[CONSTRAINED].monotone == {"x": 1}
    with pytest.raises(ValueError, match="at least one column"):
        constrained_pair(SlopeOnX(), {})


def test_compare_monotone_pairs_scores_and_violations(
    toy: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, y = toy
    cv = ExpandingWindowSplit(n_splits=3, min_train_years=5)
    comparison = compare_monotone(SlopeOnX(), {"x": 1}, X, y, cv, column="x", n_grid=8)
    assert (comparison.column, comparison.direction) == ("x", 1)
    assert list(comparison.results) == [UNCONSTRAINED, CONSTRAINED]
    folds = [r.per_fold["val_start"].to_list() for r in comparison.results.values()]
    assert folds[0] == folds[1]
    violations = comparison.violations
    assert len(violations) == 6
    assert set(violations["n_grid"]) == {8}
    by_variant = violations.groupby("variant")["violating_rows"].mean()
    assert by_variant[UNCONSTRAINED] == 1.0
    assert by_variant[CONSTRAINED] == 0.0

    table = comparison.table("rmsle")
    assert list(table.index) == [UNCONSTRAINED, CONSTRAINED]
    assert np.isnan(table.loc[UNCONSTRAINED, "delta_mean"])
    unconstrained = comparison.results[UNCONSTRAINED].per_fold["rmsle"]
    constrained = comparison.results[CONSTRAINED].per_fold["rmsle"]
    assert table.loc[CONSTRAINED, "delta_mean"] == pytest.approx(
        (constrained - unconstrained).mean()
    )
    # A wrong constraint costs accuracy on every fold.
    assert table.loc[CONSTRAINED, "n_better"] == 0
    assert table.loc[CONSTRAINED, "n_folds"] == 3
    assert 0.0 < table.loc[CONSTRAINED, "p_value"] <= 1.0
    assert table.loc[UNCONSTRAINED, "max_drop"] > 0.0
    with pytest.raises(ValueError, match="not computed"):
        comparison.table("mase")
    with pytest.raises(ValueError, match="not among the constraints"):
        compare_monotone(SlopeOnX(), {"x": 1}, X, y, cv, column="shift")


def test_monotone_report(toy: tuple[pd.DataFrame, np.ndarray], tmp_path: Path) -> None:
    X, y = toy
    cv = ExpandingWindowSplit(n_splits=3, min_train_years=5)
    comparison = compare_monotone(SlopeOnX(), {"x": 1}, X, y, cv, column="x")
    comparisons = {"slope": comparison, "other": comparison}
    stacked = monotone_table(comparisons, "rmsle")
    assert stacked.index.names == ["model", "variant"]
    assert len(stacked) == 4
    with pytest.raises(ValueError, match="must not be empty"):
        monotone_table({}, "rmsle")
    metadata = {"source": "synthetic", "version": "0.0.0"}
    json_path, md_path = write_monotone_report(
        {"slope": comparison},
        "rmsle",
        20,
        tmp_path,
        fixed={"shift": 0},
        metadata=metadata,
    )
    assert (json_path.name, md_path.name) == (MONOTONE_JSON, MONOTONE_MARKDOWN)
    record = json.loads(json_path.read_text(encoding="utf-8"))
    assert record["constraints"] == {"x": 1}
    assert record["fixed"] == {"shift": 0}
    table = record["models"]["slope"]["table"]
    assert table[UNCONSTRAINED]["violating_rows"] == 1.0
    assert table[UNCONSTRAINED]["delta_mean"] is None
    assert len(record["models"]["slope"]["fold_scores"][CONSTRAINED]) == 3
    markdown = md_path.read_text(encoding="utf-8")
    for text in (
        "# Monotone constraints",
        "constraints x non-decreasing",
        "quantiles of the training values of x, with shift at 0",
        "smallest attainable p-value is 0.2500",
        "| slope | constrained |",
        "0 of 3",
        "The data are synthetic",
    ):
        assert text in markdown


def test_constrained_boosting_has_no_violations() -> None:
    pytest.importorskip("lightgbm")
    config = load_config()
    dataset = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=900), seed=6), config
    )
    X, y = dataset.development()
    model = make_model("lightgbm", config, n_estimators=80, early_stopping_rounds=10)
    comparison = compare_monotone(
        model,
        {"critic_score": 1},
        X,
        y,
        ExpandingWindowSplit(n_splits=2, min_train_years=8),
        column="critic_score",
        fixed={"critic_missing": 0},
        n_grid=10,
    )
    table = comparison.table("rmsle")
    assert table.loc[CONSTRAINED, "violating_rows"] == 0.0
    assert table.loc[CONSTRAINED, "max_drop"] == 0.0
