from itertools import pairwise

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from vgsales.data.splits import ExpandingWindowSplit
from vgsales.evaluation.cv import compare_models
from vgsales.evaluation.interval_cv import compare_intervals
from vgsales.evaluation.metrics import ROW_LOSS_METRICS, row_losses
from vgsales.evaluation.model_set import (
    MODEL_SET_COLUMNS,
    interval_losses,
    model_confidence_set,
    point_losses,
)
from vgsales.models.conformal import SplitConformalRegressor


def losses(means: dict[str, float], n: int, seed: int) -> pd.DataFrame:
    """Row losses with a common component, so that models are correlated."""
    rng = np.random.default_rng(seed)
    shared = rng.exponential(1.0, n)
    return pd.DataFrame(
        {name: shared + mean + rng.normal(0.0, 0.5, n) for name, mean in means.items()}
    )


def test_clearly_worse_models_are_eliminated_in_order() -> None:
    frame = losses({"a": 1.0, "b": 3.0, "c": 2.0}, 400, seed=1)
    result = model_confidence_set(frame, np.arange(400), n_resamples=500)
    table = result.table
    assert tuple(table.columns) == MODEL_SET_COLUMNS
    assert list(table.index) == ["a", "c", "b"]
    assert table["step"].to_dict() == {"b": 1, "c": 2, "a": 3}
    assert result.members == ("a",)
    assert table.loc["a", "p_value"] == 1.0
    assert np.isnan(table.loc["a", "statistic"])
    assert (table.loc[["b", "c"], "p_value"] == 0.0).all()
    np.testing.assert_allclose(table["mean_loss"], frame.mean()[table.index])
    assert table.loc["a", "relative_loss"] == 1.0
    assert (result.n_rows, result.n_groups, result.n_resamples) == (400, 400, 500)


def test_two_equal_models_stay_and_the_third_goes() -> None:
    frame = losses({"a": 1.0, "c": 2.0}, 300, seed=2)
    frame.insert(1, "copy", frame["a"])
    result = model_confidence_set(frame, np.arange(300), n_resamples=400)
    assert set(result.members) == {"a", "copy"}
    assert (result.table.loc[["a", "copy"], "p_value"] == 1.0).all()
    assert result.table.loc["c", "step"] == 1


def test_a_constant_difference_is_certain() -> None:
    base = np.random.default_rng(0).exponential(1.0, 50)
    result = model_confidence_set(
        {"worse": base + 0.01, "better": base}, np.arange(50), n_resamples=50
    )
    assert result.members == ("better",)
    assert np.isinf(result.table.loc["worse", "statistic"])


def test_p_values_do_not_decrease_along_the_elimination() -> None:
    means = {f"m{k}": 1.0 + 0.03 * k for k in range(6)}
    result = model_confidence_set(
        losses(means, 300, seed=3), np.arange(300), n_resamples=500
    )
    ordered = result.table.sort_values("step")
    assert ordered["p_value"].is_monotonic_increasing
    steps = ordered["step_p_value"].fillna(1.0)
    np.testing.assert_allclose(ordered["p_value"], np.maximum.accumulate(steps))
    assert (ordered["in_set"] == (ordered["p_value"] >= result.alpha)).all()


def test_the_set_grows_with_the_confidence_level() -> None:
    frame = losses({f"m{k}": 1.0 + 0.04 * k for k in range(6)}, 300, seed=4)
    sets = [
        set(model_confidence_set(frame, np.arange(300), alpha=a).members)
        for a in (0.5, 0.25, 0.1, 0.01)
    ]
    for smaller, larger in pairwise(sets):
        assert smaller <= larger
    assert len(sets[0]) < len(sets[-1])


def test_repeating_the_rows_of_a_title_adds_no_evidence() -> None:
    frame = losses({"a": 1.0, "b": 1.05, "c": 1.1}, 120, seed=5)
    once = model_confidence_set(frame, np.arange(120), n_resamples=300)
    repeated = pd.concat([frame] * 4, ignore_index=True)
    groups = np.tile(np.arange(120), 4)
    grouped = model_confidence_set(repeated, groups, n_resamples=300)
    np.testing.assert_allclose(grouped.table["p_value"], once.table["p_value"])
    naive = model_confidence_set(repeated, np.arange(480), n_resamples=300)
    assert naive.table.loc["c", "p_value"] < once.table.loc["c", "p_value"]


def test_the_set_keeps_equally_good_models_at_its_level() -> None:
    kept = 0
    for seed in range(120):
        frame = losses({"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0}, 150, seed=seed)
        result = model_confidence_set(
            frame, np.arange(150), alpha=0.1, n_resamples=200, seed=seed
        )
        kept += len(result.members) == 4
    # All four models are best, so the set should hold them in 90% of samples.
    assert 0.80 <= kept / 120 <= 0.98


@pytest.mark.parametrize(
    ("frame", "groups", "options", "message"),
    [
        ({"a": [1.0, 2.0]}, [0, 1], {}, "at least two models"),
        ({"a": [1.0, 2.0], "b": [1.0, np.nan]}, [0, 1], {}, "finite"),
        ({"a": [1.0, 2.0], "b": [1.0, 2.0]}, [0, 0], {}, "two title groups"),
        ({"a": [1.0, 2.0], "b": [1.0, 2.0]}, [0], {}, "align"),
        ({"a": [1.0, 2.0], "b": [1.0, 2.0]}, [0, 1], {"alpha": 1.0}, "alpha"),
        ({"a": [1.0, 2.0], "b": [1.0, 2.0]}, [0, 1], {"n_resamples": 1}, "resamples"),
    ],
)
def test_invalid_inputs_are_rejected(frame, groups, options, message) -> None:
    with pytest.raises(ValueError, match=message):
        model_confidence_set(frame, groups, **options)


@pytest.fixture(scope="module")
def panel() -> tuple[pd.DataFrame, np.ndarray, ExpandingWindowSplit]:
    rng = np.random.default_rng(0)
    years = np.repeat(np.arange(2005, 2017), 30)
    X = pd.DataFrame({"release_year": years}, index=np.arange(years.size) + 1000)
    y = np.expm1(rng.gamma(2.0, 0.2, years.size))
    return X, y, ExpandingWindowSplit(n_splits=3, min_train_years=5)


def test_point_losses_average_to_the_pooled_metrics(panel) -> None:
    X, y, cv = panel
    results = compare_models(
        {"mean": DummyRegressor(), "median": DummyRegressor(strategy="median")},
        X,
        y,
        cv,
    )
    for metric in ROW_LOSS_METRICS:
        frame = point_losses(results, metric)
        assert list(frame.index) == list(results["mean"].predictions.index)
        power = 2 if metric in ("rmsle", "rmse") else 1
        for name, result in results.items():
            pooled = result.summary().loc["pooled", metric]
            assert frame[name].mean() == pytest.approx(pooled**power)


def test_interval_losses_average_to_the_pooled_score(panel) -> None:
    X, y, cv = panel
    models = {
        name: SplitConformalRegressor(DummyRegressor(strategy=name), alpha=0.1)
        for name in ("mean", "median")
    }
    results = compare_intervals(models, X, y, cv, alpha=0.1)
    frame = interval_losses(results)
    for name, result in results.items():
        assert frame[name].mean() == pytest.approx(
            result.pooled()["interval_score_log"]
        )


def test_row_losses_reject_metrics_that_are_not_means() -> None:
    with pytest.raises(ValueError, match="r2_log"):
        row_losses([1.0, 2.0], [1.0, 2.0], "r2_log")
    # Negative predictions are raised to zero, as for the metrics.
    assert row_losses([0.0], [-1.0], "mae")[0] == 0.0
