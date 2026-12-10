import math

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from vgsales.data.splits import ExpandingWindowSplit
from vgsales.evaluation.adaptive import (
    STEP_COLUMNS,
    SUMMARY_KEYS,
    ConformalStep,
    adaptive_conformal,
    adaptive_summary,
    adaptive_table,
    compare_adaptive,
    conformal_steps,
    method_name,
)
from vgsales.models.adaptive import (
    AdaptiveLevel,
    adaptive_quantile,
    long_run_bound,
    served_quantile,
    update_level,
)
from vgsales.models.conformal import conformal_quantile


class OnX(RegressorMixin, BaseEstimator):
    """Linear regression on the column ``x`` that records its training years."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnX":
        self.model_ = LinearRegression().fit(X[["x"]], y)
        self.years_ = (int(X["release_year"].min()), int(X["release_year"].max()))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[["x"]])


def make_steps(
    rng: np.random.Generator,
    n_steps: int,
    scale: float | np.ndarray,
    n_cal: int = 200,
    n_val: int = 200,
) -> list[ConformalStep]:
    scales = np.broadcast_to(np.asarray(scale, dtype=float), (n_steps,))
    steps = []
    for t in range(n_steps):
        residuals = np.abs(rng.normal(scale=scales[t], size=n_val))
        steps.append(
            ConformalStep(
                fold=t,
                val_years=(2000 + t, 2000 + t),
                calibration_years=(1998 + t, 1999 + t),
                n_train=500,
                scores=np.abs(rng.normal(size=n_cal)),
                residuals=residuals,
                index=pd.RangeIndex(t * n_val, (t + 1) * n_val),
                y_true=np.expm1(residuals),
                center=np.zeros(n_val),
            )
        )
    return steps


def test_adaptive_quantile_matches_split_conformal_inside_the_unit_interval() -> None:
    scores = np.random.default_rng(0).exponential(size=57)
    for level in (0.05, 0.1, 0.2, 0.5, 0.9):
        assert adaptive_quantile(scores, level) == conformal_quantile(scores, level)


def test_adaptive_quantile_at_the_boundaries() -> None:
    scores = np.arange(1.0, 20.0)
    assert adaptive_quantile(scores, 0.0) == math.inf
    assert adaptive_quantile(scores, -0.3) == math.inf
    # 19 scores: level 0.04 asks for rank 20 > 19.
    assert adaptive_quantile(scores, 0.04) == math.inf
    assert adaptive_quantile(scores, 0.05) == 19.0
    assert adaptive_quantile(scores, 0.97) == 1.0
    assert adaptive_quantile(scores, 1.0) == -math.inf
    assert adaptive_quantile(scores, 1.4) == -math.inf
    with pytest.raises(ValueError, match="finite"):
        adaptive_quantile(scores, math.nan)
    with pytest.raises(ValueError, match="non-empty"):
        adaptive_quantile([], 0.1)


def test_served_quantile_clips_the_rank_to_the_scores() -> None:
    scores = np.arange(1.0, 20.0)
    for level in (0.05, 0.1, 0.5, 0.97):
        assert served_quantile(scores, level) == (
            adaptive_quantile(scores, level),
            False,
        )
    for level in (0.04, 0.0, -0.3):
        assert served_quantile(scores, level) == (19.0, True)
    for level in (1.0, 1.4):
        assert served_quantile(scores, level) == (1.0, True)
    with pytest.raises(ValueError, match="finite"):
        served_quantile(scores, math.inf)


def test_update_level_and_bound() -> None:
    assert update_level(0.1, 0.1, 0.3, 0.5) == pytest.approx(0.0)
    assert update_level(0.1, 0.1, 0.0, 0.5) == pytest.approx(0.15)
    assert update_level(0.1, 0.1, 0.7, 0.0) == 0.1
    assert long_run_bound(0.1, 0.5, 10) == pytest.approx((0.9 + 0.5) / 5.0)
    assert long_run_bound(0.1, 0.0, 10) == math.inf
    with pytest.raises(ValueError, match="gamma"):
        update_level(0.1, 0.1, 0.2, -0.1)
    with pytest.raises(ValueError, match="miscoverage"):
        update_level(0.1, 0.1, 1.2, 0.1)
    with pytest.raises(ValueError, match="alpha"):
        update_level(0.1, 1.0, 0.2, 0.1)
    with pytest.raises(ValueError, match="n_steps"):
        long_run_bound(0.1, 0.5, 0)


def test_adaptive_level_tracks_history() -> None:
    tracker = AdaptiveLevel(alpha=0.1, gamma=0.5)
    assert tracker.level == 0.1
    with pytest.raises(ValueError, match="no step"):
        tracker.bound()
    assert tracker.update(0.3) == pytest.approx(0.0)
    assert tracker.update(0.0) == pytest.approx(0.05)
    assert tracker.history == pytest.approx([0.1, 0.0])
    assert tracker.miscoverage == [0.3, 0.0]
    assert tracker.bound() == pytest.approx(1.4 / 1.0)
    assert tracker.quantile(np.arange(1.0, 20.0)) == 19.0
    with pytest.raises(ValueError, match="initial"):
        AdaptiveLevel(alpha=0.1, gamma=0.5, initial=1.5)


def test_zero_step_size_reproduces_split_conformal() -> None:
    steps = make_steps(np.random.default_rng(1), 6, 1.3)
    result = adaptive_conformal(steps, alpha=0.1, gamma=0.0)
    expected = [conformal_quantile(step.scores, 0.1) for step in steps]
    assert result.per_step["quantile"].tolist() == expected
    assert (result.per_step["level"] == 0.1).all()
    assert result.summary()["bound"] == math.inf


def test_adaptive_level_corrects_a_persistent_shift() -> None:
    # Validation residuals are 1.5 times wider than the calibration scores in
    # every year, so split conformal intervals undercover throughout.
    steps = make_steps(np.random.default_rng(2), 30, 1.5)
    results = compare_adaptive(steps, alpha=0.1, gammas=[0.5])
    split = results["split"].summary()
    adaptive = results["aci_0.5"].summary()
    assert split["mean_coverage"] < 0.8
    assert adaptive["deviation"] <= adaptive["bound"]
    assert adaptive["deviation"] < split["deviation"] / 3
    assert adaptive["mean_width_log"] > split["mean_width_log"]


@pytest.mark.parametrize("gamma", [0.05, 0.2, 1.0, 3.0])
def test_long_run_bound_holds_under_changing_shifts(gamma: float) -> None:
    rng = np.random.default_rng(3)
    scales = np.where(np.arange(25) % 7 < 3, 0.4, 2.5)
    steps = make_steps(rng, 25, scales, n_cal=40, n_val=30)
    result = adaptive_conformal(steps, alpha=0.1, gamma=gamma)
    summary = result.summary()
    assert summary["deviation"] <= summary["bound"] + 1e-12
    levels = result.per_step["level"]
    assert levels.min() >= -gamma - 1e-12
    assert levels.max() <= 1.0 + gamma + 1e-12


def test_unbounded_and_empty_blocks_are_flagged() -> None:
    steps = make_steps(np.random.default_rng(4), 3, 1.0, n_cal=20, n_val=10)
    unbounded = adaptive_conformal(steps, alpha=0.1, gamma=0.5, initial=0.0)
    first = unbounded.per_step.iloc[0]
    assert first["unbounded"] and first["coverage"] == 1.0
    assert first["width_log"] == math.inf
    empty = adaptive_conformal(steps, alpha=0.1, gamma=0.5, initial=1.0)
    first = empty.per_step.iloc[0]
    assert first["empty"] and first["coverage"] == 0.0
    assert first["width_log"] == 0.0
    expected = (2.0 / 0.1) * steps[0].residuals.mean()
    assert first["interval_score_log"] == pytest.approx(expected)


def test_result_tables() -> None:
    steps = make_steps(np.random.default_rng(5), 4, 1.0, n_cal=50, n_val=20)
    results = compare_adaptive(steps, alpha=0.2, gammas=[0.1, 0.4])
    assert list(results) == ["split", "aci_0.1", "aci_0.4"]
    table = adaptive_table(results)
    assert list(table.columns) == ["method", *STEP_COLUMNS]
    assert len(table) == 12
    summary = adaptive_summary(results)
    assert list(summary.columns) == list(SUMMARY_KEYS)
    assert summary.loc["aci_0.4", "gamma"] == 0.4
    result = results["aci_0.4"]
    assert len(result.predictions) == 80
    np.testing.assert_allclose(
        result.per_step["coverage"].to_numpy(),
        result.predictions.groupby("fold")["covered"].mean().to_numpy(),
    )
    assert result.per_step["next_level"].iloc[:-1].tolist() == pytest.approx(
        result.per_step["level"].iloc[1:].tolist()
    )
    assert method_name(0.0) == "split"
    with pytest.raises(ValueError, match="positive"):
        compare_adaptive(steps, alpha=0.2, gammas=[0.0])
    with pytest.raises(ValueError, match="duplicates"):
        compare_adaptive(steps, alpha=0.2, gammas=[0.1, 0.1])
    with pytest.raises(ValueError, match="at least one step"):
        adaptive_conformal([], alpha=0.1, gamma=0.1)


def test_conformal_steps_fit_on_earlier_years_only() -> None:
    rng = np.random.default_rng(6)
    n = 1500
    x = rng.normal(size=n)
    X = pd.DataFrame(
        {"x": x, "release_year": rng.integers(1990, 2010, size=n)},
        index=pd.RangeIndex(1000, 1000 + n),
    )
    y = np.expm1(1.0 + 0.5 * x + rng.normal(scale=0.3, size=n).clip(-0.9, None))
    y = np.clip(y, 0.0, None)
    cv = ExpandingWindowSplit(n_splits=4, min_train_years=8)
    steps = conformal_steps(OnX(), X, y, cv, alpha=0.1, calibration_years=2)
    assert [s.val_years for s in steps] == [(t, t) for t in range(2006, 2010)]
    for step in steps:
        assert step.calibration_years == (step.val_years[0] - 2, step.val_years[0] - 1)
        in_block = X["release_year"] == step.val_years[0]
        assert step.index.equals(X.index[in_block])
        np.testing.assert_allclose(step.y_true, y[in_block.to_numpy()])
        z = np.log1p(step.y_true)
        np.testing.assert_allclose(step.residuals, np.abs(z - step.center))
    results = compare_adaptive(steps, alpha=0.1, gammas=[0.5])
    assert results["split"].summary()["n_steps"] == 4


def test_conformal_steps_reject_unordered_blocks() -> None:
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        {"x": rng.normal(size=600), "release_year": rng.integers(1990, 2010, 600)}
    )
    y = np.exp(rng.normal(size=600))
    folds = ExpandingWindowSplit(n_splits=3, min_train_years=8).folds(X)
    with pytest.raises(ValueError, match="release-year order"):
        conformal_steps(OnX(), X, y, folds[::-1])
    with pytest.raises(ValueError, match="target_transform"):
        conformal_steps(OnX(), X, y, folds, target_transform="sqrt")
