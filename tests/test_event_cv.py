import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin

from vgsales.data.splits import ExpandingWindowSplit
from vgsales.evaluation.event_cv import (
    CLIMATOLOGY,
    FORECAST_COLUMNS,
    MAX_RELIABILITY_METHODS,
    SUMMARY_COLUMNS,
    EventEvaluation,
    evaluate_events,
    plot_reliability_diagrams,
)
from vgsales.evaluation.events import brier_decomposition, reliability_curve
from vgsales.features.prerelease import GROUP_COLUMN

THRESHOLDS = (0.5, 2.0)


class Normal(RegressorMixin, BaseEstimator):
    """Gaussian distribution of log sales around ``x`` with a fixed shift."""

    def __init__(self, shift: float = 0.0) -> None:
        self.shift = shift

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Normal":
        self.fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["x"].to_numpy(dtype=float) + self.shift

    def predict_distribution(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self.predict(X), np.full(len(X), 0.3)


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    n = 4000
    x = 0.6 + 0.5 * rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x": x,
            "release_year": rng.integers(2000, 2012, size=n),
            GROUP_COLUMN: [f"title {i}" for i in range(n)],
        }
    )
    return frame, np.expm1(np.maximum(x + 0.3 * rng.normal(size=n), 0.0))


@pytest.fixture(scope="module")
def result(data: tuple[pd.DataFrame, np.ndarray]) -> EventEvaluation:
    X, y = data
    return evaluate_events(
        {"true": Normal(), "optimistic": Normal(0.3)},
        X,
        y,
        ExpandingWindowSplit(n_splits=3, min_train_years=8),
        thresholds=THRESHOLDS,
    )


def test_forecasts_are_out_of_fold_and_match_the_distribution(
    data: tuple[pd.DataFrame, np.ndarray], result: EventEvaluation
) -> None:
    X, y = data
    assert result.methods == ("true", "optimistic", CLIMATOLOGY)
    assert result.thresholds == THRESHOLDS
    frame = result.forecasts
    assert list(frame.columns) == list(FORECAST_COLUMNS)
    held_out = (X["release_year"] >= 2009).to_numpy()
    assert len(frame) == held_out.sum() * 3 * 2
    cell = frame[(frame["method"] == "true") & (frame["threshold"] == 2.0)]
    x = X.loc[cell.index, "x"].to_numpy()
    expected = stats.norm.sf((np.log1p(2.0) - x) / 0.3)
    np.testing.assert_allclose(cell["probability"], expected, atol=1e-12)
    np.testing.assert_array_equal(cell["event"], y[cell.index] > 2.0)


def test_climatology_is_the_frequency_of_the_training_years(
    data: tuple[pd.DataFrame, np.ndarray], result: EventEvaluation
) -> None:
    X, y = data
    per_fold = result.per_fold()
    rows = per_fold[per_fold["method"] == CLIMATOLOGY]
    assert len(rows) == 3 * 2
    for row in rows.itertuples():
        earlier = (X["release_year"] < 2009 + row.fold).to_numpy()
        share = np.mean(y[earlier] > row.threshold)
        assert row.mean_probability == pytest.approx(share)


def test_summary_scores_and_decomposition(result: EventEvaluation) -> None:
    summary = result.summary()
    assert list(summary.columns) == list(SUMMARY_COLUMNS)
    assert list(summary.index) == [(t, m) for t in THRESHOLDS for m in result.methods]
    for threshold in THRESHOLDS:
        block = summary.loc[threshold]
        assert block.loc["true", "brier"] < block.loc["optimistic", "brier"]
        assert block.loc["true", "skill"] > block.loc["optimistic", "skill"] > 0
        assert block.loc[CLIMATOLOGY, "skill"] == 0.0
        # A shift keeps the order of the forecasts, so only calibration differs.
        gap = block.loc["optimistic", "brier"] - block.loc["true", "brier"]
        assert block["discrimination"]["true"] == pytest.approx(
            block["discrimination"]["optimistic"]
        )
        assert block["miscalibration"]["optimistic"] - block["miscalibration"][
            "true"
        ] == pytest.approx(gap)
        assert block.loc["optimistic", "mean_probability"] > block["event_rate"].iloc[0]
    frame = result.forecasts
    cell = frame[(frame["method"] == "true") & (frame["threshold"] == 0.5)]
    parts = brier_decomposition(cell["probability"], cell["event"])
    assert summary.loc[(0.5, "true"), "brier"] == pytest.approx(parts["brier"])
    folds = result.per_fold()
    scores = folds.loc[
        (folds["method"] == "true") & (folds["threshold"] == 0.5), "brier"
    ]
    assert summary.loc[(0.5, "true"), "fold_brier"] == pytest.approx(scores.mean())


def test_paired_tests_compare_the_folds_with_climatology(
    result: EventEvaluation,
) -> None:
    tests = result.paired_tests()
    assert CLIMATOLOGY not in tests.index.get_level_values("method")
    row = tests.loc[(2.0, "true")]
    assert (row["n_folds"], row["n_better"]) == (3, 3)
    assert row["mean_diff"] < 0 and row["statistic"] == 0
    assert row["p_value"] == row["p_min"] == pytest.approx(0.25)


def test_reliability_curves_are_stacked(result: EventEvaluation) -> None:
    table = result.reliability()
    frame = result.forecasts
    cell = frame[(frame["method"] == "optimistic") & (frame["threshold"] == 2.0)]
    rows = table[(table["method"] == "optimistic") & (table["threshold"] == 2.0)]
    expected = reliability_curve(cell["probability"], cell["event"])
    pd.testing.assert_frame_equal(
        rows.drop(columns=["threshold", "method"]).reset_index(drop=True), expected
    )
    assert set(table["method"]) == {"true", "optimistic"}


def test_volume_without_events_has_no_skill(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, y = data
    cv = ExpandingWindowSplit(n_splits=2, min_train_years=8)
    rare = evaluate_events({"true": Normal()}, X, y, cv, thresholds=[1e6])
    summary = rare.summary()
    assert (summary["events"] == 0).all()
    assert summary["skill"].isna().all()
    assert (summary["uncertainty"] == 0).all()


def test_invalid_arguments(data: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, y = data
    cv = ExpandingWindowSplit(n_splits=2, min_train_years=8)
    with pytest.raises(ValueError, match="reserved"):
        evaluate_events({CLIMATOLOGY: Normal()}, X, y, cv, thresholds=[1.0])
    with pytest.raises(ValueError, match="at least one predictive"):
        evaluate_events({}, X, y, cv, thresholds=[1.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        evaluate_events({"true": Normal()}, X, y, cv, thresholds=[1.0, 0.5])
    with pytest.raises(ValueError, match="release_year"):
        evaluate_events(
            {"true": Normal()}, X.drop(columns="release_year"), y, cv, thresholds=[1.0]
        )


def test_reliability_diagrams(result: EventEvaluation, tmp_path) -> None:
    pytest.importorskip("matplotlib")
    path = tmp_path / "reliability.png"
    fig = plot_reliability_diagrams(result, n_resamples=10, seed=0, path=path)
    assert path.stat().st_size > 0
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert titles == [
        f"{method}, sales > {volume:g}M"
        for method in ("true", "optimistic")
        for volume in THRESHOLDS
    ]
    crowded = EventEvaluation(
        forecasts=result.forecasts,
        folds=result.folds,
        methods=tuple(f"m{i}" for i in range(MAX_RELIABILITY_METHODS + 1)),
        thresholds=THRESHOLDS,
    )
    with pytest.raises(ValueError, match="at most"):
        plot_reliability_diagrams(crowded)
