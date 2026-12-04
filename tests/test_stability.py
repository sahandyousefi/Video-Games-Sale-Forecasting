import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from vgsales.config import load_config
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import prepare_dataset
from vgsales.evaluation.cv import FOLD_KEYS
from vgsales.evaluation.metrics import regression_metrics
from vgsales.evaluation.stability import (
    SPREAD_KEYS,
    SUMMARY_COLUMNS,
    cross_validate_seeds,
    forecast_spread,
    holdout_seed_scores,
    seed_forecasts,
    seed_sequence,
)
from vgsales.models.registry import is_available, make_model


class NoisyMedian(RegressorMixin, BaseEstimator):
    """Training median shifted by seeded noise of standard deviation ``scale``."""

    def __init__(self, scale: float = 0.1, random_state: int = 0) -> None:
        self.scale = scale
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "NoisyMedian":
        shift = np.random.default_rng(self.random_state).normal(scale=self.scale)
        self.center_ = float(np.median(y)) + shift
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.center_)


@pytest.fixture(scope="module")
def dataset():
    return prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=500), seed=7), load_config()
    )


@pytest.fixture(scope="module")
def splitter() -> ExpandingWindowSplit:
    return ExpandingWindowSplit(n_splits=3, min_train_years=5)


def test_seed_sequence() -> None:
    assert seed_sequence(42, 3) == (42, 43, 44)
    for base, n in ((-1, 3), (0, 1), (0, 2.0), (True, 3)):
        with pytest.raises(ValueError):
            seed_sequence(base, n)


def test_seeds_share_the_folds_and_vary_the_scores(dataset, splitter) -> None:
    X, y = dataset.development()
    result = cross_validate_seeds(
        lambda s: NoisyMedian(scale=0.2, random_state=s),
        X,
        y,
        splitter,
        seeds=(1, 2, 3, 4),
        metrics=("rmsle", "mae_log"),
    )
    assert result.seeds == (1, 2, 3, 4)
    assert result.metrics == ("rmsle", "mae_log")
    first = result.results[1].per_fold.loc[:, list(FOLD_KEYS)]
    for seed in (2, 3, 4):
        assert result.results[seed].per_fold.loc[:, list(FOLD_KEYS)].equals(first)
    scores = result.scores()
    assert list(scores.columns) == ["seed", "fold", "rmsle", "mae_log"]
    assert len(scores) == 4 * 3

    summary = result.summary()
    assert tuple(summary.columns) == SUMMARY_COLUMNS
    assert list(summary.index) == ["rmsle", "mae_log"]
    fold_means = scores.groupby("seed")["rmsle"].mean()
    assert summary.loc["rmsle", "seed_mean"] == pytest.approx(fold_means.mean())
    assert summary.loc["rmsle", "seed_sd"] == pytest.approx(fold_means.std(ddof=1))
    assert summary.loc["rmsle", "seed_sd"] > 0

    folds = result.fold_table("rmsle")
    assert list(folds.columns) == ["mean", "sd", "min", "max"]
    assert summary.loc["rmsle", "fold_seed_sd"] == pytest.approx(folds["sd"].mean())
    assert summary.loc["rmsle", "fold_sd"] == pytest.approx(folds["mean"].std(ddof=1))
    assert (folds["min"] <= folds["max"]).all()
    with pytest.raises(ValueError, match="not computed"):
        result.fold_table("rmse")


def test_a_deterministic_model_has_no_seed_spread(dataset, splitter) -> None:
    X, y = dataset.development()
    result = cross_validate_seeds(
        lambda s: NoisyMedian(scale=0.0, random_state=s),
        X,
        y,
        splitter,
        seeds=(0, 1),
        metrics=("rmsle",),
    )
    assert result.summary().loc["rmsle", "seed_sd"] == pytest.approx(0.0)
    X_test, _ = dataset.holdout()
    forecasts = seed_forecasts(
        lambda s: NoisyMedian(scale=0.0, random_state=s), X, y, X_test, (0, 1)
    )
    assert forecast_spread(forecasts)["max_sd_log"] == pytest.approx(0.0)


def test_holdout_forecasts_and_their_spread(dataset) -> None:
    X, y = dataset.development()
    X_test, y_test = dataset.holdout()
    seeds = (5, 6, 7)
    forecasts = seed_forecasts(
        lambda s: NoisyMedian(scale=0.02, random_state=s), X, y, X_test, seeds
    )
    assert list(forecasts.columns) == list(seeds)
    assert forecasts.columns.name == "seed"
    assert forecasts.index.equals(X_test.index)
    # The noisy median is constant over rows, so every row has the same spread,
    # the spread of the shifted centres on the log scale.
    centres = [
        np.median(np.log1p(y)) + np.random.default_rng(s).normal(scale=0.02)
        for s in seeds
    ]
    spread = forecast_spread(forecasts)
    assert tuple(spread) == SPREAD_KEYS
    for key in SPREAD_KEYS:
        assert spread[key] == pytest.approx(np.std(centres, ddof=1))

    table = holdout_seed_scores(forecasts, y_test, metrics=("rmsle", "mae"))
    assert table.index.name == "seed"
    assert list(table.index) == list(seeds)
    expected = regression_metrics(y_test, forecasts[6].to_numpy(), ("rmsle", "mae"))
    assert table.loc[6].to_dict() == pytest.approx(expected)


@pytest.mark.skipif(not is_available("lightgbm"), reason="lightgbm is not installed")
def test_lightgbm_seeds_with_subsampling(dataset, splitter) -> None:
    X, y = dataset.development()
    config = load_config()
    params = {
        "n_estimators": 60,
        "early_stopping_rounds": 10,
        "subsample": 0.6,
        "subsample_freq": 1,
        "colsample_bytree": 0.6,
    }

    def build(seed: int) -> BaseEstimator:
        return make_model("lightgbm", config, random_state=seed, **params)

    result = cross_validate_seeds(build, X, y, splitter, (0, 1), metrics=("rmsle",))
    assert result.summary().loc["rmsle", "seed_sd"] > 0
    repeat = cross_validate_seeds(build, X, y, splitter, (0, 1), metrics=("rmsle",))
    pd.testing.assert_frame_equal(result.scores(), repeat.scores())


@pytest.mark.parametrize(
    ("seeds", "match"),
    [((1,), "at least two"), ((1, 1), "distinct")],
)
def test_invalid_seeds(dataset, splitter, seeds: tuple, match: str) -> None:
    X, y = dataset.development()
    with pytest.raises(ValueError, match=match):
        cross_validate_seeds(NoisyMedian, X, y, splitter, seeds)
    with pytest.raises(ValueError, match=match):
        seed_forecasts(NoisyMedian, X, y, X, seeds)


def test_spread_needs_two_seeds() -> None:
    with pytest.raises(ValueError, match="two seeds"):
        forecast_spread(pd.DataFrame({0: [1.0, 2.0]}))
