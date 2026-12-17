import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin

from vgsales.data.splits import ExpandingWindowSplit
from vgsales.evaluation.event_cv import EventEvaluation, evaluate_events
from vgsales.evaluation.events import predict_log_cdf
from vgsales.evaluation.tails import (
    CONSTANT,
    TAIL_LEVELS,
    FoldTail,
    TailEvaluation,
    fold_tail,
)
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.conformal_distribution import ConformalDistributionRegressor
from vgsales.models.gaussian import GaussianRegressor
from vgsales.models.tail import fit_tail

THRESHOLDS = (1.0, 20.0)
DISTRIBUTION = "conformal_distribution"


class OnX(RegressorMixin, BaseEstimator):
    """Point forecast equal to ``x``."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnX":
        self.fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["x"].to_numpy(dtype=float)


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, np.ndarray]:
    """Log sales with exponential noise around ``x``, exchangeable by year."""
    rng = np.random.default_rng(5)
    n = 6000
    x = 1.0 + 0.4 * rng.uniform(size=n)
    frame = pd.DataFrame(
        {
            "x": x,
            "release_year": rng.integers(2000, 2012, size=n),
            GROUP_COLUMN: [f"title {i}" for i in range(n)],
        }
    )
    return frame, np.expm1(x + 0.4 * rng.exponential(size=n))


@pytest.fixture(scope="module")
def result(data: tuple[pd.DataFrame, np.ndarray]) -> EventEvaluation:
    X, y = data
    distributions = {
        "gaussian": GaussianRegressor(OnX(), OnX()),
        DISTRIBUTION: ConformalDistributionRegressor(OnX(), tail="pareto"),
    }
    cv = ExpandingWindowSplit(n_splits=3, min_train_years=8)
    return evaluate_events(distributions, X, y, cv, thresholds=THRESHOLDS)


def test_only_distributions_with_a_tail_model_are_compared(
    data: tuple[pd.DataFrame, np.ndarray], result: EventEvaluation
) -> None:
    X, y = data
    assert list(result.tails) == [DISTRIBUTION]
    assert [part.fold for part in result.tails[DISTRIBUTION].folds] == [0, 1, 2]
    plain = ConformalDistributionRegressor(OnX()).fit(X, np.log1p(y))
    assert fold_tail(0, plain, X, y, THRESHOLDS) is None
    gaussian = GaussianRegressor(OnX(), OnX()).fit(X, np.log1p(y))
    assert fold_tail(0, gaussian, X, y, THRESHOLDS) is None


def test_fits_list_the_tail_of_every_fold(result: EventEvaluation) -> None:
    fits = result.tails[DISTRIBUTION].fits()
    assert len(fits) == 3
    assert (fits["n_exceedances"] == np.floor(0.1 * fits["n"])).all()
    assert (fits["shape_low"] <= fits["shape"]).all()
    assert (fits["shape"] <= fits["shape_high"]).all()
    assert fits["floored_share"].isna().all()


def test_high_quantiles_are_calibrated_on_exchangeable_years(
    result: EventEvaluation,
) -> None:
    evaluation = result.tails[DISTRIBUTION]
    table = evaluation.quantile_backtests()
    n = sum(part.scores.size for part in evaluation.folds)
    assert (table["n"] == n).all()
    for level in TAIL_LEVELS:
        rows = table.loc[level]
        assert rows["expected"].to_list() == pytest.approx([(1 - level) * n] * 2)
        assert (rows["p_value"] > 0.001).all()
        part = evaluation.folds[0]
        quantile = part.tail.exponential().quantile(level)
        assert quantile == pytest.approx(0.4 * -np.log1p(-level), rel=0.25)
    above = table["observed"].unstack("tail")
    assert (above.diff().dropna() <= 0).all().all()


def test_quantile_backtests_count_and_score_by_hand() -> None:
    rng = np.random.default_rng(1)
    tail = fit_tail(rng.exponential(size=200))
    scores = np.array([0.0, 1.0, 4.0, 30.0])
    part = FoldTail(0, tail, scores, np.zeros((4, 1)), np.zeros((4, 1), dtype=bool))
    table = TailEvaluation((part,), (1.0,)).quantile_backtests([0.95])
    quantile = float(tail.quantile(0.95))
    row = table.loc[(0.95, "pareto")]
    assert row["observed"] == (scores > quantile).sum()
    errors = scores - quantile
    pinball = np.where(errors >= 0, 0.95 * errors, -0.05 * errors).mean()
    assert row["pinball"] == pytest.approx(pinball)
    expected = stats.binomtest(int(row["observed"]), 4, 0.05).pvalue
    assert row["p_value"] == pytest.approx(expected)


def test_events_beyond_the_largest_score_sum_the_forecasts(
    data: tuple[pd.DataFrame, np.ndarray], result: EventEvaluation
) -> None:
    X, y = data
    evaluation = result.tails[DISTRIBUTION]
    table = evaluation.events_beyond_maximum()
    forecasts = result.forecasts
    for j, volume in enumerate(THRESHOLDS):
        beyond, pareto, events = 0, 0.0, 0
        for part in evaluation.folds:
            rows = forecasts[
                (forecasts["method"] == DISTRIBUTION)
                & (forecasts["threshold"] == volume)
                & (forecasts["fold"] == part.fold)
            ]
            x = X.loc[rows.index, "x"].to_numpy()
            mask = np.log1p(volume) - x > part.tail.maximum
            np.testing.assert_allclose(part.volume_scores[:, j], np.log1p(volume) - x)
            np.testing.assert_array_equal(part.events[:, j], y[rows.index] > volume)
            beyond += mask.sum()
            pareto += rows["probability"].to_numpy()[mask].sum()
            events += rows["event"].to_numpy()[mask].sum()
        row = table.loc[volume]
        assert (row["beyond"], row["observed"]) == (beyond, events)
        assert row["pareto"] == pytest.approx(pareto)
        assert row["pareto"] <= 2 * row[CONSTANT] + 1e-12
        assert row["exponential"] <= 2 * row[CONSTANT] + 1e-12


def test_exceedance_probabilities_decrease_beyond_the_largest_score(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, y = data
    model = ConformalDistributionRegressor(OnX(), tail="exponential")
    model.fit(X, np.log1p(y))
    points = X["x"].iloc[0] + model.scores_[-1] + np.array([0.1, 0.5, 1.0])
    exceedance = 1.0 - predict_log_cdf(model, X.head(1), points)[0]
    ratio = exceedance[1:] / exceedance[:-1]
    scale = model.tail_.exponential_scale
    np.testing.assert_allclose(ratio, np.exp(-np.array([0.4, 0.5]) / scale))
