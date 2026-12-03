import numpy as np
import pytest

from vgsales.evaluation.bootstrap import (
    BOOTSTRAP_METRICS,
    CHALLENGER,
    CHAMPION,
    COMPARISON_COLUMNS,
    INCONCLUSIVE,
    paired_bootstrap,
)
from vgsales.evaluation.metrics import regression_metrics


def holdout(n_groups: int, size: int, seed: int) -> tuple[np.ndarray, ...]:
    """Sales and two noisy predictions for groups of ``size`` rows each."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), size)
    y = np.expm1(rng.normal(0.3, 0.6, size=groups.size).clip(0.0, None))
    champion = np.expm1(np.log1p(y) + rng.normal(0.0, 0.5, size=y.size))
    challenger = np.expm1(np.log1p(y) + rng.normal(0.0, 0.3, size=y.size))
    return y, champion.clip(0.0, None), challenger.clip(0.0, None), groups


def test_table_holds_the_observed_scores_and_the_percentile_interval() -> None:
    y, a, b, groups = holdout(60, 3, seed=1)
    result = paired_bootstrap(y, a, b, groups, n_resamples=300, level=0.9)
    table = result.table
    assert list(table.index) == list(BOOTSTRAP_METRICS)
    assert tuple(table.columns) == COMPARISON_COLUMNS
    expected_a, expected_b = regression_metrics(y, a), regression_metrics(y, b)
    for name in BOOTSTRAP_METRICS:
        assert table.loc[name, "champion"] == pytest.approx(expected_a[name])
        assert table.loc[name, "challenger"] == pytest.approx(expected_b[name])
        draws = result.replicates[name]
        lower, upper = np.quantile(draws, [0.05, 0.95])
        assert table.loc[name, "lower"] == pytest.approx(lower)
        assert table.loc[name, "upper"] == pytest.approx(upper)
        assert table.loc[name, "std_error"] == pytest.approx(draws.std(ddof=1))
    assert (table["n_replicates"] == 300).all()
    assert result.n_resamples == 300
    assert (result.n_rows, result.n_groups, result.level) == (180, 60, 0.9)


def test_a_clearly_better_challenger_is_detected() -> None:
    y, a, b, groups = holdout(200, 2, seed=2)
    result = paired_bootstrap(y, a, b, groups, n_resamples=400)
    rmsle = result.table.loc["rmsle"]
    assert rmsle["difference"] < 0
    assert rmsle["upper"] < 0
    assert rmsle["share_better"] == 1.0
    assert result.excludes_zero()["rmsle"]


def test_identical_models_give_a_degenerate_interval() -> None:
    y, a, _, groups = holdout(30, 2, seed=3)
    result = paired_bootstrap(y, a, a, groups, n_resamples=50)
    table = result.table
    assert (table["difference"] == 0).all()
    assert (table["lower"] == 0).all() and (table["upper"] == 0).all()
    assert (table["share_better"] == 0).all()
    assert not result.excludes_zero().any()


def test_share_better_follows_the_direction_of_r2() -> None:
    y, a, b, groups = holdout(200, 2, seed=4)
    result = paired_bootstrap(
        y, a, b, groups, metrics=["r2_log", "rmsle"], n_resamples=200
    )
    assert result.table.loc["r2_log", "difference"] > 0
    assert result.table.loc["r2_log", "share_better"] == 1.0


def test_resampling_titles_widens_the_interval_under_within_title_correlation() -> None:
    rng = np.random.default_rng(5)
    n_groups, size = 80, 6
    groups = np.repeat(np.arange(n_groups), size)
    y = np.full(groups.size, 1.0)
    # Errors are shared by all rows of a title, as for ports of one game.
    shift_a = np.repeat(rng.normal(0.0, 0.4, n_groups), size)
    shift_b = np.repeat(rng.normal(0.0, 0.4, n_groups), size)
    a = np.expm1(np.log1p(y) + shift_a)
    b = np.expm1(np.log1p(y) + shift_b)
    by_title = paired_bootstrap(y, a, b, groups, metrics=["mae_log"], seed=6)
    by_row = paired_bootstrap(y, a, b, np.arange(y.size), metrics=["mae_log"], seed=6)
    ratio = (
        by_title.table.loc["mae_log", "std_error"]
        / by_row.table.loc["mae_log", "std_error"]
    )
    assert ratio == pytest.approx(np.sqrt(size), rel=0.25)


def test_the_seed_fixes_the_replicates() -> None:
    y, a, b, groups = holdout(40, 2, seed=7)
    first = paired_bootstrap(y, a, b, groups, n_resamples=100, seed=11)
    again = paired_bootstrap(y, a, b, groups, n_resamples=100, seed=11)
    other = paired_bootstrap(y, a, b, groups, n_resamples=100, seed=12)
    assert first.replicates.equals(again.replicates)
    assert not first.replicates.equals(other.replicates)


def test_undefined_replicates_are_left_out() -> None:
    y = np.array([1.0, 1.0, 2.0])
    groups = np.array(["a", "a", "b"])
    a = np.array([0.8, 1.2, 1.5])
    b = np.array([0.9, 1.1, 1.9])
    result = paired_bootstrap(y, a, b, groups, metrics=["r2"], n_resamples=200)
    row = result.table.loc["r2"]
    # Replicates that draw one title twice have a constant target.
    assert 0 < row["n_replicates"] < 200
    assert result.replicates["r2"].isna().sum() == 200 - row["n_replicates"]


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"groups": np.arange(5)}, ValueError, "align"),
        ({"groups": np.array([1, 1, 1, 1, 1, 1])}, ValueError, "two title groups"),
        ({"groups": np.array([1, 2, None, 3, 4, 5])}, ValueError, "missing"),
        ({"metrics": []}, ValueError, "at least one"),
        ({"metrics": ["mape"]}, ValueError, "unknown metrics"),
        ({"n_resamples": 0}, ValueError, "positive"),
        ({"n_resamples": 10.0}, TypeError, "integer"),
        ({"level": 1.0}, ValueError, "level"),
        ({"challenger": np.ones(5)}, ValueError, "lengths"),
    ],
)
def test_invalid_inputs(kwargs: dict, error: type, match: str) -> None:
    args = {
        "y_true": np.arange(6.0),
        "champion": np.ones(6),
        "challenger": np.ones(6),
        "groups": np.arange(6),
        **kwargs,
    }
    with pytest.raises(error, match=match):
        paired_bootstrap(
            args.pop("y_true"),
            args.pop("champion"),
            args.pop("challenger"),
            args.pop("groups"),
            **args,
        )


def test_verdict_follows_the_side_of_the_interval() -> None:
    y, a, b, groups = holdout(200, 2, seed=8)
    better = paired_bootstrap(
        y, a, b, groups, metrics=["rmsle", "r2_log"], n_resamples=200
    )
    assert better.verdict() == CHALLENGER
    assert better.verdict("r2_log") == CHALLENGER
    worse = paired_bootstrap(
        y, b, a, groups, metrics=["rmsle", "r2_log"], n_resamples=200
    )
    assert worse.verdict() == CHAMPION
    assert worse.verdict("r2_log") == CHAMPION
    same = paired_bootstrap(y, a, a, groups, n_resamples=20)
    assert same.verdict() == INCONCLUSIVE
    with pytest.raises(ValueError, match="no bootstrap results"):
        same.verdict("r2")
