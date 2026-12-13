import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vgsales.evaluation.backtest import (
    BACKTEST_COLUMNS,
    RELEASE_ORDER,
    backtest_intervals,
    backtest_misses,
    backtest_table,
    kupiec_test,
    miss_indicators,
    release_order,
    transition_counts,
)


def test_miss_indicators() -> None:
    y = [0.5, 2.0, -1.0, 1.0]
    np.testing.assert_array_equal(
        miss_indicators(y, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]), [0, 1, 1, 0]
    )
    with pytest.raises(ValueError, match="same length"):
        miss_indicators([1.0], [0.0, 0.0], [2.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        miss_indicators([np.nan], [0.0], [1.0])
    with pytest.raises(ValueError, match="exceeds"):
        miss_indicators([1.0], [2.0], [1.0])


def test_kupiec_statistic_matches_the_likelihood_ratio() -> None:
    misses = np.r_[np.ones(7), np.zeros(43)]
    statistic, p_value = kupiec_test(misses, 0.1)
    x, n, pi = 7, 50, 7 / 50
    expected = -2 * (
        (n - x) * math.log(0.9)
        + x * math.log(0.1)
        - (n - x) * math.log(1 - pi)
        - x * math.log(pi)
    )
    assert statistic == pytest.approx(expected)
    assert p_value == pytest.approx(stats.chi2.sf(expected, 1))

    exact = np.r_[np.ones(5), np.zeros(45)]
    assert kupiec_test(exact, 0.1) == pytest.approx((0.0, 1.0))
    statistic, _ = kupiec_test(np.zeros(50), 0.1)
    assert statistic == pytest.approx(-2 * 50 * math.log(0.9))
    statistic, _ = kupiec_test(np.ones(10), 0.1)
    assert statistic == pytest.approx(-2 * 10 * math.log(0.1))


def test_independence_detects_clustered_misses() -> None:
    clustered = np.r_[np.zeros(45), np.ones(10), np.zeros(45)]
    spread = np.zeros(100)
    spread[::10] = 1
    assert transition_counts(clustered) == (88, 1, 1, 9)
    assert transition_counts(spread) == (80, 9, 10, 0)
    tight = backtest_misses(clustered, 0.1)
    loose = backtest_misses(spread, 0.1)
    assert tight.miss_rate == loose.miss_rate == 0.1
    assert tight.p_uc == loose.p_uc == pytest.approx(1.0)
    assert tight.p_ind < 1e-6
    assert tight.pi_11 == pytest.approx(0.9)
    assert loose.pi_11 == 0.0
    assert loose.p_ind > tight.p_ind


def test_conditional_coverage_adds_independence_and_failures() -> None:
    rng = np.random.default_rng(0)
    misses = (rng.uniform(size=300) < 0.14).astype(int)
    result = backtest_misses(misses, 0.1)
    tail, _ = kupiec_test(misses[1:], 0.1)
    assert result.lr_cc == pytest.approx(result.lr_ind + tail)
    assert result.p_cc == pytest.approx(stats.chi2.sf(result.lr_cc, 2))
    record = result.to_dict()
    assert set(BACKTEST_COLUMNS) <= set(record)
    assert record["n_00"] + record["n_01"] + record["n_10"] + record["n_11"] == 299


def test_without_a_miss_after_a_miss_the_markov_terms_drop() -> None:
    result = backtest_misses([0, 0, 1, 0, 0, 0], 0.1)
    assert result.pi_11 == 0.0
    none = backtest_misses(np.zeros(20, dtype=int), 0.1)
    assert math.isnan(none.pi_11)
    assert none.lr_ind == 0.0
    assert none.lr_cc == pytest.approx(-2 * 19 * math.log(0.9))


def test_rejection_rates_under_the_null_are_near_the_nominal_level() -> None:
    rng = np.random.default_rng(1)
    rejections = np.zeros(3)
    n_sequences = 400
    for _ in range(n_sequences):
        misses = (rng.uniform(size=400) < 0.1).astype(int)
        result = backtest_misses(misses, 0.1)
        rejections += np.array([result.p_uc, result.p_ind, result.p_cc]) < 0.05
    rates = rejections / n_sequences
    # The chi-square approximations are asymptotic; the joint test over-rejects
    # slightly at this length.
    assert ((rates > 0.015) & (rates < 0.11)).all()


def test_backtest_intervals_orders_the_releases() -> None:
    y = np.array([5.0, 5.0, 0.0, 0.0, 0.0, 0.0])
    lower, upper = np.zeros(6), np.ones(6)
    dates = pd.to_datetime(
        [
            "2020-03-01",
            "2020-01-01",
            "2020-02-01",
            "2020-01-01",
            "2020-04-01",
            "2020-05-01",
        ]
    )
    ordered = backtest_intervals(y, lower, upper, 0.2, order=dates.to_numpy())
    as_given = backtest_intervals(y, lower, upper, 0.2)
    assert ordered.misses == as_given.misses == 2
    # By date the two misses are not adjacent; in the given order they are.
    assert (ordered.n_11, as_given.n_11) == (0, 1)
    with pytest.raises(ValueError, match="one value per observation"):
        backtest_intervals(y, lower, upper, 0.2, order=[1, 2])


def test_ties_are_broken_at_random_with_a_seed() -> None:
    # Two months; the misses are the first rows of each month, as in an
    # extract sorted by sales.
    y = np.tile(np.r_[5.0, 5.0, np.zeros(8)], 2)
    lower, upper = np.zeros(20), np.ones(20)
    months = np.repeat([0, 1], 10)
    stable = backtest_intervals(y, lower, upper, 0.2, order=months)
    assert stable.n_11 == 2
    shuffled = [
        backtest_intervals(y, lower, upper, 0.2, order=months, seed=seed)
        for seed in range(20)
    ]
    assert all(result.misses == 4 for result in shuffled)
    assert min(result.n_11 for result in shuffled) < 2
    again = backtest_intervals(y, lower, upper, 0.2, order=months, seed=3)
    assert again == shuffled[3]


def test_release_order() -> None:
    X = pd.DataFrame(
        {"release_year": [2001, 2000, 2001], "release_month": [1, 12, 3]},
        index=[10, 11, 12],
    )
    key = release_order(X)
    assert key.name == RELEASE_ORDER
    assert list(key.index) == [10, 11, 12]
    assert list(key) == [2001 * 12, 2000 * 12 + 11, 2001 * 12 + 2]
    assert list(release_order(X.drop(columns="release_month"))) == [
        2001 * 12,
        2000 * 12,
        2001 * 12,
    ]
    with pytest.raises(ValueError, match="release_year"):
        release_order(X.drop(columns="release_year"))


def test_backtest_table_aligns_the_order_with_each_method() -> None:
    index = pd.Index([5, 3, 9, 1, 7, 2], name="row")
    order = pd.Series([3, 1, 5, 0, 4, 2], index=index)
    frame = pd.DataFrame(
        {
            "y_true": [5.0, 0.5, 0.5, 5.0, 0.5, 0.5],
            "lower": np.zeros(6),
            "upper": np.ones(6),
        },
        index=index,
    )
    results = {
        "first": SimpleNamespace(predictions=frame, alpha=0.2),
        "reversed": SimpleNamespace(predictions=frame.iloc[::-1], alpha=0.2),
    }
    table = backtest_table(results, order)
    assert list(table.index) == ["first", "reversed"]
    assert table.index.name == "method"
    assert set(BACKTEST_COLUMNS) <= set(table.columns)
    # In release order the misses (rows 1 and 5) are not adjacent.
    expected = backtest_intervals(
        frame["y_true"], frame["lower"], frame["upper"], 0.2, order=order
    )
    for method in results:
        assert table.loc[method, "n_11"] == 0
        assert table.loc[method, "lr_cc"] == pytest.approx(expected.lr_cc)
    with pytest.raises(ValueError, match="missing for 1"):
        backtest_table(results, order.drop(9))
    with pytest.raises(ValueError, match="must not be empty"):
        backtest_table({}, order)


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="length >= 2"):
        backtest_misses([1], 0.1)
    with pytest.raises(ValueError, match="0 and 1"):
        backtest_misses([0, 2, 1], 0.1)
    with pytest.raises(ValueError, match="strictly between"):
        kupiec_test([0, 1], 1.0)
    with pytest.raises(TypeError, match="number"):
        kupiec_test([0, 1], "0.1")
