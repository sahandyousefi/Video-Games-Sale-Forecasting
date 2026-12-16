import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from vgsales.evaluation.censoring import (
    ALL_ROWS,
    BOUND_COLUMNS,
    clopper_pearson,
    miss_bounds,
    miss_bounds_table,
)


def test_each_outcome_is_settled_or_open() -> None:
    # One row per case: below, inside and above, first final, then censored.
    recorded = np.array([0.5, 2.0, 4.0, 0.5, 2.0, 4.0])
    lower, upper = np.ones(6), np.full(6, 3.0)
    censored = np.array([False, False, False, True, True, True])
    bounds = miss_bounds(recorded, lower, upper, censored, alpha=0.1)
    assert tuple(bounds) == BOUND_COLUMNS
    assert (bounds["n"], bounds["n_censored"]) == (6, 3)
    assert (bounds["settled"], bounds["open"]) == (3, 2)
    assert bounds["recorded"] == pytest.approx(4 / 6)
    assert (bounds["miss_low"], bounds["miss_high"]) == pytest.approx((3 / 6, 5 / 6))
    assert (bounds["below_low"], bounds["below_high"]) == pytest.approx((1 / 6, 2 / 6))
    assert (bounds["above_low"], bounds["above_high"]) == pytest.approx((2 / 6, 4 / 6))


def test_bounds_hold_for_any_later_sales() -> None:
    rng = np.random.default_rng(0)
    n = 400
    lifetime = rng.lognormal(0.0, 1.0, n)
    censored = rng.random(n) < 0.5
    share = np.where(censored, rng.uniform(0.2, 1.0, n), 1.0)
    recorded = lifetime * share
    center = rng.lognormal(0.0, 0.5, n)
    lower, upper = center / 3, center * 3
    bounds = miss_bounds(recorded, lower, upper, censored, alpha=0.1)
    below, above = np.mean(lifetime < lower), np.mean(lifetime > upper)
    for name, value in (("miss", below + above), ("below", below), ("above", above)):
        assert bounds[f"{name}_low"] <= value <= bounds[f"{name}_high"]
        assert bounds[f"{name}_low"] < bounds[f"{name}_high"]
    assert bounds["miss_low"] <= bounds["recorded"] <= bounds["miss_high"]
    assert bounds["limit_low"] < bounds["miss_low"]
    assert bounds["limit_high"] > bounds["miss_high"]


def test_without_censoring_the_miss_rate_is_identified() -> None:
    rng = np.random.default_rng(1)
    y = rng.normal(size=200)
    flag = np.zeros(200, dtype=bool)
    bounds = miss_bounds(y, np.full(200, -1.5), np.full(200, 1.5), flag, alpha=0.1)
    misses = int(np.sum(np.abs(y) > 1.5))
    assert bounds["miss_low"] == bounds["miss_high"] == bounds["recorded"]
    assert bounds["miss_low"] == misses / 200
    exact = binomtest(misses, 200, 0.1, alternative="greater").pvalue
    assert bounds["p_value"] == pytest.approx(exact)
    limits = binomtest(misses, 200).proportion_ci(0.95, method="exact")
    assert (bounds["limit_low"], bounds["limit_high"]) == pytest.approx(
        (limits.low, limits.high)
    )


def test_the_test_keeps_its_level_under_censoring() -> None:
    rng = np.random.default_rng(2)
    rejections = 0
    for _ in range(400):
        lifetime = rng.uniform(size=150)
        censored = rng.random(150) < 0.3
        recorded = np.where(censored, lifetime * rng.uniform(size=150), lifetime)
        bounds = miss_bounds(
            recorded, np.full(150, 0.05), np.full(150, 0.95), censored, alpha=0.1
        )
        rejections += bounds["p_value"] <= 0.05
    assert rejections / 400 <= 0.05


def test_clopper_pearson_limits_at_the_ends() -> None:
    assert clopper_pearson(0, 10)[0] == 0.0
    assert clopper_pearson(10, 10)[1] == 1.0
    assert clopper_pearson(0, 10)[1] == pytest.approx(1 - 0.025 ** (1 / 10))
    with pytest.raises(ValueError, match="counts"):
        clopper_pearson(3, 2)
    with pytest.raises(ValueError, match="tail"):
        clopper_pearson(1, 2, 0.5)


def test_table_adds_up_over_the_groups() -> None:
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"y_true": rng.exponential(1.0, 90), "lower": 0.2})
    frame["upper"] = 2.0
    years = pd.Series(np.repeat([2019, 2020, 2021], 30), name="release_year")
    censored = (years >= 2021).to_numpy()
    table = miss_bounds_table(frame, censored, years, alpha=0.1)
    assert list(table.index) == [ALL_ROWS, 2019, 2020, 2021]
    assert table.index.name == "release_year"
    counts = ["n", "n_censored", "settled", "open"]
    total = table.loc[[2019, 2020, 2021], counts].sum()
    assert (table.loc[ALL_ROWS, counts] == total).all()
    assert table.loc[2021, "n_censored"] == 30
    assert (table.loc[[2019, 2020], "open"] == 0).all()
    with pytest.raises(ValueError, match="aligned"):
        miss_bounds_table(frame, censored[:-1], years, alpha=0.1)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"recorded": []}, "non-empty"),
        ({"upper": [1.0]}, "aligned"),
        ({"recorded": [1.0, np.nan]}, "finite"),
        ({"lower": [3.0, 0.0]}, "exceed"),
        ({"censored": [0, 1]}, "booleans"),
        ({"alpha": 0.0}, "alpha"),
        ({"confidence": 1.0}, "confidence"),
    ],
)
def test_invalid_inputs_are_rejected(changes: dict, message: str) -> None:
    arguments = {
        "recorded": [1.0, 2.0],
        "lower": [0.0, 0.0],
        "upper": [2.0, 2.0],
        "censored": [False, True],
        "alpha": 0.1,
        **changes,
    }
    with pytest.raises(ValueError, match=message):
        miss_bounds(**arguments)
