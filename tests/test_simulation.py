import math

import numpy as np
import pytest

from vgsales.data.temporal import RELEASE_YEAR
from vgsales.evaluation.reports import simulation_markdown, simulation_record
from vgsales.evaluation.simulation import (
    ALL_ROWS,
    DISTRIBUTION,
    EXCHANGEABLE,
    PIT_BINS,
    SCALE_SHIFT,
    SEQUENTIAL_COLUMNS,
    STATIC_COLUMNS,
    STATIC_METHODS,
    LinearDesignRegressor,
    SimulationDesign,
    coverage_sd,
    expected_coverage,
    sequential_steps,
    simulate_coverage,
    static_sample,
)
from vgsales.models.conformal import SplitConformalRegressor

SMALL = SimulationDesign(
    n_train=200,
    n_calibration=200,
    n_test=300,
    group_shares=(0.4, 0.3, 0.3),
    n_steps=8,
    n_per_year=60,
    drift=1.2,
)


@pytest.fixture(scope="module")
def result():
    return simulate_coverage(
        SMALL,
        alpha=0.1,
        calibration_years=2,
        n_replications=40,
        gammas=(0.25,),
        min_group_size=30,
        seed=3,
    )


def test_design_rejects_invalid_values():
    with pytest.raises(ValueError, match="sum to one"):
        SimulationDesign(group_shares=(0.5, 0.3, 0.3))
    with pytest.raises(ValueError, match="same length"):
        SimulationDesign(group_scales=(1.0, 2.0))
    with pytest.raises(ValueError, match="exceed 2"):
        SimulationDesign(noise_df=2.0)
    with pytest.raises(ValueError, match="positive"):
        SimulationDesign(shift=0.0)
    with pytest.raises(ValueError, match="n_train"):
        SimulationDesign(n_train=5)
    assert SimulationDesign().groups == ("group 1", "group 2", "group 3")


def test_expected_coverage_is_rank_over_n_plus_one():
    assert expected_coverage(19, 0.1) == pytest.approx(0.9)
    assert expected_coverage(400, 0.1) == pytest.approx(361 / 401)
    for n in (9, 50, 333):
        value = expected_coverage(n, 0.1)
        assert 0.9 <= value < 0.9 + 1 / (n + 1)


def test_coverage_sd_matches_beta_binomial_draws():
    n, alpha, m = 99, 0.1, 200
    k = math.ceil((n + 1) * (1 - alpha))
    rng = np.random.default_rng(0)
    coverage = rng.beta(k, n + 1 - k, size=200_000)
    observed = rng.binomial(m, coverage) / m
    assert coverage_sd(n, alpha, m) == pytest.approx(observed.std(), rel=0.02)
    assert coverage_sd(n, alpha, 10**9) == pytest.approx(coverage.std(), rel=0.02)
    with pytest.raises(ValueError, match="too few"):
        coverage_sd(5, 0.1, 10)


def test_central_interval_coverage_is_a_spacing_of_order_statistics():
    assert expected_coverage(19, 0.1, central=True) == pytest.approx(0.9)
    # Ranks 20 and 381 of 400 scores: 361 of the 401 gaps lie inside.
    assert expected_coverage(400, 0.1, central=True) == pytest.approx(361 / 401)
    for n in (19, 50, 333):
        value = expected_coverage(n, 0.1, central=True)
        assert 0.9 <= value < 0.9 + 2 / (n + 1)
    n, alpha, m = 99, 0.1, 200
    a = 95 - 5
    rng = np.random.default_rng(1)
    coverage = rng.beta(a, n + 1 - a, size=200_000)
    observed = rng.binomial(m, coverage) / m
    sd = coverage_sd(n, alpha, m, central=True)
    assert sd == pytest.approx(observed.std(), rel=0.02)
    with pytest.raises(ValueError, match="unbounded"):
        expected_coverage(10, 0.1, central=True)


def test_static_sample_puts_calibration_rows_in_the_latest_years():
    rng = np.random.default_rng(0)
    X, z, X_test, z_test = static_sample(SMALL, rng, calibration_years=3)
    assert len(X) == SMALL.n_train + SMALL.n_calibration
    assert len(X_test) == SMALL.n_test
    assert set(z_test) == {EXCHANGEABLE, SCALE_SHIFT}
    model = SplitConformalRegressor(
        LinearDesignRegressor(), alpha=0.1, calibration_years=3
    ).fit(X, z)
    assert model.n_calibration_ == SMALL.n_calibration
    assert model.n_train_ == SMALL.n_train
    assert X[RELEASE_YEAR].nunique() == 4 + 3


def test_sequential_steps_use_the_previous_years_as_calibration():
    rng = np.random.default_rng(1)
    steps = sequential_steps(SMALL, rng, calibration_years=2, scenario=SCALE_SHIFT)
    assert len(steps) == SMALL.n_steps
    first, second = steps[0], steps[1]
    assert first.scores.size == 2 * SMALL.n_per_year
    assert first.calibration_years == (first.val_years[0] - 2, first.val_years[0] - 1)
    # The forecast residuals of one year are calibration scores two steps later.
    np.testing.assert_array_equal(second.scores[-SMALL.n_per_year :], first.residuals)
    with pytest.raises(ValueError, match="scenario"):
        sequential_steps(SMALL, rng, calibration_years=2, scenario="drift")


def test_result_tables_have_the_documented_columns(result):
    assert tuple(result.static.columns) == STATIC_COLUMNS
    assert tuple(result.sequential.columns) == SEQUENTIAL_COLUMNS
    assert result.n_replications == 40
    assert set(result.static["method"]) == set(STATIC_METHODS)
    assert set(result.sequential["method"]) == {"split", "aci_0.25"}
    assert set(result.paths["fold"]) == set(range(SMALL.n_steps))
    has_pit = result.static["pit_ks"].notna()
    distribution = result.static["method"] == DISTRIBUTION
    assert (has_pit == distribution & (result.static["group"] == ALL_ROWS)).all()
    assert len(result.pit) == 2 * PIT_BINS
    totals = result.pit.groupby("scenario")["count"].sum()
    assert (totals == 40 * SMALL.n_test).all()


def test_exchangeable_coverage_agrees_with_the_finite_sample_theory(result):
    summary = result.static_summary()
    for method in ("split", "normalized"):
        row = summary.loc[(EXCHANGEABLE, method, ALL_ROWS)]
        assert abs(row["coverage"] - row["expected"]) < 4 * row["se"]
        assert row["expected"] == pytest.approx(expected_coverage(200, 0.1))
        assert 0.5 < row["sd"] / row["expected_sd"] < 2.0
    row = summary.loc[(EXCHANGEABLE, DISTRIBUTION, ALL_ROWS)]
    assert abs(row["coverage"] - row["expected"]) < 4 * row["se"]
    assert row["expected"] == pytest.approx(expected_coverage(200, 0.1, central=True))
    assert row["expected_sd"] == pytest.approx(coverage_sd(200, 0.1, 300, True))
    assert 0.5 < row["sd"] / row["expected_sd"] < 2.0
    for group in SMALL.groups:
        row = summary.loc[(EXCHANGEABLE, "mondrian", group)]
        assert row["pooled_share"] == 0.0
        assert abs(row["coverage"] - row["expected"]) < 4 * row["se"]


def test_split_intervals_miss_the_volatile_group_and_mondrian_does_not(result):
    summary = result.static_summary()
    volatile = SMALL.groups[-1]
    assert summary.loc[(EXCHANGEABLE, "split", volatile), "coverage"] < 0.8
    assert summary.loc[(EXCHANGEABLE, "mondrian", volatile), "coverage"] > 0.85


def test_scale_shift_lowers_the_coverage_of_every_static_method(result):
    summary = result.static_summary()
    for method in STATIC_METHODS:
        shifted = summary.loc[(SCALE_SHIFT, method, ALL_ROWS), "coverage"]
        assert shifted < summary.loc[(EXCHANGEABLE, method, ALL_ROWS), "coverage"]
        assert math.isnan(summary.loc[(SCALE_SHIFT, method, ALL_ROWS), "expected"])


def test_pit_of_the_conformal_distribution_is_uniform_on_exchangeable_rows(result):
    summary = result.pit_summary()
    assert list(summary.index) == [EXCHANGEABLE, SCALE_SHIFT]
    shares = summary.iloc[:, :PIT_BINS]
    assert shares.columns[0] == "[0, 0.1)"
    assert shares.columns[-1] == "[0.9, 1]"
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)
    assert summary.loc[EXCHANGEABLE, "max_deviation"] < 0.02
    # A wider residual spread of the test rows fills the outer bins.
    outer = shares.iloc[:, 0] + shares.iloc[:, -1]
    assert outer[SCALE_SHIFT] > outer[EXCHANGEABLE] + 0.05
    assert summary.loc[SCALE_SHIFT, "ks_mean"] > summary.loc[EXCHANGEABLE, "ks_mean"]


def test_adaptive_intervals_stay_within_the_bound_and_correct_the_drift(result):
    summary = result.sequential_summary()
    assert (summary["within_bound"] == 1.0).all()
    assert math.isinf(summary.loc[(EXCHANGEABLE, "split"), "bound"])
    split = summary.loc[(SCALE_SHIFT, "split")]
    adaptive = summary.loc[(SCALE_SHIFT, "aci_0.25")]
    assert split["coverage"] < 0.9
    assert adaptive["deviation"] < split["deviation"]
    exchangeable = summary.loc[(EXCHANGEABLE, "split")]
    assert exchangeable["expected"] == pytest.approx(expected_coverage(120, 0.1))


def test_simulation_is_reproducible_and_checks_calibration_size():
    kwargs = {"n_replications": 2, "gammas": (0.5,), "min_group_size": 30, "seed": 7}
    first = simulate_coverage(SMALL, **kwargs)
    second = simulate_coverage(SMALL, **kwargs)
    assert first.static.equals(second.static)
    assert first.sequential.equals(second.sequential)
    assert first.pit.equals(second.pit)
    logged = simulate_coverage(SMALL, scale_link="log", **kwargs)
    methods = first.static.groupby("method")["coverage"].apply(list)
    changed = logged.static.groupby("method")["coverage"].apply(list)
    assert changed["split"] == methods["split"]
    assert changed["normalized"] != methods["normalized"]
    with pytest.raises(ValueError, match="below"):
        simulate_coverage(SMALL, alpha=0.001, n_replications=1)
    with pytest.raises(ValueError, match="does not contain"):
        simulate_coverage(SMALL, n_replications=1, n_levels=20)
    with pytest.raises(ValueError, match="grid of the conformal"):
        simulate_coverage(SMALL, n_replications=1, n_levels=399)


def test_report_marks_whether_the_expectation_lies_in_the_interval(result):
    markdown = simulation_markdown(result, {"source": "simulation"})
    rows = [
        line for line in markdown.splitlines() if line.startswith("| Exchangeable |")
    ]
    # 4 overall rows, 12 group rows, 1 PIT row and 2 sequential rows.
    assert len(rows) == 4 + 4 * 3 + 1 + 2
    split = next(row for row in rows if row.startswith("| Exchangeable | split | 0."))
    assert "| yes |" in split or "| no |" in split
    assert "| Scale shift | split |" in markdown
    record = simulation_record(result)
    assert record["n_replications"] == 40
    assert len(record["static"]) == 2 * 4 * 4
    assert len(record["paths"]) == 2 * 2 * SMALL.n_steps
    assert [row["scenario"] for row in record["pit"]] == [EXCHANGEABLE, SCALE_SHIFT]
    assert "## PIT of the conformal predictive distribution" in markdown
