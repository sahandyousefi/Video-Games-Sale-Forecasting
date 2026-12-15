import math

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from vgsales.evaluation.probabilistic import (
    HISTOGRAM_COLUMNS,
    PROBABILISTIC_METRICS,
    QUANTILE_EMPHASES,
    TEST_KEYS,
    chi_square_uniformity,
    gaussian_crps,
    gaussian_pit,
    ks_uniformity,
    pit_bin_histogram,
    pit_histogram,
    quantile_crps,
    quantile_crps_metrics,
    quantile_grid,
    quantile_pit_bins,
    quantile_pit_histogram,
    quantile_weights,
)


def _gaussian_quantiles(mean: np.ndarray, std: float, levels: np.ndarray):
    return mean[:, None] + std * stats.norm.ppf(levels)[None, :]


def test_quantile_grid() -> None:
    np.testing.assert_allclose(quantile_grid(3), [0.25, 0.5, 0.75])
    for bad in (0, -1, 2.0, True):
        with pytest.raises(ValueError, match="n_levels"):
            quantile_grid(bad)


def test_median_alone_gives_the_absolute_error() -> None:
    y = np.array([1.0, 2.0, 4.0])
    median = np.array([[1.5], [2.0], [1.0]])
    assert quantile_crps(y, median, [0.5]) == pytest.approx(np.mean([0.5, 0, 3.0]))


def test_point_mass_on_the_grid_gives_the_absolute_error() -> None:
    y = np.array([0.3, 2.0, -1.0])
    point = np.array([1.0, 1.0, 0.5])
    levels = quantile_grid(9)
    quantiles = np.repeat(point[:, None], levels.size, axis=1)
    assert quantile_crps(y, quantiles, levels) == pytest.approx(
        np.mean(np.abs(y - point))
    )


def test_gaussian_crps_at_the_mean() -> None:
    expected = 0.7 * (math.sqrt(2.0) - 1.0) / math.sqrt(math.pi)
    assert gaussian_crps([1.0], [1.0], [0.7]) == pytest.approx(expected)


def test_gaussian_crps_matches_the_integral_definition() -> None:
    mean, std, z = 0.4, 0.8, 1.7

    def squared_gap(x: float) -> float:
        return (stats.norm.cdf(x, mean, std) - float(z <= x)) ** 2

    left, _ = integrate.quad(squared_gap, -np.inf, z)
    right, _ = integrate.quad(squared_gap, z, np.inf)
    assert gaussian_crps([z], mean, std) == pytest.approx(left + right, rel=1e-6)


def test_quantile_crps_converges_to_the_gaussian_score() -> None:
    rng = np.random.default_rng(0)
    mean = rng.normal(size=300)
    z = mean + rng.normal(scale=0.6, size=300)
    levels = quantile_grid(999)
    approx = quantile_crps(z, _gaussian_quantiles(mean, 0.6, levels), levels)
    assert approx == pytest.approx(gaussian_crps(z, mean, 0.6), rel=5e-3)


def test_crps_prefers_the_true_spread() -> None:
    rng = np.random.default_rng(1)
    z = rng.normal(scale=1.0, size=4000)
    scores = {s: gaussian_crps(z, 0.0, s) for s in (0.5, 1.0, 2.0)}
    assert scores[1.0] < scores[0.5]
    assert scores[1.0] < scores[2.0]


def test_crossing_quantiles_are_sorted() -> None:
    y = np.array([0.2, 1.4])
    levels = [0.1, 0.5, 0.9]
    ordered = np.array([[0.1, 0.5, 1.0], [0.3, 1.0, 2.0]])
    crossed = ordered[:, [2, 0, 1]]
    assert quantile_crps(y, crossed, levels) == pytest.approx(
        quantile_crps(y, ordered, levels)
    )


def test_crps_metrics_on_both_scales() -> None:
    y = np.array([0.1, 0.8, 3.0])
    levels = [0.05, 0.5, 0.95]
    quantiles = np.array([[-0.1, 0.2, 0.6], [0.2, 0.5, 1.5], [0.5, 1.0, 2.0]])
    metrics = quantile_crps_metrics(y, quantiles, levels)
    assert tuple(metrics) == PROBABILISTIC_METRICS
    clipped = np.clip(quantiles, 0.0, None)
    assert metrics["crps"] == pytest.approx(quantile_crps(y, clipped, levels))
    assert metrics["crps_log"] == pytest.approx(
        quantile_crps(np.log1p(y), np.log1p(clipped), levels)
    )
    with pytest.raises(ValueError, match="non-negative"):
        quantile_crps_metrics(-y, quantiles, levels)


def test_weighted_scores_decompose_the_grid_score() -> None:
    rng = np.random.default_rng(5)
    levels = quantile_grid(19)
    y = rng.lognormal(sigma=1.2, size=400)
    quantiles = np.tile(np.quantile(y, levels), (400, 1))
    parts = {
        emphasis: quantile_crps(
            y, quantiles, levels, quantile_weights(levels, emphasis)
        )
        for emphasis in QUANTILE_EMPHASES
    }
    total = quantile_crps(y, quantiles, levels)
    assert parts["lower"] + 2 * parts["center"] + parts["upper"] == pytest.approx(total)
    assert quantile_crps(y, quantiles, levels, np.ones(19)) == pytest.approx(total)
    both = quantile_crps_metrics(
        y, quantiles, levels, quantile_weights(levels, "upper")
    )
    assert both["crps"] == pytest.approx(parts["upper"])


def test_upper_tail_weight_detects_a_wrong_upper_tail() -> None:
    rng = np.random.default_rng(6)
    levels = quantile_grid(19)
    z = 5.0 + rng.normal(size=20_000)
    standard = stats.norm.ppf(levels)
    right = np.tile(5.0 + standard, (z.size, 1))
    # The second forecast is right below the median and too wide above it.
    wrong = np.tile(5.0 + np.where(standard > 0, 1.6, 1.0) * standard, (z.size, 1))
    loss = {
        emphasis: quantile_crps(z, wrong, levels, quantile_weights(levels, emphasis))
        / quantile_crps(z, right, levels, quantile_weights(levels, emphasis))
        for emphasis in QUANTILE_EMPHASES
    }
    assert loss["upper"] > loss["center"] > loss["lower"] > 1.0


def test_quantile_weights_by_hand() -> None:
    np.testing.assert_allclose(quantile_weights([0.2, 0.5], "lower"), [0.64, 0.25])
    np.testing.assert_allclose(quantile_weights([0.2, 0.5], "center"), [0.16, 0.25])
    np.testing.assert_allclose(quantile_weights([0.2, 0.5], "upper"), [0.04, 0.25])
    with pytest.raises(ValueError, match="emphasis"):
        quantile_weights([0.5], "tails")
    for weights in ([1.0], [1.0, -0.1]):
        with pytest.raises(ValueError, match="non-negative value per level"):
            quantile_crps([1.0], [[0.5, 1.5]], [0.25, 0.75], weights)


def test_quantile_pit_bins_by_hand() -> None:
    quantiles = np.array([[1.0, 2.0, 3.0]] * 5)
    y = np.array([0.5, 1.0, 1.5, 2.5, 3.5])
    bins = quantile_pit_bins(y, quantiles, [0.1, 0.5, 0.9])
    np.testing.assert_array_equal(bins, [0, 0, 1, 2, 3])


def test_quantile_pit_histogram_expected_shares() -> None:
    quantiles = np.array([[1.0, 2.0, 3.0]] * 4)
    table = quantile_pit_histogram([0.5, 1.5, 2.5, 3.5], quantiles, [0.1, 0.5, 0.9])
    assert tuple(table.columns) == HISTOGRAM_COLUMNS
    np.testing.assert_allclose(table["expected"], [0.1, 0.4, 0.4, 0.1])
    np.testing.assert_allclose(table["lower"], [0.0, 0.1, 0.5, 0.9])
    np.testing.assert_array_equal(table["count"], [1, 1, 1, 1])
    assert table["share"].sum() == pytest.approx(1.0)


def test_bin_histogram_matches_the_quantile_histogram() -> None:
    rng = np.random.default_rng(4)
    levels = quantile_grid(9)
    quantiles = _gaussian_quantiles(rng.normal(size=300), 1.0, levels)
    y = rng.normal(size=300)
    bins = quantile_pit_bins(y, quantiles, levels)
    expected = quantile_pit_histogram(y, quantiles, levels)
    pd.testing.assert_frame_equal(pit_bin_histogram(bins, levels), expected)
    with pytest.raises(ValueError, match=r"0\.\.9"):
        pit_bin_histogram([0, 10], levels)
    with pytest.raises(ValueError, match="integers"):
        pit_bin_histogram([0.0, 1.0], levels)
    with pytest.raises(ValueError, match="non-empty"):
        pit_bin_histogram([], levels)


def test_quantile_bins_are_the_same_on_both_scales() -> None:
    rng = np.random.default_rng(2)
    z = rng.normal(size=200)
    levels = np.array([0.05, 0.5, 0.95])
    quantiles = _gaussian_quantiles(rng.normal(size=200), 1.0, levels)
    np.testing.assert_array_equal(
        quantile_pit_bins(z, quantiles, levels),
        quantile_pit_bins(np.expm1(z), np.expm1(quantiles), levels),
    )


def test_calibrated_quantiles_pass_and_narrow_ones_fail() -> None:
    rng = np.random.default_rng(3)
    mean = rng.normal(size=3000)
    z = mean + rng.normal(size=3000)
    levels = quantile_grid(4)
    calibrated = quantile_pit_histogram(
        z, _gaussian_quantiles(mean, 1.0, levels), levels
    )
    narrow = quantile_pit_histogram(z, _gaussian_quantiles(mean, 0.5, levels), levels)
    assert chi_square_uniformity(calibrated)["p_value"] > 0.01
    assert chi_square_uniformity(narrow)["p_value"] < 1e-6
    # Underdispersed forecasts put too many outcomes in the outer bins.
    assert narrow["share"].iloc[0] > narrow["expected"].iloc[0]
    assert narrow["share"].iloc[-1] > narrow["expected"].iloc[-1]


def test_gaussian_pit_uniformity() -> None:
    rng = np.random.default_rng(4)
    mean = rng.normal(size=2000)
    z = mean + rng.normal(scale=0.5, size=2000)
    calibrated = gaussian_pit(z, mean, 0.5)
    biased = gaussian_pit(z, mean - 0.5, 0.5)
    assert ks_uniformity(calibrated)["p_value"] > 0.01
    assert ks_uniformity(biased)["p_value"] < 1e-6
    table = pit_histogram(calibrated, n_bins=10)
    assert len(table) == 10
    np.testing.assert_allclose(table["expected"], 0.1)
    result = chi_square_uniformity(table)
    assert tuple(result) == TEST_KEYS
    assert result["dof"] == 9
    assert result["p_value"] > 0.01
    sloped = pit_histogram(biased, n_bins=10)
    assert sloped["share"].iloc[-1] > sloped["share"].iloc[0]


def test_pit_histogram_includes_the_end_points() -> None:
    table = pit_histogram([0.0, 0.5, 1.0], n_bins=2)
    np.testing.assert_array_equal(table["count"], [1, 2])


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: quantile_crps([1.0], [[1.0, 2.0]], [0.5, 0.4]), "increasing"),
        (lambda: quantile_crps([1.0], [[1.0, 2.0]], [0.0, 0.5]), "strictly between"),
        (lambda: quantile_crps([1.0, 2.0], [[1.0]], [0.5]), "shape"),
        (lambda: quantile_crps([1.0], [[np.nan]], [0.5]), "finite"),
        (lambda: gaussian_crps([1.0], 0.0, 0.0), "positive"),
        (lambda: gaussian_pit([1.0], np.nan, 1.0), "finite"),
        (lambda: pit_histogram([1.2]), r"\[0, 1\]"),
        (lambda: pit_histogram([0.5], n_bins=1), "n_bins"),
        (lambda: ks_uniformity([-0.1]), r"\[0, 1\]"),
        (lambda: chi_square_uniformity(pd.DataFrame({"count": [1]})), "lacks"),
    ],
)
def test_invalid_inputs(call, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        call()
