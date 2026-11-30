import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency, ks_2samp

from vgsales.monitoring.drift import (
    categorical_counts,
    categorical_psi,
    category_levels,
    chi_square_test,
    expected_psi,
    ks_test,
    merge_sparse,
    numeric_counts,
    numeric_psi,
    psi_from_counts,
    quantile_edges,
)


def test_psi_matches_the_symmetrised_divergence() -> None:
    q = np.array([50, 30, 20])
    p = np.array([30, 30, 40])
    result = psi_from_counts(q, p, smoothing=0.0)
    q_share, p_share = q / q.sum(), p / p.sum()
    kl = np.sum(p_share * np.log(p_share / q_share))
    kl += np.sum(q_share * np.log(q_share / p_share))
    assert result.value == pytest.approx(kl)
    assert result.n_bins == 3
    assert result.expected == pytest.approx(2 * (1 / 100 + 1 / 100))


def test_psi_is_zero_for_equal_shares_and_symmetric() -> None:
    equal = psi_from_counts([10, 20, 30], [20, 40, 60], smoothing=0.0)
    assert equal.value == pytest.approx(0.0)
    a, b = [40, 25, 0, 35], [10, 30, 5, 55]
    assert psi_from_counts(a, b).value == pytest.approx(psi_from_counts(b, a).value)


def test_psi_drops_bins_empty_in_both_samples() -> None:
    with_empty = psi_from_counts([10, 0, 30], [20, 0, 20])
    without = psi_from_counts([10, 30], [20, 20])
    assert with_empty.value == pytest.approx(without.value)
    assert with_empty.n_bins == 2


def test_psi_rejects_invalid_counts() -> None:
    with pytest.raises(ValueError, match="positive smoothing"):
        psi_from_counts([10, 0], [5, 5], smoothing=0.0)
    with pytest.raises(ValueError, match="at least one row"):
        psi_from_counts([0, 0], [5, 5])
    with pytest.raises(ValueError, match="equal length"):
        psi_from_counts([1, 2], [1, 2, 3])


def test_expected_psi_approximates_the_null_mean() -> None:
    rng = np.random.default_rng(0)
    values = [
        numeric_psi(rng.normal(size=1000), rng.normal(size=1000)).value
        for _ in range(300)
    ]
    assert np.mean(values) == pytest.approx(expected_psi(10, 1000, 1000), rel=0.15)


def test_numeric_psi_detects_a_shift() -> None:
    rng = np.random.default_rng(1)
    reference = rng.normal(size=4000)
    stable = numeric_psi(reference, rng.normal(size=4000))
    shifted = numeric_psi(reference, rng.normal(0.75, 1.0, size=4000))
    assert stable.value < 3 * stable.expected
    assert shifted.value > 0.25
    assert stable.n_bins == 10


def test_quantile_edges_are_observed_values_and_merge_ties() -> None:
    reference = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    edges = quantile_edges(reference)
    np.testing.assert_array_equal(edges, [0.0])
    # Bins are right-closed: zeros fall in the first bin.
    np.testing.assert_array_equal(numeric_counts(reference, edges), [7, 3, 0])
    rng = np.random.default_rng(2)
    values = rng.integers(0, 50, size=500).astype(float)
    assert set(quantile_edges(values)) <= set(values)
    with pytest.raises(ValueError, match="n_bins"):
        quantile_edges(values, n_bins=1)


def test_missing_values_form_their_own_bin() -> None:
    rng = np.random.default_rng(3)
    observed = rng.normal(size=2000)
    reference = np.where(rng.random(2000) < 0.1, np.nan, observed)
    current = np.where(rng.random(2000) < 0.5, np.nan, observed)
    counts = numeric_counts(reference, quantile_edges(reference))
    assert counts[-1] == np.isnan(reference).sum()
    assert numeric_psi(reference, current).value > 0.25


def test_numeric_inputs_accept_nullable_and_boolean_series() -> None:
    reference = pd.Series([1, 2, None, 4, 5], dtype="Int64")
    current = pd.Series([True, False, True, True])
    assert numeric_psi(reference, current).n_bins >= 2


def test_category_levels_keep_the_most_frequent_categories() -> None:
    reference = pd.Series(["b", "a", "b", "c", "a", "b", None, "d"])
    assert category_levels(reference) == ["b", "a", "c", "d"]
    assert category_levels(reference, max_categories=2) == ["b", "a"]
    counts = categorical_counts(["a", "e", None, "b", "c"], ["b", "a"])
    # Counts of b and a, then the pooled other count and the missing count.
    np.testing.assert_array_equal(counts, [1, 1, 2, 1])


def test_categorical_psi_counts_unseen_categories_as_drift() -> None:
    reference = ["action"] * 60 + ["sports"] * 40
    assert categorical_psi(reference, reference).value == pytest.approx(0.0)
    current = ["action"] * 30 + ["sports"] * 20 + ["racing"] * 50
    result = categorical_psi(reference, current)
    assert result.n_bins == 3
    assert result.value > 0.25


def test_ks_test_matches_scipy_and_ignores_missing_values() -> None:
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=300), rng.normal(0.3, 1.0, size=200)
    result = ks_test(np.append(a, np.nan), b)
    expected = ks_2samp(a, b)
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert (result.n_reference, result.n_current) == (300, 200)
    with pytest.raises(ValueError, match="observed value"):
        ks_test([np.nan], b)


def test_chi_square_matches_scipy_without_sparse_categories() -> None:
    reference = ["a"] * 50 + ["b"] * 30 + ["c"] * 20
    current = ["a"] * 30 + ["b"] * 40 + ["c"] * 30
    result = chi_square_test(reference, current)
    statistic, p_value, dof, _ = chi2_contingency(
        np.array([[50, 30, 20], [30, 40, 30]]), correction=False
    )
    assert result.statistic == pytest.approx(statistic)
    assert result.p_value == pytest.approx(p_value)
    assert result.dof == dof == 2
    assert result.cramers_v == pytest.approx(np.sqrt(statistic / 200))


def test_chi_square_merges_sparse_categories() -> None:
    table = np.array([[100, 80, 30, 2, 1], [50, 40, 20, 1, 2]])
    merged = merge_sparse(table, min_expected=5.0)
    assert merged.shape == (2, 3)
    np.testing.assert_array_equal(merged.sum(axis=1), table.sum(axis=1))
    expected = merged.sum(axis=1).min() * merged.sum(axis=0) / merged.sum()
    assert expected.min() >= 5.0
    reference = ["a"] * 100 + ["b"] * 80 + ["f"] * 30 + ["c", "c", "d", "e"]
    current = ["a"] * 50 + ["b"] * 40 + ["f"] * 20 + ["c", "e", "e"]
    assert chi_square_test(reference, current).dof == 2


def test_chi_square_of_identical_samples_and_a_single_category() -> None:
    sample = ["a"] * 40 + ["b"] * 60
    same = chi_square_test(sample, sample)
    assert same.statistic == pytest.approx(0.0)
    assert same.p_value == pytest.approx(1.0)
    single = chi_square_test(["a"] * 10, ["a"] * 5)
    assert (single.dof, single.p_value, single.cramers_v) == (0, 1.0, 0.0)


def test_empty_samples_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least one row"):
        numeric_psi([1.0, 2.0], [])
    with pytest.raises(ValueError, match="at least one row"):
        chi_square_test([], ["a"])
