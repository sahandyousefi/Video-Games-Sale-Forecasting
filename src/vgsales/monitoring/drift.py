r"""Two-sample drift statistics.

Each statistic compares a reference sample of one column (for example the
fitting years of a model) with a current sample (a new batch of requests).

Population stability index. The values are assigned to bins
:math:`i = 1, \dots, k` with reference shares :math:`q_i` and current shares
:math:`p_i`, and

.. math::

    \mathrm{PSI} = \sum_{i=1}^{k} (p_i - q_i) \ln \frac{p_i}{q_i}
        = \mathrm{KL}(p \,\|\, q) + \mathrm{KL}(q \,\|\, p),

the symmetrised Kullback-Leibler divergence (Siddiqi, 2006). Numeric bins
are right-closed intervals between quantiles of the reference sample, with
open outer bins, and coincident quantiles are merged, so a discrete column
gets fewer bins. Categorical bins are the most frequent reference
categories, one bin pooling the other categories (including categories absent
from the reference) and, for both kinds, one bin of missing values. A change
in the missing share therefore counts as drift. Bins empty in both samples
are dropped, and the shares of the remaining bins are smoothed with a
pseudo-count :math:`\lambda`, :math:`p_i = (c_i + \lambda) / (n + k \lambda)`,
which keeps the index finite when a bin is empty in one sample.

The conventional reading of the index (below 0.1 stable, 0.1 to 0.25
moderate shift, above 0.25 major shift) ignores sampling error. For
:math:`p \approx q`, a second-order expansion of the logarithm gives
:math:`\mathrm{PSI} \approx \sum_i (p_i - q_i)^2 / q_i`, and with reference
size :math:`m` and current size :math:`n` the index of two samples from the
same distribution has expectation close to

.. math::

    E[\mathrm{PSI}] \approx (k - 1) \left( \frac{1}{m} + \frac{1}{n} \right),

because :math:`\mathrm{PSI} \cdot mn / (m + n)` is then close to the Pearson
statistic of the :math:`2 \times k` table, which is approximately
:math:`\chi^2_{k-1}`. With ten bins and a batch of 200 releases the
expectation is about 0.045, so small batches need this baseline.

Kolmogorov-Smirnov test. For numeric columns, the two-sample statistic
:math:`D = \sup_x |F_m(x) - G_n(x)|` compares the empirical distribution
functions of the observed values (Kolmogorov, 1933; Smirnov, 1948). Missing
values are excluded. For discrete columns the test is conservative.

Chi-square test. For categorical columns, Pearson's statistic tests the
homogeneity of the :math:`2 \times L` table of category counts in the two
samples (Pearson, 1900). The least frequent categories are merged until
every expected count reaches ``min_expected``, since the
:math:`\chi^2` approximation is poor for small expected counts. Cramer's
:math:`V = \sqrt{X^2 / N}` (Cramer, 1946) measures the size of the
difference on a scale from 0 to 1. On large samples every test rejects
small, irrelevant differences, so effect sizes (PSI, :math:`D`, :math:`V`)
should be read before p-values.

References
----------
Cramer, H. (1946). Mathematical Methods of Statistics. Princeton University
Press.

Kolmogorov, A. N. (1933). Sulla determinazione empirica di una legge di
distribuzione. Giornale dell'Istituto Italiano degli Attuari, 4, 83-91.

Pearson, K. (1900). On the criterion that a given system of deviations from
the probable in the case of a correlated system of variables is such that it
can be reasonably supposed to have arisen from random sampling.
Philosophical Magazine, 50(302), 157-175.

Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
Intelligent Credit Scoring. Wiley.

Smirnov, N. (1948). Table for estimating the goodness of fit of empirical
distributions. Annals of Mathematical Statistics, 19(2), 279-281.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import chi2_contingency, ks_2samp

N_BINS: Final = 10
MAX_CATEGORIES: Final = 20
SMOOTHING: Final = 0.5
MIN_EXPECTED: Final = 5.0
OTHER: Final = "__other__"
MISSING: Final = "__missing__"


@dataclass(frozen=True)
class PSIResult:
    """Population stability index of one column.

    Attributes
    ----------
    value : float
        The index.
    expected : float
        Approximate expectation of the index for two samples of the same
        sizes drawn from one distribution, :math:`(k - 1)(1/m + 1/n)`.
    n_bins : int
        Number of bins :math:`k` that are non-empty in either sample.
    """

    value: float
    expected: float
    n_bins: int


@dataclass(frozen=True)
class KSResult:
    """Two-sample Kolmogorov-Smirnov test on the observed values."""

    statistic: float
    p_value: float
    n_reference: int
    n_current: int


@dataclass(frozen=True)
class ChiSquareResult:
    """Pearson chi-square test of homogeneity of category counts.

    Attributes
    ----------
    statistic : float
        Pearson's :math:`X^2` after merging sparse categories.
    dof : int
        Degrees of freedom, the number of merged categories minus one.
    p_value : float
        Upper-tail probability of :math:`\\chi^2_{dof}`; 1.0 when fewer than
        two categories remain.
    cramers_v : float
        :math:`\\sqrt{X^2 / N}` for the two-row table.
    """

    statistic: float
    dof: int
    p_value: float
    cramers_v: float


def _as_series(values: ArrayLike) -> pd.Series:
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    return series.reset_index(drop=True)


def _numeric(values: ArrayLike) -> np.ndarray:
    return pd.to_numeric(_as_series(values), errors="raise").to_numpy(
        dtype=float, na_value=np.nan
    )


def _check_sizes(reference: pd.Series, current: pd.Series) -> None:
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("both samples need at least one row")


def quantile_edges(reference: ArrayLike, n_bins: int = N_BINS) -> np.ndarray:
    """Interior bin edges at the reference quantiles.

    Parameters
    ----------
    reference : array-like
        Numeric reference sample; missing values are ignored.
    n_bins : int
        Number of quantile bins before coincident edges are merged.

    Returns
    -------
    numpy.ndarray
        Strictly increasing edges :math:`e_1 < \\dots < e_{k-1}` of the
        bins :math:`(-\\infty, e_1], (e_1, e_2], \\dots, (e_{k-1}, \\infty)`,
        each of which contains reference values.
    """
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    values = _numeric(reference)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return np.empty(0)
    levels = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    # Edges are observed values, so every bin holds reference rows; an edge at
    # the maximum would leave an upper bin that only the current sample fills.
    edges = np.unique(np.quantile(values, levels, method="inverted_cdf"))
    return edges[edges < values.max()]


def numeric_counts(values: ArrayLike, edges: np.ndarray) -> np.ndarray:
    """Counts of ``values`` in the bins of ``edges``, then the missing count."""
    x = _numeric(values)
    missing = np.isnan(x)
    bins = np.searchsorted(edges, x[~missing], side="left")
    counts = np.bincount(bins, minlength=edges.size + 1)
    return np.append(counts, missing.sum())


def category_levels(
    reference: ArrayLike, max_categories: int | None = MAX_CATEGORIES
) -> list[str]:
    """Most frequent reference categories, ties broken by name.

    Parameters
    ----------
    reference : array-like
        Categorical reference sample; missing values are ignored.
    max_categories : int or None
        Number of categories kept; None keeps every category.

    Returns
    -------
    list of str
        Kept categories, most frequent first.
    """
    counts = _as_series(reference).dropna().astype(str).value_counts()
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    levels = [level for level, _ in ordered]
    return levels if max_categories is None else levels[:max_categories]


def categorical_counts(values: ArrayLike, levels: list[str]) -> np.ndarray:
    """Counts of ``levels``, then the pooled other count and the missing count."""
    series = _as_series(values)
    missing = series.isna()
    observed = series[~missing].astype(str)
    known = observed.value_counts().reindex(levels, fill_value=0).to_numpy()
    other = int((~observed.isin(levels)).sum())
    return np.concatenate([known, [other, int(missing.sum())]]).astype(np.int64)


def expected_psi(n_bins: int, n_reference: int, n_current: int) -> float:
    """Approximate expectation of the index without drift."""
    if n_reference < 1 or n_current < 1:
        raise ValueError("sample sizes must be positive")
    return max(n_bins - 1, 0) * (1.0 / n_reference + 1.0 / n_current)


def psi_from_counts(
    reference_counts: ArrayLike,
    current_counts: ArrayLike,
    smoothing: float = SMOOTHING,
) -> PSIResult:
    """Population stability index of two count vectors over the same bins.

    Parameters
    ----------
    reference_counts, current_counts : array-like of int
        Counts of the reference and current samples in each bin.
    smoothing : float
        Pseudo-count :math:`\\lambda` added to every bin that is non-empty in
        either sample. It must be positive when a bin is empty in one sample.

    Returns
    -------
    PSIResult
        The index, its expectation without drift and the number of bins.
    """
    q = np.asarray(reference_counts, dtype=float)
    p = np.asarray(current_counts, dtype=float)
    if q.shape != p.shape or q.ndim != 1:
        raise ValueError("count vectors must be one-dimensional and of equal length")
    if smoothing < 0 or (q < 0).any() or (p < 0).any():
        raise ValueError("counts and smoothing must be non-negative")
    m, n = q.sum(), p.sum()
    if m == 0 or n == 0:
        raise ValueError("both samples need at least one row")
    kept = (q + p) > 0
    q, p = q[kept], p[kept]
    if smoothing == 0 and ((q == 0) | (p == 0)).any():
        raise ValueError("a bin empty in one sample needs a positive smoothing")
    k = q.size
    q_share = (q + smoothing) / (m + k * smoothing)
    p_share = (p + smoothing) / (n + k * smoothing)
    value = float(np.sum((p_share - q_share) * np.log(p_share / q_share)))
    return PSIResult(value, expected_psi(k, int(m), int(n)), k)


def numeric_psi(
    reference: ArrayLike,
    current: ArrayLike,
    n_bins: int = N_BINS,
    smoothing: float = SMOOTHING,
) -> PSIResult:
    """Population stability index of a numeric column over reference quantiles."""
    reference, current = _as_series(reference), _as_series(current)
    _check_sizes(reference, current)
    edges = quantile_edges(reference, n_bins)
    return psi_from_counts(
        numeric_counts(reference, edges), numeric_counts(current, edges), smoothing
    )


def categorical_psi(
    reference: ArrayLike,
    current: ArrayLike,
    max_categories: int | None = MAX_CATEGORIES,
    smoothing: float = SMOOTHING,
) -> PSIResult:
    """Population stability index of a categorical column."""
    reference, current = _as_series(reference), _as_series(current)
    _check_sizes(reference, current)
    levels = category_levels(reference, max_categories)
    return psi_from_counts(
        categorical_counts(reference, levels),
        categorical_counts(current, levels),
        smoothing,
    )


def ks_test(reference: ArrayLike, current: ArrayLike) -> KSResult:
    """Two-sample Kolmogorov-Smirnov test of the observed numeric values."""
    a, b = _numeric(reference), _numeric(current)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if a.size == 0 or b.size == 0:
        raise ValueError("both samples need at least one observed value")
    result = ks_2samp(a, b)
    return KSResult(float(result.statistic), float(result.pvalue), a.size, b.size)


def merge_sparse(table: np.ndarray, min_expected: float = MIN_EXPECTED) -> np.ndarray:
    """Merge the smallest columns of a two-row table until expected counts suffice.

    Columns with a zero total are dropped. The two columns with the smallest
    totals are merged while the expected count of the smallest column in the
    smaller row is below ``min_expected`` and more than two columns remain.
    """
    table = np.asarray(table, dtype=float)
    columns = sorted(table[:, table.sum(axis=0) > 0].T.tolist(), key=sum)
    total = table.sum()
    smaller_row = table.sum(axis=1).min()
    while len(columns) > 2 and sum(columns[0]) * smaller_row / total < min_expected:
        merged = [a + b for a, b in zip(columns[0], columns[1], strict=True)]
        columns = sorted([merged, *columns[2:]], key=sum)
    return np.array(columns, dtype=float).T.reshape(table.shape[0], -1)


def chi_square_test(
    reference: ArrayLike,
    current: ArrayLike,
    max_categories: int | None = None,
    min_expected: float = MIN_EXPECTED,
) -> ChiSquareResult:
    """Pearson chi-square test of homogeneity of a categorical column.

    Parameters
    ----------
    reference, current : array-like
        Categorical samples. Missing values form their own category.
    max_categories : int or None
        Reference categories kept before sparse categories are merged; the
        others are pooled. None keeps every category.
    min_expected : float
        Smallest expected count accepted for a category.

    Returns
    -------
    ChiSquareResult
        Statistic, degrees of freedom, p-value and Cramer's V.
    """
    reference, current = _as_series(reference), _as_series(current)
    _check_sizes(reference, current)
    levels = category_levels(reference, max_categories)
    table = np.vstack(
        [categorical_counts(reference, levels), categorical_counts(current, levels)]
    )
    table = merge_sparse(table, min_expected)
    if table.shape[1] < 2:
        return ChiSquareResult(0.0, 0, 1.0, 0.0)
    statistic, p_value, dof, _ = chi2_contingency(table, correction=False)
    cramers_v = float(np.sqrt(statistic / table.sum()))
    return ChiSquareResult(float(statistic), int(dof), float(p_value), cramers_v)
