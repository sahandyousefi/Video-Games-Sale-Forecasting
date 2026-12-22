r"""Backtests of interval forecasts from market risk.

The coverage tables of :mod:`vgsales.evaluation.coverage` compare the share
of misses with :math:`\alpha` within groups of releases. Value-at-risk
forecasts in market risk are backtested on two properties of the sequence
of misses (Christoffersen, 1998): unconditional coverage, that the miss rate
equals :math:`\alpha`, and independence, that a miss is no more likely after
a miss than after a hit. Releases of one period share market conditions
that the features do not describe, so misses can cluster in time even when
their overall rate is right.

With the releases ordered by release date, let
:math:`I_t = \mathbb{1}\{z_t \notin [l_t, u_t]\}` be the miss indicator of
release :math:`t = 1, \dots, T` and :math:`x = \sum_t I_t`. The
proportion-of-failures statistic of Kupiec (1995) is the likelihood ratio of
a Bernoulli sequence with miss probability :math:`\alpha` against the
estimate :math:`\hat\pi = x / T`,

.. math::

    \mathrm{LR}_{uc} = -2 \log \frac{(1 - \alpha)^{T - x} \alpha^{x}}
        {(1 - \hat\pi)^{T - x} \hat\pi^{x}}
    \;\sim\; \chi^2_1 .

Christoffersen's test of independence takes a first-order Markov chain as
the alternative. With :math:`n_{ij}` the number of transitions from
:math:`I_{t-1} = i` to :math:`I_t = j`, the transition probabilities
:math:`\hat\pi_{01} = n_{01} / (n_{00} + n_{01})` and
:math:`\hat\pi_{11} = n_{11} / (n_{10} + n_{11})`, and the pooled rate
:math:`\hat\pi_2 = (n_{01} + n_{11}) / (T - 1)`,

.. math::

    \mathrm{LR}_{ind} = -2 \log \frac{(1 - \hat\pi_2)^{n_{00} + n_{10}}
        \hat\pi_2^{n_{01} + n_{11}}}
        {(1 - \hat\pi_{01})^{n_{00}} \hat\pi_{01}^{n_{01}}
        (1 - \hat\pi_{11})^{n_{10}} \hat\pi_{11}^{n_{11}}}
    \;\sim\; \chi^2_1 .

The joint test of conditional coverage replaces :math:`\hat\pi_2` by
:math:`\alpha` in the numerator, :math:`\mathrm{LR}_{cc} \sim \chi^2_2`.
It is computed on the :math:`T - 1` transitions, conditional on the first
release, so it equals :math:`\mathrm{LR}_{ind}` plus the
proportion-of-failures statistic of the last :math:`T - 1` releases. Terms
with a zero count are zero (:math:`0 \log 0 = 0`), and a sequence without a
miss after a miss leaves :math:`\hat\pi_{11}` undefined and its terms out.

The distributions are asymptotic. With a few hundred releases and
:math:`\alpha = 0.1` the independence test has little power against weak
clustering, and the order of releases with the same date is arbitrary.

The feature frame records the release year and month of a release, not its
day, so :func:`release_order` sorts releases by month. Releases of one month
are put in a random order drawn with a fixed seed rather than in the order of
the rows: the VGChartz extract is sorted by sales, and that order would place
the misses of the best-selling releases of a month next to each other.
:func:`backtest_table` backtests the pooled out-of-fold intervals of several
methods on this order.

References
----------
Christoffersen, P. F. (1998). Evaluating interval forecasts. International
Economic Review, 39(4), 841-862.

Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk
measurement models. Journal of Derivatives, 3(2), 73-84.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import special, stats

if TYPE_CHECKING:
    from vgsales.evaluation.interval_cv import IntervalCVResult

RELEASE_ORDER: Final = "release_order"
BACKTEST_COLUMNS: Final = (
    "n",
    "misses",
    "miss_rate",
    "lr_uc",
    "p_uc",
    "lr_ind",
    "p_ind",
    "lr_cc",
    "p_cc",
    "pi_01",
    "pi_11",
)


@dataclass(frozen=True)
class IntervalBacktest:
    """Backtest statistics of a sequence of interval misses.

    Attributes
    ----------
    n : int
        Number of releases :math:`T`.
    misses : int
        Number of misses :math:`x`.
    miss_rate : float
        :math:`x / T`.
    alpha : float
        Nominal miss probability.
    lr_uc, p_uc : float
        Proportion-of-failures statistic and its :math:`\\chi^2_1` p-value.
    lr_ind, p_ind : float
        Independence statistic and its :math:`\\chi^2_1` p-value.
    lr_cc, p_cc : float
        Conditional coverage statistic and its :math:`\\chi^2_2` p-value.
    n_00, n_01, n_10, n_11 : int
        Transition counts from hit (0) or miss (1) to hit or miss.
    pi_01, pi_11 : float
        Miss probabilities after a hit and after a miss; NaN without a
        transition from that state.
    """

    n: int
    misses: int
    miss_rate: float
    alpha: float
    lr_uc: float
    p_uc: float
    lr_ind: float
    p_ind: float
    lr_cc: float
    p_cc: float
    n_00: int
    n_01: int
    n_10: int
    n_11: int
    pi_01: float
    pi_11: float

    def to_dict(self) -> dict[str, float]:
        """Return the statistics as a flat dictionary."""
        return asdict(self)


def _check_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, int | float):
        raise TypeError(f"alpha must be a number, got {alpha!r}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha}")
    return float(alpha)


def _check_misses(misses: ArrayLike) -> np.ndarray:
    values = np.asarray(misses)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("misses must be a one-dimensional sequence of length >= 2")
    if not np.isin(values, (0, 1)).all():
        raise ValueError("misses must hold 0 and 1 only")
    return values.astype(np.int64)


def _bernoulli_loglik(failures: float, successes: float, p: float) -> float:
    """Log-likelihood of ``successes`` events of probability ``p``, 0 log 0 = 0."""
    return float(special.xlogy(failures, 1.0 - p) + special.xlogy(successes, p))


def miss_indicators(
    y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike
) -> np.ndarray:
    """Indicators of observations outside their interval.

    Parameters
    ----------
    y_true, lower, upper : array-like of float
        Observations and interval bounds on one scale, of equal length.

    Returns
    -------
    numpy.ndarray of int
        1 where ``y_true`` lies below ``lower`` or above ``upper``, else 0.

    Raises
    ------
    ValueError
        If the lengths differ, a value is not finite or a lower bound
        exceeds its upper bound.
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    low = np.asarray(lower, dtype=np.float64).ravel()
    high = np.asarray(upper, dtype=np.float64).ravel()
    if not y.shape == low.shape == high.shape:
        raise ValueError("y_true, lower and upper must have the same length")
    if not (
        np.isfinite(y).all() and np.isfinite(low).all() and np.isfinite(high).all()
    ):
        raise ValueError("y_true, lower and upper must be finite")
    if (low > high).any():
        raise ValueError("a lower bound exceeds its upper bound")
    return ((y < low) | (y > high)).astype(np.int64)


def kupiec_test(misses: ArrayLike, alpha: float) -> tuple[float, float]:
    """Proportion-of-failures likelihood ratio test of Kupiec (1995).

    Parameters
    ----------
    misses : array-like of {0, 1}
        Miss indicators.
    alpha : float
        Nominal miss probability.

    Returns
    -------
    statistic, p_value : float
        :math:`\\mathrm{LR}_{uc}` and its :math:`\\chi^2_1` p-value.
    """
    alpha = _check_alpha(alpha)
    values = _check_misses(misses)
    x, n = int(values.sum()), int(values.size)
    fitted = _bernoulli_loglik(n - x, x, x / n)
    statistic = max(-2.0 * (_bernoulli_loglik(n - x, x, alpha) - fitted), 0.0)
    return statistic, float(stats.chi2.sf(statistic, 1))


def transition_counts(misses: ArrayLike) -> tuple[int, int, int, int]:
    """Counts :math:`n_{00}, n_{01}, n_{10}, n_{11}` of consecutive pairs."""
    values = _check_misses(misses)
    previous, current = values[:-1], values[1:]
    n00, n01, n10, n11 = (
        int(((previous == i) & (current == j)).sum()) for i in (0, 1) for j in (0, 1)
    )
    return n00, n01, n10, n11


def _rate(events: int, total: int) -> float:
    return events / total if total else math.nan


def backtest_misses(misses: ArrayLike, alpha: float) -> IntervalBacktest:
    """Kupiec and Christoffersen tests of a sequence of miss indicators.

    Parameters
    ----------
    misses : array-like of {0, 1}
        Miss indicators in time order, at least two.
    alpha : float
        Nominal miss probability.

    Returns
    -------
    IntervalBacktest
        Statistics, p-values and transition counts.
    """
    alpha = _check_alpha(alpha)
    values = _check_misses(misses)
    lr_uc, p_uc = kupiec_test(values, alpha)
    n_00, n_01, n_10, n_11 = transition_counts(values)
    pi_01 = _rate(n_01, n_00 + n_01)
    pi_11 = _rate(n_11, n_10 + n_11)
    pooled = _rate(n_01 + n_11, values.size - 1)
    markov = 0.0
    if n_00 + n_01:
        markov += _bernoulli_loglik(n_00, n_01, pi_01)
    if n_10 + n_11:
        markov += _bernoulli_loglik(n_10, n_11, pi_11)
    hits, misses_after = n_00 + n_10, n_01 + n_11
    lr_ind = max(-2.0 * (_bernoulli_loglik(hits, misses_after, pooled) - markov), 0.0)
    lr_cc = max(-2.0 * (_bernoulli_loglik(hits, misses_after, alpha) - markov), 0.0)
    return IntervalBacktest(
        n=int(values.size),
        misses=int(values.sum()),
        miss_rate=float(values.mean()),
        alpha=alpha,
        lr_uc=lr_uc,
        p_uc=p_uc,
        lr_ind=lr_ind,
        p_ind=float(stats.chi2.sf(lr_ind, 1)),
        lr_cc=lr_cc,
        p_cc=float(stats.chi2.sf(lr_cc, 2)),
        n_00=n_00,
        n_01=n_01,
        n_10=n_10,
        n_11=n_11,
        pi_01=pi_01,
        pi_11=pi_11,
    )


def _sort_positions(key: np.ndarray, seed: int | None) -> np.ndarray:
    if seed is None:
        return np.argsort(key, kind="stable")
    tiebreak = np.random.default_rng(seed).permutation(key.size)
    return np.lexsort((tiebreak, key))


def backtest_intervals(
    y_true: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    alpha: float,
    order: ArrayLike | None = None,
    seed: int | None = None,
) -> IntervalBacktest:
    """Backtest central intervals with the releases in time order.

    Parameters
    ----------
    y_true, lower, upper : array-like of float
        Observations and interval bounds on one scale.
    alpha : float
        Nominal miscoverage of the intervals.
    order : array-like, optional
        Sort key of the releases, such as their release dates. When None the
        given order is used.
    seed : int, optional
        Seed of a random order of releases with equal keys. When None, ties
        keep the given order.

    Returns
    -------
    IntervalBacktest
        Statistics of the miss sequence.
    """
    misses = miss_indicators(y_true, lower, upper)
    if order is not None:
        key = np.asarray(order)
        if key.shape != misses.shape:
            raise ValueError("order must have one value per observation")
        misses = misses[_sort_positions(key, seed)]
    return backtest_misses(misses, alpha)


def release_order(X: pd.DataFrame) -> pd.Series:
    """Release month of each row as a sort key, in months since year zero.

    Parameters
    ----------
    X : pandas.DataFrame
        Feature frame with ``release_year`` and, optionally,
        ``release_month``; without the month, releases of one year tie.

    Returns
    -------
    pandas.Series of int
        :math:`12 \\cdot \\text{year} + \\text{month} - 1`, indexed like ``X``.
    """
    if "release_year" not in X.columns:
        raise ValueError("X has no release_year column")
    key = X["release_year"].astype("int64") * 12
    if "release_month" in X.columns:
        key = key + X["release_month"].astype("int64") - 1
    return key.rename(RELEASE_ORDER)


def backtest_table(
    results: Mapping[str, IntervalCVResult],
    order: pd.Series,
    seed: int | None = None,
) -> pd.DataFrame:
    """Backtest the pooled out-of-fold intervals of several methods.

    Parameters
    ----------
    results : mapping of str to IntervalCVResult
        Cross-validated intervals keyed by method name.
    order : pandas.Series
        Sort key of every row, indexed like the feature frame, for example
        from :func:`release_order`.
    seed : int, optional
        Seed of the random order of rows with equal keys, the same for every
        method.

    Returns
    -------
    pandas.DataFrame
        One row per method, indexed by ``method``, with the fields of
        :class:`IntervalBacktest`.

    Raises
    ------
    ValueError
        If ``results`` is empty or a predicted row has no sort key.
    """
    if not results:
        raise ValueError("results must not be empty")
    rows = {}
    for method, result in results.items():
        predictions = result.predictions
        key = order.reindex(predictions.index)
        if key.isna().any():
            raise ValueError(
                f"order is missing for {int(key.isna().sum())} predicted rows"
            )
        test = backtest_intervals(
            predictions["y_true"],
            predictions["lower"],
            predictions["upper"],
            result.alpha,
            order=key.to_numpy(),
            seed=seed,
        )
        rows[method] = test.to_dict()
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "method"
    return table
