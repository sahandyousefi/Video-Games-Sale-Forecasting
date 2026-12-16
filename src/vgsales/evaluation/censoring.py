r"""Bounds on the miss rate of prediction intervals under right-censoring.

The recorded sales :math:`c_i` of a release inside the censoring window are
accumulated over a short period, and its lifetime sales satisfy :math:`y_i \ge
c_i` only (:mod:`vgsales.data.temporal`). Whether its interval :math:`[l_i,
u_i]` covers :math:`y_i` is then known in one case. Recorded sales above the
interval settle a miss, since later sales can only raise them. In all other
cases the outcome is open: sales recorded inside the interval may still leave
it at the top, and sales recorded below it may stay below, enter it or pass it.
For an uncensored release :math:`y_i = c_i` and the outcome is settled.

The miss rate of :math:`n` releases is therefore partially identified (Manski,
2003). With :math:`m` settled misses and :math:`o` open releases it lies in

.. math::

    \left[ \frac{m}{n},\; \frac{m + o}{n} \right],

and no assumption on the sales still to come is needed. The share below the
interval lies between the share of uncensored releases below it and the share
of recorded sales below it, because sales recorded at or above :math:`l_i`
cannot fall below it. The share above lies between the share of recorded sales
above the interval and that share plus :math:`o / n`. Taking the recorded sales
as final, as the coverage of all holdout rows does, gives a miss rate inside
the bounds, with too many misses below and too few above.

Sampling error is added to the bounds by the exact binomial limits of Clopper
and Pearson (1934): the lower limit for :math:`m` misses and the upper limit
for :math:`m + o` misses, each at the tail probability :math:`(1 -
\text{confidence}) / 2`, contain the miss probability with at least the given
confidence. The settled misses also give a valid test. If the miss probability
is at most :math:`\alpha`, the number of misses is stochastically smaller than
:math:`\mathrm{Bin}(n, \alpha)`, and so are the settled ones, so

.. math::

    p = P\big(\mathrm{Bin}(n, \alpha) \ge m\big)

is a p-value of the hypothesis that the intervals miss at most at their nominal
rate, whatever the open releases turn out to sell. It is conservative: it can
reject, but a large value is not evidence of calibration. Both the limits and
the test treat the releases as independent, while those of one year share
shocks.

References
----------
Clopper, C. J. and Pearson, E. S. (1934). The use of confidence or fiducial
limits illustrated in the case of the binomial. Biometrika, 26(4), 404-413.

Manski, C. F. (2003). Partial Identification of Probability Distributions.
Springer.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import beta, binom

ALL_ROWS: Final = "all"
BOUND_COLUMNS: Final = (
    "n",
    "n_censored",
    "settled",
    "open",
    "recorded",
    "miss_low",
    "miss_high",
    "below_low",
    "below_high",
    "above_low",
    "above_high",
    "limit_low",
    "limit_high",
    "p_value",
)


def clopper_pearson(successes: int, n: int, tail: float = 0.025) -> tuple[float, float]:
    """Exact binomial limits of a proportion.

    Parameters
    ----------
    successes : int
        Number of successes in ``n`` trials.
    n : int
        Number of trials, positive.
    tail : float, default 0.025
        Probability left out on each side.

    Returns
    -------
    tuple of float
        Lower and upper limit.

    Raises
    ------
    ValueError
        If the counts are inconsistent or ``tail`` lies outside (0, 0.5).
    """
    if not 0 <= successes <= n or n < 1:
        raise ValueError(f"invalid counts: {successes} successes in {n} trials")
    if not 0.0 < tail < 0.5:
        raise ValueError(f"tail must lie in (0, 0.5), got {tail}")
    low = beta.ppf(tail, successes, n - successes + 1) if successes > 0 else 0.0
    high = beta.ppf(1.0 - tail, successes + 1, n - successes) if successes < n else 1.0
    return float(low), float(high)


def miss_bounds(
    recorded: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    censored: ArrayLike,
    alpha: float,
    *,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Bounds on the miss rate of intervals for partly censored sales.

    Parameters
    ----------
    recorded : array-like of float
        Sales recorded at the snapshot, the lifetime sales of uncensored rows
        and a lower bound of those of censored rows.
    lower, upper : array-like of float
        Interval bounds on the scale of ``recorded``.
    censored : array-like of bool
        Right-censoring flag of every row.
    alpha : float
        Nominal miscoverage of the intervals.
    confidence : float, default 0.95
        Confidence level of the limits.

    Returns
    -------
    dict of str to float
        Values of :data:`BOUND_COLUMNS`: the numbers of rows, censored rows,
        settled misses and open rows, the miss rate with the recorded sales
        taken as final, the bounds on the miss rate and on the shares below and
        above the interval, the confidence limits of the miss probability and
        the p-value of a miss probability of at most ``alpha``.

    Raises
    ------
    ValueError
        If the inputs are empty, misaligned or not finite, a lower bound
        exceeds its upper bound or a level lies outside (0, 1).
    """
    sales, low, high = (
        np.asarray(v, dtype=np.float64) for v in (recorded, lower, upper)
    )
    flag = np.asarray(censored)
    if sales.ndim != 1 or sales.size == 0:
        raise ValueError("recorded must be a non-empty one-dimensional array")
    if not sales.shape == low.shape == high.shape == flag.shape:
        raise ValueError("recorded, lower, upper and censored must be aligned")
    if not all(np.isfinite(v).all() for v in (sales, low, high)):
        raise ValueError("recorded sales and bounds must be finite")
    if (low > high).any():
        raise ValueError("lower bounds must not exceed upper bounds")
    if flag.dtype != np.bool_:
        raise ValueError("censored must hold booleans")
    if not (0.0 < alpha < 1.0 and 0.0 < confidence < 1.0):
        raise ValueError("alpha and confidence must lie strictly between 0 and 1")

    n = sales.size
    below, above = sales < low, sales > high
    settled = int(np.sum(above | (below & ~flag)))
    is_open = int(np.sum(flag & ~above))
    tail = (1.0 - confidence) / 2.0
    return {
        "n": n,
        "n_censored": int(flag.sum()),
        "settled": settled,
        "open": is_open,
        "recorded": float(np.mean(below | above)),
        "miss_low": settled / n,
        "miss_high": (settled + is_open) / n,
        "below_low": float(np.mean(below & ~flag)),
        "below_high": float(np.mean(below)),
        "above_low": float(np.mean(above)),
        "above_high": float(np.mean(above)) + is_open / n,
        "limit_low": clopper_pearson(settled, n, tail)[0],
        "limit_high": clopper_pearson(settled + is_open, n, tail)[1],
        "p_value": float(binom.sf(settled - 1, n, alpha)),
    }


def miss_bounds_table(
    intervals: pd.DataFrame,
    censored: ArrayLike,
    labels: pd.Series,
    alpha: float,
    *,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Miss rate bounds of all rows and of every group.

    Parameters
    ----------
    intervals : pandas.DataFrame
        Columns ``y_true`` (recorded sales), ``lower`` and ``upper``.
    censored : array-like of bool
        Right-censoring flag, aligned with the rows of ``intervals``.
    labels : pandas.Series
        Group of every row, aligned by position, for example the release year.
    alpha, confidence : float
        As for :func:`miss_bounds`.

    Returns
    -------
    pandas.DataFrame
        Row :data:`ALL_ROWS` followed by one row per group in increasing
        order, indexed by the name of ``labels``, with the columns of
        :data:`BOUND_COLUMNS`.
    """
    flag = np.asarray(censored)
    groups = labels.to_numpy()
    if not len(intervals) == flag.size == groups.size:
        raise ValueError("intervals, censored and labels must be aligned")
    masks = {ALL_ROWS: np.ones(flag.size, dtype=bool)}
    masks.update({label: groups == label for label in np.unique(groups)})
    rows = {}
    for label, mask in masks.items():
        part = intervals.loc[mask]
        rows[label] = miss_bounds(
            part["y_true"],
            part["lower"],
            part["upper"],
            flag[mask],
            alpha,
            confidence=confidence,
        )
    table = pd.DataFrame.from_dict(rows, orient="index")
    counts = ["n", "n_censored", "settled", "open"]
    table[counts] = table[counts].astype(np.int64)
    table.index.name = labels.name
    return table.loc[:, list(BOUND_COLUMNS)]
