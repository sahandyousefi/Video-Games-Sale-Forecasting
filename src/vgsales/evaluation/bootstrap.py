r"""Paired bootstrap of holdout metric differences over title groups.

A challenger model replaces the served champion only when it scores better
on the holdout, and a single holdout score says nothing about how much of
the difference is sampling noise. Let the holdout hold :math:`n` rows in
:math:`G` title groups, with observed sales :math:`y_i` and the predictions
:math:`\hat y_i^A` of the champion and :math:`\hat y_i^B` of the
challenger. For a metric :math:`m` the observed difference is

.. math::

    \Delta = m(y, \hat y^B) - m(y, \hat y^A),

negative when the challenger has the lower loss.

Rows of one title (the same game on several platforms) share its appeal,
so their errors are correlated, and resampling rows would understate the
variance of :math:`\Delta`. Each bootstrap replicate therefore resamples
whole title groups (Davison and Hinkley, 1997; Field and Welsh, 2007): the
group multiplicities :math:`(c_1, \dots, c_G)` follow a
:math:`\mathrm{Multinomial}(G; 1/G, \dots, 1/G)` distribution, every row of
group :math:`g` enters the replicate :math:`c_g` times, and both models are
scored on the same replicate rows,

.. math::

    \Delta^*_b = m(y^*_b, \hat y^{B*}_b) - m(y^*_b, \hat y^{A*}_b),
    \qquad b = 1, \dots, B.

Because the two models are scored on identical rows, variation that is
common to both cancels in :math:`\Delta^*_b`. The percentile interval of
level :math:`1 - \gamma` (Efron and Tibshirani, 1993) is
:math:`[\Delta^*_{(\gamma/2)}, \Delta^*_{(1 - \gamma/2)}]`, the empirical
quantiles of the replicates, and the bootstrap standard error is their
sample standard deviation. The share of replicates in which the challenger
is better (lower loss, or higher :math:`R^2`) describes the direction of the
difference; it is not a p-value.

The holdout is one block of the latest release years. The interval
describes the sampling variation of titles within those years, not the
variation from one block of years to the next, and the percentile interval
can undercover when the number of groups is small or the metric is a
non-smooth statistic such as the median absolute error. Replicates in which
a metric is undefined, for example :math:`R^2` on a constant target, are
left out of that metric's interval.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from vgsales.evaluation.metrics import (
    GREATER_IS_BETTER,
    METRIC_NAMES,
    regression_metrics,
)

BOOTSTRAP_METRICS: Final = ("rmsle", "mae_log", "rmse", "mae")
COMPARISON_COLUMNS: Final = (
    "champion",
    "challenger",
    "difference",
    "std_error",
    "lower",
    "upper",
    "share_better",
    "n_replicates",
)
CHAMPION: Final = "champion"
CHALLENGER: Final = "challenger"
INCONCLUSIVE: Final = "inconclusive"


@dataclass(frozen=True)
class BootstrapComparison:
    """Paired bootstrap comparison of a champion and a challenger.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per metric, indexed by ``metric``, with the columns of
        :data:`COMPARISON_COLUMNS`: the holdout scores of both models, their
        difference (challenger minus champion), the bootstrap standard
        error, the percentile interval, the share of replicates in which the
        challenger is better and the number of replicates in which the
        metric is defined.
    replicates : pandas.DataFrame
        Bootstrap differences, one row per replicate and one column per
        metric.
    level : float
        Confidence level of the percentile intervals.
    n_rows : int
        Number of holdout rows.
    n_groups : int
        Number of title groups resampled.
    """

    table: pd.DataFrame
    replicates: pd.DataFrame
    level: float
    n_rows: int
    n_groups: int

    @property
    def n_resamples(self) -> int:
        """Number of bootstrap replicates drawn."""
        return len(self.replicates)

    def excludes_zero(self) -> pd.Series:
        """Return whether the percentile interval of each metric excludes zero."""
        return (self.table["lower"] > 0) | (self.table["upper"] < 0)

    def verdict(self, metric: str | None = None) -> str:
        """Return the model favoured by the percentile interval of ``metric``.

        Parameters
        ----------
        metric : str, optional
            Metric of the table; by default its first row.

        Returns
        -------
        str
            :data:`CHALLENGER` when the whole interval lies on the side where
            the challenger is better, :data:`CHAMPION` when it lies on the
            other side, and :data:`INCONCLUSIVE` when it contains zero or
            the metric is undefined in every replicate.
        """
        name = self.table.index[0] if metric is None else metric
        if name not in self.table.index:
            raise ValueError(f"no bootstrap results for metric {name!r}")
        row = self.table.loc[name]
        sign = 1.0 if name in GREATER_IS_BETTER else -1.0
        lower, upper = sorted((sign * row["lower"], sign * row["upper"]))
        if lower > 0:
            return CHALLENGER
        if upper < 0:
            return CHAMPION
        return INCONCLUSIVE


def _check_settings(metrics: Sequence[str], n_resamples: int, level: float) -> None:
    if not metrics:
        raise ValueError("metrics must name at least one metric")
    unknown = sorted(set(metrics) - set(METRIC_NAMES))
    if unknown:
        raise ValueError(f"unknown metrics: {unknown}; choose from {METRIC_NAMES}")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int):
        raise TypeError(f"n_resamples must be an integer, got {n_resamples!r}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must lie in (0, 1), got {level}")


def group_codes(groups: ArrayLike, n_rows: int) -> tuple[np.ndarray, int]:
    """Integer code of the group of every row, and the number of groups.

    Raises
    ------
    ValueError
        If ``groups`` is not aligned with the rows, has missing labels or
        holds fewer than two groups.
    """
    labels = pd.Series(np.asarray(groups, dtype=object).ravel())
    if len(labels) != n_rows:
        raise ValueError(
            f"groups has {len(labels)} labels for {n_rows} rows; they must align"
        )
    if labels.isna().any():
        raise ValueError("groups must not contain missing labels")
    codes, uniques = pd.factorize(labels)
    if len(uniques) < 2:
        raise ValueError("the bootstrap needs at least two title groups")
    return codes, len(uniques)


def _differences(
    true: np.ndarray,
    champion: np.ndarray,
    challenger: np.ndarray,
    rows: np.ndarray,
    metrics: tuple[str, ...],
) -> list[float]:
    a = regression_metrics(true[rows], champion[rows], metrics)
    b = regression_metrics(true[rows], challenger[rows], metrics)
    return [b[name] - a[name] for name in metrics]


def _summary(
    observed_a: dict[str, float],
    observed_b: dict[str, float],
    replicates: pd.DataFrame,
    level: float,
) -> pd.DataFrame:
    tail = (1.0 - level) / 2.0
    rows = {}
    for name in replicates.columns:
        values = replicates[name].to_numpy()
        values = values[np.isfinite(values)]
        n_valid = values.size
        if n_valid:
            lower, upper = np.quantile(values, [tail, 1.0 - tail])
            better = values > 0 if name in GREATER_IS_BETTER else values < 0
            share = float(better.mean())
        else:
            lower = upper = share = np.nan
        rows[name] = {
            "champion": observed_a[name],
            "challenger": observed_b[name],
            "difference": observed_b[name] - observed_a[name],
            "std_error": float(np.std(values, ddof=1)) if n_valid > 1 else np.nan,
            "lower": float(lower),
            "upper": float(upper),
            "share_better": share,
            "n_replicates": n_valid,
        }
    table = pd.DataFrame.from_dict(rows, orient="index").loc[
        :, list(COMPARISON_COLUMNS)
    ]
    table.index.name = "metric"
    return table


def paired_bootstrap(
    y_true: ArrayLike,
    champion: ArrayLike,
    challenger: ArrayLike,
    groups: ArrayLike,
    *,
    metrics: Sequence[str] = BOOTSTRAP_METRICS,
    n_resamples: int = 2000,
    level: float = 0.95,
    seed: int | None = 0,
) -> BootstrapComparison:
    """Bootstrap holdout metric differences of two models over title groups.

    Parameters
    ----------
    y_true : array-like of float
        Observed sales on the original scale.
    champion, challenger : array-like of float
        Predicted sales of the served model and of the candidate, aligned
        with ``y_true``.
    groups : array-like
        Title group of every row; rows of a group are resampled together.
    metrics : sequence of str, optional
        Names from :data:`vgsales.evaluation.metrics.METRIC_NAMES`.
    n_resamples : int, default 2000
        Number of bootstrap replicates.
    level : float, default 0.95
        Confidence level of the percentile intervals.
    seed : int or None, default 0
        Seed of the resampling.

    Returns
    -------
    BootstrapComparison
        Holdout scores, differences and their bootstrap distribution.

    Raises
    ------
    ValueError
        If the inputs are misaligned, empty or not finite, a metric is
        unknown, the settings are out of range, or there are fewer than two
        groups.
    TypeError
        If ``n_resamples`` is not an integer.
    """
    metrics = tuple(metrics)
    _check_settings(metrics, n_resamples, float(level))
    observed_a = regression_metrics(y_true, champion, metrics)
    observed_b = regression_metrics(y_true, challenger, metrics)
    true = np.asarray(y_true, dtype=np.float64).ravel()
    a = np.asarray(champion, dtype=np.float64).ravel()
    b = np.asarray(challenger, dtype=np.float64).ravel()
    codes, n_groups = group_codes(groups, true.size)

    rng = np.random.default_rng(seed)
    index = np.arange(true.size)
    uniform = np.full(n_groups, 1.0 / n_groups)
    draws = np.empty((n_resamples, len(metrics)))
    for k in range(n_resamples):
        counts = rng.multinomial(n_groups, uniform)
        rows = np.repeat(index, counts[codes])
        draws[k] = _differences(true, a, b, rows, metrics)
    replicates = pd.DataFrame(draws, columns=list(metrics))
    replicates.index.name = "replicate"
    return BootstrapComparison(
        table=_summary(observed_a, observed_b, replicates, float(level)),
        replicates=replicates,
        level=float(level),
        n_rows=int(true.size),
        n_groups=n_groups,
    )
