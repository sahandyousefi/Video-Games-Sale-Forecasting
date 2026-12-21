r"""Conformal intervals with coverage over overlapping groups.

Mondrian intervals (:mod:`vgsales.models.mondrian`) guarantee coverage within
the categories of one partition. The questions asked of a forecast concern
groups that overlap: a genre, a console generation and a range of the point
forecast each partition the releases, and a release belongs to one group of
each. Gibbs, Cherian and Candès (2023) obtain coverage over every group of such
a collection by fitting the conformal threshold as a quantile regression of the
scores on the group indicators.

Let :math:`\Phi(x) \in \{0, 1\}^p` hold an intercept and the indicators of the
groups of :math:`x`, :math:`s_i = |z_i - \hat\mu(x_i)|` the scores of the
calibration rows :math:`i = 1, \dots, n`, :math:`\tau = 1 - \alpha` and
:math:`\ell_\tau(r) = \max\{\tau r, (\tau - 1) r\}` the pinball loss. For a new
row :math:`x` with an imputed score :math:`S`, let :math:`\hat\beta_S` minimize

.. math::

    \sum_{i=1}^n \ell_\tau\bigl(s_i - \Phi(x_i)^\top \beta\bigr)
    + \ell_\tau\bigl(S - \Phi(x)^\top \beta\bigr).

The interval contains the values of :math:`z` whose score satisfies
:math:`S \le \Phi(x)^\top \hat\beta_S`. If the calibration rows and the new row
are exchangeable, it covers :math:`z` with probability at least
:math:`1 - \alpha` conditionally on :math:`x \in G`, for every group :math:`G`
whose indicator is a column of :math:`\Phi`, and marginally through the
intercept.

The set of such :math:`S` is an interval :math:`(-\infty, \hat q(x)]`. As
:math:`\ell_\tau(r) \ge \tau r` with equality for :math:`r \ge 0`, a minimizer
:math:`\hat\beta` of the objective with the last term replaced by
:math:`-\tau \Phi(x)^\top \beta` also minimizes the objective for every
:math:`S \ge \Phi(x)^\top \hat\beta`, so :math:`\hat q(x) = \Phi(x)^\top
\hat\beta`, up to ties between minimizers. The coefficients are the multipliers
of the equality constraints of the dual linear program

.. math::

    \max_{\eta} \sum_{i=1}^n \eta_i s_i
    \quad \text{subject to} \quad
    \sum_{i=1}^n \eta_i \Phi(x_i) = -\tau \Phi(x), \quad
    \tau - 1 \le \eta_i \le \tau,

with :math:`p` constraints, solved once for every distinct pattern
:math:`\Phi(x)` of the rows to predict. When the program is infeasible the
threshold is infinite; the interval then uses the largest calibration score,
as the weighted method of :mod:`vgsales.models.weighted_conformal` does, and
the guarantee does not apply to that row. With the intercept only,
:math:`\hat q` is the split conformal quantile; with the indicators of one
partition, it is the Mondrian quantile of the category of :math:`x`.

A group receives an indicator when it has at least ``min_group_size``
calibration rows and the :math:`\lceil 1 / \alpha - 1 \rceil` that its
conformal quantile requires; its rows otherwise count towards the intercept
only. The ranges of the point forecast are bins whose edges are quantiles of
the point forecasts of the proper training rows, so they do not depend on the
calibration rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import linprog
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from vgsales.models.conformal import SplitConformalRegressor, min_calibration_size
from vgsales.models.mondrian import category_keys

__all__ = [
    "DIAGNOSTICS",
    "FORECAST_GROUP",
    "INTERCEPT",
    "GroupConformalRegressor",
    "group_quantile",
]

INTERCEPT: Final = "all"
FORECAST_GROUP: Final = "forecast"
DIAGNOSTICS: Final = (
    "n_calibration",
    "n_groups",
    "threshold_spread",
    "unbounded_share",
)
_INFEASIBLE: Final = 2


def group_quantile(
    design: ArrayLike, scores: ArrayLike, pattern: ArrayLike, alpha: float
) -> float:
    r"""Conformal threshold :math:`\hat q(x)` of one pattern of group indicators.

    Parameters
    ----------
    design : array-like of shape (n, p)
        Group indicators :math:`\Phi(x_i)` of the calibration rows.
    scores : array-like of shape (n,)
        Calibration scores :math:`s_i`.
    pattern : array-like of shape (p,)
        Group indicators :math:`\Phi(x)` of the new row.
    alpha : float
        Nominal miscoverage in (0, 1).

    Returns
    -------
    float
        The threshold, infinite when the calibration rows cannot support the
        level in the groups of the pattern.

    Raises
    ------
    ValueError
        If the shapes disagree or the scores are not finite.
    RuntimeError
        If the solver fails for another reason.
    """
    min_calibration_size(alpha)
    tau = 1.0 - float(alpha)
    phi = np.asarray(design, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    target = np.asarray(pattern, dtype=np.float64)
    if phi.ndim != 2 or s.shape != (phi.shape[0],) or target.shape != (phi.shape[1],):
        raise ValueError("design, scores and pattern have inconsistent shapes")
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    result = linprog(
        -s,
        A_eq=phi.T,
        b_eq=-tau * target,
        bounds=(tau - 1.0, tau),
        method="highs",
    )
    if result.status == _INFEASIBLE:
        return float("inf")
    if result.status != 0:
        raise RuntimeError(f"the quantile regression failed: {result.message}")
    # The multipliers are the derivatives of the optimal value with respect to
    # the right-hand side, which equal minus the regression coefficients.
    return float(-target @ result.eqlin.marginals)


class GroupConformalRegressor(SplitConformalRegressor):
    """Split conformal intervals with coverage over overlapping groups.

    Parameters
    ----------
    estimator : estimator
        Unfitted point regressor that takes the pre-release feature frame and
        the modelling-scale target.
    alpha : float, default 0.1
        Nominal miscoverage of the interval in every group.
    calibration_years : int, default 2
        Number of latest release years of the training rows that form the
        calibration set.
    by : sequence of str, default ("genre", "platform_generation")
        Columns whose categories form groups; each column partitions the
        releases, and the partitions overlap.
    forecast_bins : int, default 0
        Number of ranges of the point forecast that form further groups; zero
        adds none.
    min_group_size : int, default 50
        Minimum number of calibration rows of a group with an indicator.

    Attributes
    ----------
    estimator_, scores_, quantile_, calibration_years_, n_train_, n_calibration_
        As for :class:`vgsales.models.conformal.SplitConformalRegressor`;
        ``quantile_`` is the split conformal quantile of all scores.
    forecast_edges_ : numpy.ndarray
        Inner edges of the ranges of the point forecast, empty without them.
    groups_ : pandas.MultiIndex
        Column and category of every indicator after the intercept.
    group_sizes_ : pandas.Series
        Calibration rows of every group present in the calibration set,
        indexed by column and category.
    design_ : numpy.ndarray
        Intercept and indicators of the calibration rows.
    """

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        alpha: float = 0.1,
        calibration_years: int = 2,
        by: Sequence[str] = ("genre", "platform_generation"),
        forecast_bins: int = 0,
        min_group_size: int = 50,
    ) -> None:
        super().__init__(
            estimator=estimator, alpha=alpha, calibration_years=calibration_years
        )
        self.by = by
        self.forecast_bins = forecast_bins
        self.min_group_size = min_group_size

    def _check_group_params(self) -> None:
        if isinstance(self.by, str):
            raise ValueError("by must be a sequence of column names")
        if len(set(self.by)) != len(list(self.by)):
            raise ValueError("by must not repeat a column")
        if FORECAST_GROUP in self.by:
            raise ValueError(f"'{FORECAST_GROUP}' is reserved for the forecast ranges")
        for name in ("forecast_bins", "min_group_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.forecast_bins == 1:
            raise ValueError("forecast_bins must be 0 or at least 2")
        if self.min_group_size < 1:
            raise ValueError("min_group_size must be a positive integer")

    def _fit_auxiliary(self, X: pd.DataFrame, z: np.ndarray) -> None:
        if self.forecast_bins == 0:
            self.forecast_edges_ = np.empty(0)
            return
        levels = np.linspace(0.0, 1.0, self.forecast_bins + 1)[1:-1]
        self.forecast_edges_ = np.unique(
            np.quantile(self.estimator_.predict(X), levels)
        )

    def memberships(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return the category of each row of ``X`` in every partition.

        Returns
        -------
        pandas.DataFrame
            One column per column of ``by`` and, with forecast ranges, a column
            ``forecast`` with the range of the point forecast, numbered from 1.
        """
        check_is_fitted(self, "forecast_edges_")
        columns = {column: category_keys(X, [column]) for column in self.by}
        if self.forecast_bins:
            ranges = np.searchsorted(self.forecast_edges_, self.predict(X), "right")
            columns[FORECAST_GROUP] = np.array([f"{k + 1}" for k in ranges], object)
        return pd.DataFrame(columns, index=X.index)

    def _indicators(self, X: pd.DataFrame) -> np.ndarray:
        frame = self.memberships(X)
        columns = [np.ones(len(X))]
        for column, category in self.groups_:
            columns.append((frame[column].to_numpy() == category).astype(np.float64))
        return np.column_stack(columns)

    def _calibrate(self, X: pd.DataFrame) -> None:
        frame = self.memberships(X)
        counts = {
            (column, category): int(n)
            for column in frame
            for category, n in frame[column].value_counts().sort_index().items()
        }
        index = pd.MultiIndex.from_arrays(
            [[c for c, _ in counts], [k for _, k in counts]],
            names=["column", "category"],
        )
        sizes = pd.Series(list(counts.values()), index=index, dtype=np.int64)
        sizes = sizes.rename("n_calibration")
        minimum = max(self.min_group_size, min_calibration_size(self.alpha))
        self.group_sizes_ = sizes
        self.groups_ = sizes.index[sizes.to_numpy() >= minimum]
        self.design_ = self._indicators(X)

    def fit(self, X: pd.DataFrame, y: ArrayLike) -> GroupConformalRegressor:
        """Fit the point model and record the groups of the calibration rows.

        Parameters
        ----------
        X : pandas.DataFrame
            Pre-release feature frame with ``release_year`` and the columns of
            ``by`` (or ``console`` for the derived platform columns).
        y : array-like of float
            Target on the modelling scale.

        Returns
        -------
        GroupConformalRegressor
            The fitted estimator.
        """
        self._check_group_params()
        # Fails on missing grouping columns before the point model is fitted.
        for column in self.by:
            category_keys(X.head(1), [column])
        super().fit(X, y)
        return self

    def interval_quantiles(self, X: pd.DataFrame) -> np.ndarray:
        r"""Return the threshold :math:`\hat q(x)` of each row of ``X``.

        Infinite thresholds are returned as they are; :meth:`predict_interval`
        replaces them by the largest calibration score.
        """
        check_is_fitted(self, "design_")
        patterns = self._indicators(X)
        unique, inverse = np.unique(patterns, axis=0, return_inverse=True)
        thresholds = np.array(
            [
                group_quantile(self.design_, self.scores_, pattern, self.alpha)
                for pattern in unique
            ]
        )
        return thresholds[np.ravel(inverse)]

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper bounds on the modelling scale.

        A row whose threshold is infinite receives the largest calibration
        score, which keeps its bounds finite but voids the guarantee for it.
        """
        center = self.predict(X)
        half_width = np.minimum(self.interval_quantiles(X), self.scores_.max())
        return center - half_width, center + half_width

    def interval_diagnostics(self, X: pd.DataFrame) -> dict[str, float]:
        """Summarise the groups and thresholds of the forecast batch ``X``.

        Returns
        -------
        dict of str to float
            The keys of :data:`DIAGNOSTICS`: the number of calibration rows, the
            number of groups with an indicator, the ratio of the 90th to the
            10th percentile of the finite thresholds over the batch, and the
            share of rows whose threshold is infinite. The last two are NaN for
            an empty batch.
        """
        check_is_fitted(self, "design_")
        out = {
            "n_calibration": float(self.n_calibration_),
            "n_groups": float(len(self.groups_)),
            "threshold_spread": float("nan"),
            "unbounded_share": float("nan"),
        }
        if not len(X):
            return out
        thresholds = self.interval_quantiles(X)
        finite = thresholds[np.isfinite(thresholds)]
        if finite.size:
            low, high = np.quantile(finite, [0.1, 0.9])
            out["threshold_spread"] = float(high / low) if low > 0 else float("inf")
        out["unbounded_share"] = float(np.mean(np.isinf(thresholds)))
        return out

    def at_level(self, level: float) -> GroupConformalRegressor:
        """Not supported: the served bundle does not offer these intervals."""
        raise NotImplementedError(
            "working levels apply to the conformal, mondrian and normalized "
            "intervals of the bundle"
        )

    def calibration_table(self) -> pd.DataFrame:
        """Tabulate the groups of the calibration set.

        Returns
        -------
        pandas.DataFrame
            One row per group present in the calibration set, indexed by
            ``column`` and ``category``, with ``n_calibration`` and
            ``indicator`` (True when the group has its own indicator).
        """
        check_is_fitted(self, "design_")
        return pd.DataFrame(
            {
                "n_calibration": self.group_sizes_.to_numpy(),
                "indicator": self.group_sizes_.index.isin(self.groups_),
            },
            index=self.group_sizes_.index,
        )
