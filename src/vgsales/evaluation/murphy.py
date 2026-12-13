r"""Murphy diagrams and forecast dominance for quantile forecasts.

A scoring function :math:`S(x, y)` is consistent for the
:math:`\alpha`-quantile when the expected score is minimized by the true
quantile. Under mild regularity conditions the consistent scoring functions
are the generalized piecewise linear functions

.. math::

    S(x, y) = \big(\mathbb{1}\{y < x\} - \alpha\big)\big(g(x) - g(y)\big)

with :math:`g` non-decreasing (Gneiting, 2011). The pinball loss
:math:`\rho_\alpha(y - x)` takes :math:`g(x) = x`, and the newsvendor cost
of :mod:`vgsales.evaluation.decisions` is a multiple of it in units. Two
quantity rules can be ranked differently by different members of the class.
Ehm et al. (2016) show that every member is a mixture
:math:`S = \int S_{\alpha, \theta} \, \mathrm{d}H(\theta)`, with
:math:`H \ge 0`, of the elementary scores

.. math::

    S_{\alpha, \theta}(x, y) = \big(\mathbb{1}\{y < x\} - \alpha\big)
        \big(\mathbb{1}\{\theta < x\} - \mathbb{1}\{\theta < y\}\big),
    \qquad \theta \in \mathbb{R}.

With :math:`H` the Lebesgue measure the mixture is the pinball loss, so the
mean elementary score

.. math::

    \bar S(\theta) = \frac{1}{n} \sum_{i=1}^{n} S_{\alpha, \theta}(x_i, y_i)

integrates over :math:`\theta` to the mean pinball loss. The Murphy diagram
plots :math:`\bar S` against :math:`\theta` for each forecast. When the
curve of forecast :math:`A` lies on or below that of :math:`B` at every
threshold, :math:`A` scores no worse than :math:`B` under every consistent
scoring function for the :math:`\alpha`-quantile on this sample: it
dominates :math:`B`. When the curves cross, the ranking depends on the
weight that the scoring function gives to each range of thresholds.

The elementary scores depend on :math:`x`, :math:`y` and :math:`\theta`
through their order only. For an increasing map :math:`h`, the diagram of
:math:`h(x_i), h(y_i)` at :math:`h(\theta)` equals the diagram of
:math:`x_i, y_i` at :math:`\theta`. Dominance in units and on the
:math:`\log(1 + y)` scale are therefore the same statement, and the
diagram is drawn with thresholds spaced evenly on the log scale. Only the
integral changes with the scale: against :math:`\mathrm{d}\theta` in units
it is the pinball loss in units.

:math:`\bar S` is piecewise constant, with jumps at the forecasts and
observations, and zero below the smallest and from the largest of them.
:func:`murphy_integral` and :func:`murphy_dominance` therefore evaluate it
exactly at these points rather than on a grid. The diagram describes one
sample; dominance on it is an empirical statement, not a test.

References
----------
Ehm, W., Gneiting, T., Jordan, A. and Krüger, F. (2016). Of quantiles and
expectiles: consistent scoring functions, Choquet representations and
forecast rankings. Journal of the Royal Statistical Society: Series B,
78(3), 505-562.

Gneiting, T. (2011). Making and evaluating point forecasts. Journal of the
American Statistical Association, 106(494), 746-762.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

THRESHOLD: Final = "threshold"
DOMINANCE_TOL: Final = 1e-9


def _check_level(level: float) -> float:
    if isinstance(level, bool) or not isinstance(level, int | float):
        raise TypeError(f"level must be a number, got {level!r}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must lie strictly between 0 and 1, got {level}")
    return float(level)


def _check_pair(forecast: ArrayLike, y_true: ArrayLike) -> tuple[np.ndarray, ...]:
    x = np.asarray(forecast, dtype=np.float64).ravel()
    y = np.asarray(y_true, dtype=np.float64).ravel()
    if x.shape != y.shape or x.size == 0:
        raise ValueError("forecast and y_true must be non-empty and of equal length")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("forecast and y_true must be finite")
    return x, y


def _exceedance_sums(
    values: np.ndarray, weights: np.ndarray, thresholds: np.ndarray
) -> np.ndarray:
    """Sum of the weights of the values above each threshold."""
    order = np.argsort(values, kind="stable")
    cumulative = np.concatenate([[0.0], np.cumsum(weights[order])])
    at_or_below = np.searchsorted(values[order], thresholds, side="right")
    return cumulative[-1] - cumulative[at_or_below]


def murphy_curve(
    forecast: ArrayLike, y_true: ArrayLike, level: float, thresholds: ArrayLike
) -> np.ndarray:
    """Mean elementary quantile score at each threshold.

    Parameters
    ----------
    forecast : array-like of float
        Quantile forecasts :math:`x_i`.
    y_true : array-like of float
        Observations :math:`y_i`, on the scale of the forecasts.
    level : float
        Quantile level :math:`\\alpha` in (0, 1).
    thresholds : array-like of float
        Thresholds :math:`\\theta`.

    Returns
    -------
    numpy.ndarray
        :math:`\\bar S(\\theta)` for every threshold, non-negative.
    """
    alpha = _check_level(level)
    x, y = _check_pair(forecast, y_true)
    theta = np.asarray(thresholds, dtype=np.float64).ravel()
    if not np.isfinite(theta).all():
        raise ValueError("thresholds must be finite")
    # S = c_i (1{theta < x_i} - 1{theta < y_i}) with c_i = 1{y_i < x_i} - alpha.
    c = (y < x).astype(np.float64) - alpha
    above_x = _exceedance_sums(x, c, theta)
    above_y = _exceedance_sums(y, c, theta)
    return np.maximum((above_x - above_y) / x.size, 0.0)


def breakpoints(*arrays: ArrayLike) -> np.ndarray:
    """Sorted distinct values of the given arrays, where a Murphy curve jumps."""
    if not arrays:
        raise ValueError("at least one array is required")
    values = [np.asarray(a, dtype=np.float64).ravel() for a in arrays]
    return np.unique(np.concatenate(values))


def murphy_integral(forecast: ArrayLike, y_true: ArrayLike, level: float) -> float:
    """Exact integral of the Murphy curve over all thresholds.

    The curve is constant between consecutive breakpoints and zero outside
    their range, so the integral is a finite sum. It equals the mean pinball
    loss :math:`\\frac{1}{n} \\sum_i \\rho_\\alpha(y_i - x_i)`.

    Returns
    -------
    float
        :math:`\\int \\bar S(\\theta) \\, \\mathrm{d}\\theta`.
    """
    x, y = _check_pair(forecast, y_true)
    points = breakpoints(x, y)
    if points.size < 2:
        return 0.0
    values = murphy_curve(x, y, level, points[:-1])
    return float(np.sum(values * np.diff(points)))


def murphy_thresholds(
    values: ArrayLike, n_thresholds: int = 200, log_scale: bool = True
) -> np.ndarray:
    """Grid of thresholds over the range of forecasts and observations.

    Parameters
    ----------
    values : array-like of float
        Forecasts and observations whose range the grid spans.
    n_thresholds : int, default 200
        Number of thresholds, at least 2.
    log_scale : bool, default True
        Space the thresholds evenly in :math:`\\log(1 + \\theta)`, which
        suits non-negative, heavy-tailed sales; otherwise evenly in
        :math:`\\theta`.

    Returns
    -------
    numpy.ndarray of shape (n_thresholds,)
        Increasing thresholds from the smallest to the largest value.
    """
    if isinstance(n_thresholds, bool) or not isinstance(n_thresholds, int):
        raise TypeError(f"n_thresholds must be an integer, got {n_thresholds!r}")
    if n_thresholds < 2:
        raise ValueError("n_thresholds must be >= 2")
    points = np.asarray(values, dtype=np.float64).ravel()
    if points.size == 0 or not np.isfinite(points).all():
        raise ValueError("values must be non-empty and finite")
    low, high = float(points.min()), float(points.max())
    if not log_scale:
        return np.linspace(low, high, n_thresholds)
    if low <= -1.0:
        raise ValueError("values must exceed -1 for thresholds on the log scale")
    return np.expm1(np.linspace(np.log1p(low), np.log1p(high), n_thresholds))


def murphy_table(
    forecasts: Mapping[str, ArrayLike],
    y_true: ArrayLike,
    level: float,
    thresholds: ArrayLike,
) -> pd.DataFrame:
    """Murphy curves of several forecasts of the same observations.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``threshold``, with one column of :math:`\\bar S` per
        forecast, in the order of ``forecasts``.
    """
    if not forecasts:
        raise ValueError("forecasts must not be empty")
    theta = np.asarray(thresholds, dtype=np.float64).ravel()
    table = pd.DataFrame(
        {
            name: murphy_curve(forecast, y_true, level, theta)
            for name, forecast in forecasts.items()
        },
        index=pd.Index(theta, name=THRESHOLD),
    )
    return table


@dataclass(frozen=True)
class MurphyDominance:
    """Comparison of two quantile forecasts over all elementary scores.

    Attributes
    ----------
    level : float
        Quantile level.
    n : int
        Number of observations.
    a_dominates, b_dominates : bool
        Whether the curve of one forecast lies on or below the other at
        every threshold. Both hold when the curves coincide; neither holds
        when they cross.
    max_excess_a, max_excess_b : float
        Largest amount by which the curve of A exceeds that of B, and of B
        that of A, over all thresholds; zero for a dominating forecast.
    integral_a, integral_b : float
        Mean pinball loss of each forecast, the integral of its curve.
    """

    level: float
    n: int
    a_dominates: bool
    b_dominates: bool
    max_excess_a: float
    max_excess_b: float
    integral_a: float
    integral_b: float

    def to_dict(self) -> dict[str, float | bool]:
        """Return the fields as a flat dictionary."""
        return asdict(self)


def murphy_dominance(
    forecast_a: ArrayLike,
    forecast_b: ArrayLike,
    y_true: ArrayLike,
    level: float,
    tol: float = DOMINANCE_TOL,
) -> MurphyDominance:
    """Check whether one forecast dominates the other at ``level``.

    The difference of the two curves is constant between the breakpoints of
    both forecasts and the observations, so it is evaluated exactly at
    each of them.

    Parameters
    ----------
    forecast_a, forecast_b : array-like of float
        Two quantile forecasts of ``y_true`` at ``level``.
    y_true : array-like of float
        Observations.
    level : float
        Quantile level in (0, 1).
    tol : float, default 1e-9
        Excess of a curve over the other ignored as rounding error.

    Returns
    -------
    MurphyDominance
        Dominance flags, the largest excess of each curve and the integrals.
    """
    if not tol >= 0:
        raise ValueError("tol must be non-negative")
    a, y = _check_pair(forecast_a, y_true)
    b, _ = _check_pair(forecast_b, y_true)
    points = breakpoints(a, b, y)
    difference = murphy_curve(a, y, level, points) - murphy_curve(b, y, level, points)
    excess_a = max(float(difference.max()), 0.0)
    excess_b = max(float(-difference.min()), 0.0)
    return MurphyDominance(
        level=_check_level(level),
        n=int(y.size),
        a_dominates=excess_a <= tol,
        b_dominates=excess_b <= tol,
        max_excess_a=excess_a,
        max_excess_b=excess_b,
        integral_a=murphy_integral(a, y, level),
        integral_b=murphy_integral(b, y, level),
    )
