r"""Adaptive conformal inference: a working level corrected after each step.

Split conformal intervals use the nominal miscoverage :math:`\alpha` in
every forecast year. When the nonconformity scores of the years being
forecast are larger (or smaller) than those of the calibration years, the
realized coverage moves away from :math:`1 - \alpha` and stays there for as
long as the shift persists. Adaptive conformal inference (Gibbs and
Candès, 2021) keeps a working level :math:`\alpha_t` and corrects it after
every step from the coverage that was realized.

Let :math:`t = 1, \dots, T` index consecutive forecast steps, here blocks
of release years, and :math:`s_{t,(1)} \le \dots \le s_{t,(n_t)}` the
sorted calibration scores available at step :math:`t`. The quantile at the
working level is

.. math::

    \hat q_t(\alpha_t) = \begin{cases}
        +\infty & k_t > n_t, \\
        s_{t,(k_t)} & 1 \le k_t \le n_t, \\
        -\infty & k_t < 1,
    \end{cases}
    \qquad k_t = \lceil (n_t + 1)(1 - \alpha_t) \rceil,

which equals the split conformal quantile of
:func:`vgsales.models.conformal.conformal_quantile` for
:math:`\alpha_t \in (0, 1)` whenever the rank exists. A level
:math:`\alpha_t \le 0` gives the whole real line and a level
:math:`\alpha_t \ge 1` the empty set. After the outcomes of step :math:`t`
are observed, with :math:`\mathrm{err}_t` the share of its rows outside
their intervals, the level is updated by

.. math::

    \alpha_{t+1} = \alpha_t + \gamma (\alpha - \mathrm{err}_t),

with step size :math:`\gamma \ge 0`. Undercoverage in one year lowers the
working level and widens the intervals of the next year. With
:math:`\gamma = 0` the level stays at :math:`\alpha` and the method reduces
to split conformal prediction.

A served interval needs finite bounds, so :func:`served_quantile` keeps the
rank within :math:`[1, n_t]`: the largest calibration score replaces the
whole real line and the smallest one replaces the empty set. The level
recursion itself is unchanged, and the steps at which the rank was clipped
are flagged, since the served interval then differs from the one the method
prescribes.

Gibbs and Candès (2021) update after every observation. Here the sales of
all releases of a year are observed together, so :math:`\mathrm{err}_t` is
the miscoverage rate of the block rather than an indicator. Their argument
carries over: since a level below zero covers every row and a level above
one covers none, :math:`\alpha_t \in [-\gamma, 1 + \gamma]` for all
:math:`t` when :math:`\alpha_1 \in [0, 1]`. Summing the updates gives, for
any sequence of data,

.. math::

    \left| \frac{1}{T} \sum_{t=1}^{T} \mathrm{err}_t - \alpha \right|
        \le \frac{\max\{\alpha_1, 1 - \alpha_1\} + \gamma}{\gamma T},

without assumptions on the distribution of the scores. The bound refers to
the mean of the yearly miscoverage rates, which weights every year equally
whatever its number of releases, and it shrinks as :math:`1 / T`. With the
few release years of a validation design it is loose; the realized
deviation is reported next to it. A large :math:`\gamma` reacts quickly to
a shift but makes the level, and the interval width, fluctuate from year to
year; a small one behaves like split conformal prediction over short
horizons.

References
----------
Gibbs, I. and Candès, E. (2021). Adaptive conformal inference under
distribution shift. Advances in Neural Information Processing Systems 34.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike


def _check_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha}")
    return float(alpha)


def _check_gamma(gamma: float) -> float:
    if isinstance(gamma, bool) or not 0.0 <= float(gamma) < math.inf:
        raise ValueError(f"gamma must be a finite number >= 0, got {gamma}")
    return float(gamma)


def _sorted_scores(scores: ArrayLike, level: float) -> tuple[np.ndarray, int]:
    """Sorted scores and the rank of the conformal quantile at ``level``."""
    values = np.sort(np.asarray(scores, dtype=np.float64))
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("scores must be a non-empty one-dimensional finite array")
    if not math.isfinite(level):
        raise ValueError(f"level must be finite, got {level}")
    # Rounding guards against products such as 20 * 0.9 landing just above 18.
    rank = math.ceil(round((values.size + 1) * (1.0 - float(level)), 9))
    return values, rank


def adaptive_quantile(scores: ArrayLike, level: float) -> float:
    """Conformal quantile of calibration scores at any working level.

    Parameters
    ----------
    scores : array-like of float
        Nonconformity scores of the calibration rows.
    level : float
        Working miscoverage :math:`\\alpha_t`, any finite number.

    Returns
    -------
    float
        The :math:`\\lceil (n + 1)(1 - \\alpha_t) \\rceil`-th smallest score,
        ``inf`` when the rank exceeds the number of scores and ``-inf``
        (the empty set) when it is below one.

    Raises
    ------
    ValueError
        If the scores are empty or not finite, or ``level`` is not finite.
    """
    values, rank = _sorted_scores(scores, level)
    if rank > values.size:
        return math.inf
    if rank < 1:
        return -math.inf
    return float(values[rank - 1])


def served_quantile(scores: ArrayLike, level: float) -> tuple[float, bool]:
    """Conformal quantile at a working level, with the rank kept within the scores.

    Parameters
    ----------
    scores : array-like of float
        Nonconformity scores of the calibration rows.
    level : float
        Working miscoverage :math:`\\alpha_t`, any finite number.

    Returns
    -------
    quantile : float
        The score of rank :math:`\\min\\{\\max\\{k_t, 1\\}, n\\}`, equal to
        :func:`adaptive_quantile` whenever that is finite.
    capped : bool
        True when the rank was clipped, that is when :func:`adaptive_quantile`
        gives the whole real line or the empty set.

    Raises
    ------
    ValueError
        If the scores are empty or not finite, or ``level`` is not finite.
    """
    values, rank = _sorted_scores(scores, level)
    clipped = min(max(rank, 1), values.size)
    return float(values[clipped - 1]), clipped != rank


def update_level(level: float, alpha: float, miscoverage: float, gamma: float) -> float:
    """One step of the level update :math:`\\alpha_t + \\gamma (\\alpha - err_t)`.

    Parameters
    ----------
    level : float
        Working level :math:`\\alpha_t` of the step just observed.
    alpha : float
        Nominal miscoverage in (0, 1).
    miscoverage : float
        Share :math:`err_t` of the rows of the step outside their intervals.
    gamma : float
        Step size, at least zero.

    Returns
    -------
    float
        Working level of the next step.
    """
    alpha = _check_alpha(alpha)
    gamma = _check_gamma(gamma)
    if not 0.0 <= miscoverage <= 1.0:
        raise ValueError(f"miscoverage must lie in [0, 1], got {miscoverage}")
    return float(level) + gamma * (alpha - float(miscoverage))


def long_run_bound(initial: float, gamma: float, n_steps: int) -> float:
    """Bound on the deviation of the mean miscoverage from the nominal level.

    Parameters
    ----------
    initial : float
        Initial working level :math:`\\alpha_1` in [0, 1].
    gamma : float
        Step size; the bound is infinite for ``gamma = 0``.
    n_steps : int
        Number of steps :math:`T`.

    Returns
    -------
    float
        :math:`(\\max\\{\\alpha_1, 1 - \\alpha_1\\} + \\gamma) / (\\gamma T)`.
    """
    gamma = _check_gamma(gamma)
    if not 0.0 <= initial <= 1.0:
        raise ValueError(f"initial must lie in [0, 1], got {initial}")
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError(f"n_steps must be a positive integer, got {n_steps}")
    if gamma == 0.0:
        return math.inf
    return (max(initial, 1.0 - initial) + gamma) / (gamma * n_steps)


class AdaptiveLevel:
    """Working level of adaptive conformal inference, updated step by step.

    Parameters
    ----------
    alpha : float
        Nominal miscoverage in (0, 1).
    gamma : float
        Step size of the update, at least zero.
    initial : float, optional
        Initial working level in [0, 1]; defaults to ``alpha``.

    Attributes
    ----------
    level : float
        Working level of the next step.
    history : list of float
        Working levels of the steps observed so far, in order.
    miscoverage : list of float
        Realized miscoverage of those steps.
    """

    def __init__(
        self, alpha: float, gamma: float, initial: float | None = None
    ) -> None:
        self.alpha = _check_alpha(alpha)
        self.gamma = _check_gamma(gamma)
        start = self.alpha if initial is None else float(initial)
        if not 0.0 <= start <= 1.0:
            raise ValueError(f"initial must lie in [0, 1], got {initial}")
        self.initial = start
        self.level = start
        self.history: list[float] = []
        self.miscoverage: list[float] = []

    def quantile(self, scores: ArrayLike) -> float:
        """Conformal quantile of ``scores`` at the current working level."""
        return adaptive_quantile(scores, self.level)

    def update(self, miscoverage: float) -> float:
        """Record the miscoverage of the current step and move to the next one.

        Returns
        -------
        float
            Working level of the next step.
        """
        new = update_level(self.level, self.alpha, miscoverage, self.gamma)
        self.history.append(self.level)
        self.miscoverage.append(float(miscoverage))
        self.level = new
        return new

    def bound(self) -> float:
        """Long-run bound of :func:`long_run_bound` after the steps so far."""
        if not self.history:
            raise ValueError("no step has been observed yet")
        return long_run_bound(self.initial, self.gamma, len(self.history))

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(alpha={self.alpha}, gamma={self.gamma}, "
            f"level={self.level:.4f}, steps={len(self.history)})"
        )
