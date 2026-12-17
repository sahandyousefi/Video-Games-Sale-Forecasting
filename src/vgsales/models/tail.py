r"""Generalized Pareto model of the upper tail of calibration scores.

The conformal predictive distribution
(:mod:`vgsales.models.conformal_distribution`) describes its scores by their
empirical distribution. Beyond the largest of :math:`n` scores it only states
that the exceedance probability lies between 0 and :math:`1 / (n + 1)`, and the
scores just below it are few. Extreme value theory gives a parametric form for
this region. For a wide class of distributions the excess over a threshold
:math:`u` is approximately generalized Pareto when :math:`u` is high (Balkema
and de Haan, 1974; Pickands, 1975),

.. math::

    P(E - u > w \mid E > u) \approx S(w) =
    \begin{cases}
        (1 + \xi w / \beta)^{-1/\xi}, & \xi \ne 0, \\
        e^{-w / \beta}, & \xi = 0,
    \end{cases}

with scale :math:`\beta > 0` and shape :math:`\xi`. McNeil and Frey (2000)
apply the model to the standardized residuals of a fitted forecasting model,
as is done here.

**The shape on the log scale.** The scores are residuals of :math:`z = \log(1 +
y)`, divided by a scale. With :math:`\xi = 0` the tail of :math:`z` is
exponential and the tail of :math:`1 + y` is a power law, the usual description
of heavy-tailed sales. With :math:`\xi < 0` the sales have a finite upper end
point, :math:`u - \beta / \xi` on the scale of the scores, and with :math:`\xi >
0` their tail is heavier than any power law, so that no moment of the sales is
finite. The hypothesis :math:`\xi = 0` is therefore the assumption of the
exponential tail of :func:`vgsales.evaluation.events.grid_cdf`.

**Threshold.** The threshold is an order statistic of the scores. The
:math:`\max(k_{\min}, \lfloor \gamma n \rfloor)` largest scores lie above it,
for a share :math:`\gamma` of the calibration rows and :math:`k_{\min} = 10`
(fewer when scores are tied with the threshold). A lower threshold uses more
scores and reduces the variance of the estimates, and a higher one reduces the
bias of the approximation.

**Estimation.** Let :math:`w_1, \dots, w_k` be the excesses. The profile
log-likelihood of the shape is

.. math::

    \ell_p(\xi) = \max_{\beta > 0} \Big[ -k \log \beta
        - \Big(1 + \frac{1}{\xi}\Big) \sum_{i=1}^{k}
        \log\Big(1 + \frac{\xi w_i}{\beta}\Big) \Big] .

For a given :math:`\xi > -1` the maximum over :math:`\beta` solves

.. math::

    (1 + \xi) \sum_{i=1}^{k} \frac{w_i / \beta}{1 + \xi w_i / \beta} = k,

whose left-hand side increases in :math:`1 / \beta`, so the solution is unique.
The estimate :math:`\hat\xi` maximizes :math:`\ell_p` over :math:`[-1/2, 5]`;
below :math:`-1/2` the maximum likelihood estimator is not regular (Smith,
1985). The confidence interval

.. math::

    \{\xi : 2 (\ell_p(\hat\xi) - \ell_p(\xi)) \le \chi^2_{1, 1 - a}\}

follows the skewness of the likelihood, which matters for the few tens of
excesses available, and is cut at the bounds of the search. The likelihood
ratio statistic of :math:`\xi = 0` tests the exponential tail. Both use the
asymptotic :math:`\chi^2_1` distribution and treat the scores as independent,
while the releases of one year share market conditions.

**Exceedance probabilities.** With :math:`k` of the :math:`n` scores above
:math:`u`, the conformal distribution gives :math:`P(E > u) = (k + 1) / (n +
1)`, so the tail is :math:`P(E > e) = \frac{k + 1}{n + 1} S(e - u)` for
:math:`e \ge u`. The conformal distribution itself is completed only beyond the
largest score :math:`e_{(n)}`, where it leaves the probability open between 0
and :math:`1 / (n + 1)`, by

.. math::

    P(E > e) = \frac{1}{n + 1} \, \frac{S(e - u)}{S(e_{(n)} - u)},
    \qquad e > e_{(n)} .

This value lies in the open range for every :math:`\hat\xi` and
:math:`\hat\beta`, so the choice of the tail does not affect the finite-sample
validity of the conformal distribution.

References
----------
Balkema, A. A. and de Haan, L. (1974). Residual life time at great age. Annals
of Probability, 2(5), 792-804.

McNeil, A. J. and Frey, R. (2000). Estimation of tail-related risk measures for
heteroscedastic financial time series: an extreme value approach. Journal of
Empirical Finance, 7(3-4), 271-300.

Pickands, J. (1975). Statistical inference using extreme order statistics.
Annals of Statistics, 3(1), 119-131.

Smith, R. L. (1985). Maximum likelihood estimation in a class of nonregular
cases. Biometrika, 72(1), 67-90.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Final

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2

PARETO: Final = "pareto"
EXPONENTIAL: Final = "exponential"
TAIL_MODELS: Final = (PARETO, EXPONENTIAL)
MIN_EXCEEDANCES: Final = 10
SHAPE_BOUNDS: Final = (-0.5, 5.0)
# Shapes closer to zero are evaluated as the exponential limit.
_SHAPE_ZERO: Final = 1e-8
_GRID_POINTS: Final = 45


def excess_survival(excess: ArrayLike, shape: float, scale: float) -> np.ndarray:
    """Survival function :math:`S(w)` of the generalized Pareto distribution.

    Parameters
    ----------
    excess : array-like of float
        Non-negative excesses.
    shape, scale : float
        Parameters :math:`\\xi` and :math:`\\beta > 0`.

    Returns
    -------
    numpy.ndarray
        Probabilities, zero beyond the end point of a negative shape.
    """
    standard = np.asarray(excess, dtype=np.float64) / scale
    if abs(shape) < _SHAPE_ZERO:
        return np.exp(-standard)
    with np.errstate(divide="ignore"):
        return np.exp(-np.log(np.maximum(1.0 + shape * standard, 0.0)) / shape)


def excess_log_density(excess: ArrayLike, shape: float, scale: float) -> np.ndarray:
    """Log density of the generalized Pareto distribution.

    Parameters are as for :func:`excess_survival`.

    Returns
    -------
    numpy.ndarray
        Log densities, minus infinity beyond the end point of a negative
        shape.
    """
    standard = np.asarray(excess, dtype=np.float64) / scale
    if abs(shape) < _SHAPE_ZERO:
        return -standard - np.log(scale)
    inside = 1.0 + shape * standard
    with np.errstate(divide="ignore", invalid="ignore"):
        values = -(1.0 + 1.0 / shape) * np.log(inside) - np.log(scale)
    return np.where(inside > 0.0, values, -np.inf)


def _profile_scale(excess: np.ndarray, shape: float) -> float:
    """Scale that maximizes the likelihood for a given shape above -1."""
    if abs(shape) < _SHAPE_ZERO:
        return float(excess.mean())

    def score(rate: float) -> float:
        terms = excess * rate
        return (1.0 + shape) * float(np.sum(terms / (1.0 + shape * terms))) - (
            excess.size
        )

    low = 1e-9 / excess.max()
    if shape < 0.0:
        high = (1.0 - 1e-12) / (-shape * excess.max())
    else:
        high = 1.0 / excess.mean()
        while score(high) < 0.0:
            high *= 2.0
    return 1.0 / float(brentq(score, low, high, xtol=1e-14, rtol=1e-12))


def profile_log_likelihood(excess: ArrayLike, shape: float) -> tuple[float, float]:
    """Profile log-likelihood of the shape and the scale that attains it.

    Parameters
    ----------
    excess : array-like of float
        Positive excesses :math:`w_i`.
    shape : float
        Shape :math:`\\xi > -1`.

    Returns
    -------
    log_likelihood, scale : float
        :math:`\\ell_p(\\xi)` and the maximizing :math:`\\beta`.
    """
    values = np.asarray(excess, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("excesses must be a non-empty vector of finite values")
    if (values <= 0.0).any():
        raise ValueError("excesses must be positive")
    if not -1.0 < shape < np.inf:
        raise ValueError(f"shape must be finite and above -1, got {shape}")
    scale = _profile_scale(values, shape)
    return float(excess_log_density(values, shape, scale).sum()), scale


@dataclass(frozen=True)
class ParetoTail:
    """Generalized Pareto tail of a sample of scores.

    Attributes
    ----------
    threshold : float
        Threshold :math:`u`, an order statistic of the scores.
    shape, scale : float
        Maximum likelihood estimates :math:`\\hat\\xi` and :math:`\\hat\\beta`.
    n : int
        Number of scores.
    n_exceedances : int
        Number :math:`k` of scores above the threshold.
    maximum : float
        Largest score.
    shape_low, shape_high : float
        Profile likelihood interval of the shape.
    confidence : float
        Confidence level of the interval.
    exponential_scale : float
        Mean excess, the estimate of the scale under :math:`\\xi = 0`.
    lr_exponential, p_exponential : float
        Likelihood ratio statistic of :math:`\\xi = 0` and its
        :math:`\\chi^2_1` p-value.
    """

    threshold: float
    shape: float
    scale: float
    n: int
    n_exceedances: int
    maximum: float
    shape_low: float
    shape_high: float
    confidence: float
    exponential_scale: float
    lr_exponential: float
    p_exponential: float

    @property
    def mass(self) -> float:
        """Conformal probability :math:`(k + 1) / (n + 1)` above the threshold."""
        return (self.n_exceedances + 1) / (self.n + 1)

    @property
    def end_point(self) -> float:
        """Upper end point of the scores, infinite for a non-negative shape."""
        if self.shape < -_SHAPE_ZERO:
            return self.threshold - self.scale / self.shape
        return float("inf")

    def exponential(self) -> ParetoTail:
        """Return the tail with :math:`\\xi = 0` fitted to the same excesses."""
        values = {**asdict(self), "shape": 0.0, "scale": self.exponential_scale}
        return ParetoTail(**values)

    def sf(self, scores: ArrayLike) -> np.ndarray:
        """Exceedance probability of scores at or above the threshold.

        Raises
        ------
        ValueError
            If a score lies below the threshold, where the model does not
            apply.
        """
        excess = np.asarray(scores, dtype=np.float64) - self.threshold
        if (excess < 0.0).any():
            raise ValueError("the tail model applies at or above its threshold only")
        return self.mass * excess_survival(excess, self.shape, self.scale)

    def sf_beyond_maximum(self, scores: ArrayLike) -> np.ndarray:
        """Exceedance probability of scores at or above the largest one.

        Returns
        -------
        numpy.ndarray
            :math:`S(e - u) / ((n + 1) S(e_{(n)} - u))`, which falls from
            :math:`1 / (n + 1)` at the largest score to zero.
        """
        values = np.asarray(scores, dtype=np.float64)
        if (values < self.maximum).any():
            raise ValueError("scores must not lie below the largest fitted score")
        at_maximum = excess_survival(
            self.maximum - self.threshold, self.shape, self.scale
        )
        beyond = excess_survival(values - self.threshold, self.shape, self.scale)
        return beyond / at_maximum / (self.n + 1)

    def quantile(self, levels: ArrayLike) -> np.ndarray:
        """Quantile of the scores at levels of at least ``1 - mass``.

        Raises
        ------
        ValueError
            If a level lies below ``1 - mass`` or is not below one.
        """
        tail = (1.0 - np.asarray(levels, dtype=np.float64)) / self.mass
        if not ((tail > 0.0) & (tail <= 1.0 + 1e-12)).all():
            raise ValueError(f"levels must lie in [{1.0 - self.mass:.4g}, 1)")
        log_tail = np.log(np.minimum(tail, 1.0))
        if abs(self.shape) < _SHAPE_ZERO:
            return self.threshold - self.scale * log_tail
        growth = np.expm1(-self.shape * log_tail) / self.shape
        return self.threshold + self.scale * growth

    def to_dict(self) -> dict[str, float]:
        """Return the fitted values as a flat dictionary."""
        return {**asdict(self), "mass": self.mass, "end_point": self.end_point}


def _shape_limit(excess: np.ndarray, shape: float, bound: float, floor: float) -> float:
    """Shape between the estimate and ``bound`` where the profile meets ``floor``."""

    def gap(value: float) -> float:
        return profile_log_likelihood(excess, value)[0] - floor

    if gap(bound) >= 0.0:
        return bound
    return float(brentq(gap, min(shape, bound), max(shape, bound), xtol=1e-8))


def fit_tail(
    scores: ArrayLike, share: float = 0.1, confidence: float = 0.95
) -> ParetoTail:
    """Fit the generalized Pareto tail to the largest scores.

    Parameters
    ----------
    scores : array-like of float
        Calibration scores in any order.
    share : float, default 0.1
        Share of the scores above the threshold, at most 1/2. At least
        :data:`MIN_EXCEEDANCES` scores are used.
    confidence : float, default 0.95
        Confidence level of the interval of the shape.

    Returns
    -------
    ParetoTail
        Estimates, profile likelihood interval of the shape and the test of
        the exponential tail.

    Raises
    ------
    ValueError
        If there are fewer than twice :data:`MIN_EXCEEDANCES` scores, a score is
        not finite, a setting lies outside its range, or the scores above the
        threshold do not vary.
    """
    values = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    if not 0.0 < share <= 0.5:
        raise ValueError(f"share must lie in (0, 0.5], got {share}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {confidence}")
    n = values.size
    if n < 2 * MIN_EXCEEDANCES:
        raise ValueError(
            f"a tail model needs at least {2 * MIN_EXCEEDANCES} scores, got {n}"
        )
    k = max(MIN_EXCEEDANCES, int(np.floor(round(share * n, 9))))
    threshold = values[n - k - 1]
    excess = values[values > threshold] - threshold
    if np.unique(excess).size < 2:
        raise ValueError("the scores above the threshold do not vary")

    grid = np.linspace(*SHAPE_BOUNDS, _GRID_POINTS)
    profile = [profile_log_likelihood(excess, shape)[0] for shape in grid]
    best = int(np.argmax(profile))
    search = minimize_scalar(
        lambda shape: -profile_log_likelihood(excess, shape)[0],
        bounds=(grid[max(best - 1, 0)], grid[min(best + 1, grid.size - 1)]),
        method="bounded",
        options={"xatol": 1e-9},
    )
    candidates = (float(search.x), float(grid[best]), 0.0)
    shape = max(candidates, key=lambda v: profile_log_likelihood(excess, v)[0])
    loglik, scale = profile_log_likelihood(excess, shape)
    exponential, mean_excess = profile_log_likelihood(excess, 0.0)
    statistic = max(2.0 * (loglik - exponential), 0.0)
    floor = loglik - chi2.ppf(confidence, 1) / 2.0
    low, high = (_shape_limit(excess, shape, bound, floor) for bound in SHAPE_BOUNDS)
    return ParetoTail(
        threshold=float(threshold),
        shape=shape,
        scale=scale,
        n=n,
        n_exceedances=int(excess.size),
        maximum=float(values[-1]),
        shape_low=low,
        shape_high=high,
        confidence=float(confidence),
        exponential_scale=mean_excess,
        lr_exponential=statistic,
        p_exponential=float(chi2.sf(statistic, 1)),
    )
