r"""Gaussian mixture predictive distributions of log sales.

A mixture of :math:`M` Gaussian components describes the distribution of
:math:`z = \log(1 + y)` of a release by its weights :math:`\pi_m \ge 0`,
:math:`\sum_m \pi_m = 1`, means :math:`\mu_m` and scales :math:`\sigma_m > 0`,

.. math::

    f(z) = \sum_{m=1}^{M} \frac{\pi_m}{\sigma_m}
        \,\phi\!\left(\frac{z - \mu_m}{\sigma_m}\right), \qquad
    F(z) = \sum_{m=1}^{M} \pi_m
        \,\Phi\!\left(\frac{z - \mu_m}{\sigma_m}\right).

Unlike the Gaussian and Student-t distributions of
:mod:`vgsales.models.gaussian` and :mod:`vgsales.models.student_t`, a
mixture can be skewed and multimodal, for example when a release either
reaches a broad market or stays a niche title. The mixture density network
of :mod:`vgsales.models.neural.mixture` predicts the parameters of every
release.

The quantile function has no closed form. Because :math:`F` is a convex
combination of the component distribution functions, the quantile
:math:`F^{-1}(\tau)` lies between the smallest and the largest component
quantile :math:`\mu_m + \sigma_m \Phi^{-1}(\tau)`: below the smallest every
:math:`F_m` is below :math:`\tau`, and at the largest every :math:`F_m` has
reached it. :func:`mixture_quantiles` bisects :math:`F` on this bracket,
which halves the bracket in every step, until it is narrower than a
tolerance.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

BISECTION_TOL: Final = 1e-10
MAX_BISECTIONS: Final = 200


def check_mixture(
    weights: ArrayLike, means: ArrayLike, scales: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate the parameters of a batch of mixtures.

    Parameters
    ----------
    weights, means, scales : array-like of float, shape (n, M)
        Component weights, means and scales of every row.

    Returns
    -------
    tuple of numpy.ndarray
        The parameters as float arrays.

    Raises
    ------
    ValueError
        If the shapes differ, a value is not finite, a weight is negative,
        the weights of a row do not sum to one or a scale is not positive.
    """
    w = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(means, dtype=np.float64)
    sigma = np.asarray(scales, dtype=np.float64)
    if w.ndim != 2 or not w.shape == mu.shape == sigma.shape or w.shape[1] < 1:
        raise ValueError("weights, means and scales must share a shape (n, M)")
    if not all(np.isfinite(values).all() for values in (w, mu, sigma)):
        raise ValueError("mixture parameters must be finite")
    if (w < 0).any() or not np.allclose(w.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("the weights of every row must be non-negative and sum to 1")
    if (sigma <= 0).any():
        raise ValueError("scales must be positive")
    return w, mu, sigma


def _component_axis(values: np.ndarray, extra: int) -> np.ndarray:
    """Reshape (n, M) parameters to broadcast against (n, *extra dims, M)."""
    n, m = values.shape
    return values.reshape(n, *([1] * extra), m)


def mixture_cdf(
    z: ArrayLike, weights: ArrayLike, means: ArrayLike, scales: ArrayLike
) -> np.ndarray:
    """Distribution function of each row's mixture.

    Parameters
    ----------
    z : array-like of float, shape (n,) or (n, K)
        Points at which the mixture of each row is evaluated.
    weights, means, scales : array-like of float, shape (n, M)
        Mixture parameters of every row.

    Returns
    -------
    numpy.ndarray
        :math:`F_i(z)`, with the shape of ``z``.
    """
    w, mu, sigma = check_mixture(weights, means, scales)
    points = np.asarray(z, dtype=np.float64)
    if points.ndim not in (1, 2) or points.shape[0] != w.shape[0]:
        raise ValueError("z must have shape (n,) or (n, K) with one row per mixture")
    extra = points.ndim - 1
    standard = (points[..., None] - _component_axis(mu, extra)) / _component_axis(
        sigma, extra
    )
    return np.sum(_component_axis(w, extra) * norm.cdf(standard), axis=-1)


def mixture_logpdf(
    z: ArrayLike, weights: ArrayLike, means: ArrayLike, scales: ArrayLike
) -> np.ndarray:
    """Log density of each row's mixture at one point per row.

    Parameters
    ----------
    z : array-like of float, shape (n,)
        Observations.
    weights, means, scales : array-like of float, shape (n, M)
        Mixture parameters of every row.

    Returns
    -------
    numpy.ndarray of shape (n,)
        :math:`\\log f_i(z_i)`, computed as a log-sum-exp over components.
    """
    w, mu, sigma = check_mixture(weights, means, scales)
    points = np.asarray(z, dtype=np.float64)
    if points.shape != (w.shape[0],):
        raise ValueError("z must hold one value per mixture")
    with np.errstate(divide="ignore"):
        terms = np.log(w) + norm.logpdf(points[:, None], loc=mu, scale=sigma)
    top = terms.max(axis=1)
    return top + np.log(np.exp(terms - top[:, None]).sum(axis=1))


def mixture_quantiles(
    levels: ArrayLike,
    weights: ArrayLike,
    means: ArrayLike,
    scales: ArrayLike,
    tol: float = BISECTION_TOL,
) -> np.ndarray:
    """Quantiles of each row's mixture by bisection of its distribution function.

    Parameters
    ----------
    levels : array-like of float, shape (K,)
        Levels in (0, 1).
    weights, means, scales : array-like of float, shape (n, M)
        Mixture parameters of every row.
    tol : float, default 1e-10
        Width of the bracket at which the bisection stops.

    Returns
    -------
    numpy.ndarray of shape (n, K)
        :math:`F_i^{-1}(\\tau_k)`, non-decreasing in :math:`k` for increasing
        levels.

    Raises
    ------
    ValueError
        If a level lies outside (0, 1) or ``tol`` is not positive.
    """
    w, mu, sigma = check_mixture(weights, means, scales)
    tau = np.asarray(levels, dtype=np.float64)
    if tau.ndim != 1 or tau.size == 0 or not ((tau > 0) & (tau < 1)).all():
        raise ValueError("levels must be a non-empty sequence in (0, 1)")
    if not tol > 0:
        raise ValueError("tol must be positive")
    # Component quantiles, shape (n, K, M), bracket the mixture quantile.
    component = mu[:, None, :] + sigma[:, None, :] * norm.ppf(tau)[None, :, None]
    low, high = component.min(axis=2), component.max(axis=2)
    target = np.broadcast_to(tau, low.shape)
    for _ in range(MAX_BISECTIONS):
        if (high - low).max() <= tol:
            break
        middle = 0.5 * (low + high)
        below = mixture_cdf(middle, w, mu, sigma) < target
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)
    quantiles = 0.5 * (low + high)
    # Levels need not be sorted; order is enforced within the tolerance only.
    order = np.argsort(tau, kind="stable")
    quantiles[:, order] = np.maximum.accumulate(quantiles[:, order], axis=1)
    return quantiles
