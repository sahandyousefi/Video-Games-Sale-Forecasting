r"""Scores and calibration checks of full predictive distributions.

Let :math:`y_i \ge 0` be the observed lifetime sales of row :math:`i`, in
millions of units, and :math:`z_i = \log(1 + y_i)` the modelling-scale
target, for :math:`i = 1, \dots, n`.

Continuous ranked probability score
-----------------------------------

For a predictive distribution function :math:`F` and an outcome :math:`y`,

.. math::

    \mathrm{CRPS}(F, y) = \int_{-\infty}^{\infty}
        \left(F(x) - \mathbf{1}\{y \le x\}\right)^2 \, dx
    = 2 \int_0^1 \rho_\tau\left(y - F^{-1}(\tau)\right) \, d\tau,

with :math:`\rho_\tau` the pinball loss of
:mod:`vgsales.evaluation.intervals`. The CRPS is a strictly proper scoring
rule in the units of :math:`y` (Gneiting and Raftery, 2007) and reduces to
the absolute error when :math:`F` is a point mass. The quantile form is
given by Laio and Tamea (2007) and Gneiting and Ranjan (2011).

When :math:`F_i` is known only through quantiles
:math:`q_{i1} \le \dots \le q_{iK}` at levels :math:`\tau_1 < \dots <
\tau_K`, the integral is replaced by the mean over the levels,

.. math::

    \mathrm{CRPS}_K(F_i, y_i) = \frac{2}{K} \sum_{k=1}^{K}
        \rho_{\tau_k}(y_i - q_{ik}),

which converges to the CRPS on the equally spaced grid
:math:`\tau_k = k / (K + 1)` as :math:`K \to \infty` (``quantile_grid``).
With few levels, such as the bounds of a central interval and its median,
:math:`\mathrm{CRPS}_K` remains a proper score of those quantiles, close to
the weighted interval score of Bracher et al. (2021), but it is not the CRPS
of a distribution and is only comparable between forecasts at the same
levels. Crossing quantiles are sorted within each row before scoring.

The quantile-weighted score of Gneiting and Ranjan (2011) gives the levels
unequal weights :math:`v(\tau) \ge 0`,

.. math::

    \mathrm{CRPS}_K^v(F_i, y_i) = \frac{2}{K} \sum_{k=1}^{K} v(\tau_k) \,
        \rho_{\tau_k}(y_i - q_{ik}),

with :math:`v(\tau) = \tau^2` for the upper tail, :math:`(1 - \tau)^2` for
the lower tail and :math:`\tau (1 - \tau)` for the centre. Each term is a
proper score of a quantile, so the weighted score is proper, whereas scoring
only the rows with a large outcome is not and rewards forecasts that
exaggerate (Lerch et al., 2017). Because :math:`\tau^2 + (1 - \tau)^2 +
2 \tau (1 - \tau) = 1`, the scores decompose the unweighted one,

.. math::

    \mathrm{CRPS}_K = \mathrm{CRPS}_K^{\text{upper}}
        + \mathrm{CRPS}_K^{\text{lower}}
        + 2 \, \mathrm{CRPS}_K^{\text{centre}},

which shows from which part of the distribution a difference between two
forecasts comes.

For a Gaussian predictive distribution :math:`N(\mu_i, \sigma_i^2)` of
:math:`z_i` the score has the closed form (Gneiting et al., 2005)

.. math::

    \mathrm{CRPS}(N(\mu, \sigma^2), z) = \sigma \left\{
        \omega \left[2 \Phi(\omega) - 1\right] + 2 \varphi(\omega)
        - \frac{1}{\sqrt{\pi}} \right\},
    \qquad \omega = \frac{z - \mu}{\sigma}.

It is computed on the modelling scale only; on the original scale the
distribution is a shifted log-normal.

For a location-scale Student-t distribution with location :math:`\mu`,
scale :math:`\sigma` and :math:`\nu > 1` degrees of freedom, with
:math:`F_\nu` and :math:`f_\nu` the distribution and density functions of
the standard t,

.. math::

    \mathrm{CRPS} = \sigma \left\{
        \omega \left[2 F_\nu(\omega) - 1\right]
        + 2 f_\nu(\omega) \frac{\nu + \omega^2}{\nu - 1}
        - \frac{2 \sqrt{\nu}\, B\left(\tfrac{1}{2}, \nu - \tfrac{1}{2}\right)}
               {(\nu - 1)\, B\left(\tfrac{1}{2}, \tfrac{\nu}{2}\right)^2}
    \right\},

with :math:`B` the beta function (Jordan et al., 2019). The score is
finite only for :math:`\nu > 1`, where the distribution has a mean, and
tends to the Gaussian form as :math:`\nu \to \infty`.

Probability integral transform
------------------------------

The probability integral transform (PIT) of row :math:`i` is
:math:`u_i = F_i(y_i)`. If the forecasts are probabilistically calibrated
and :math:`F_i` is continuous, the :math:`u_i` are uniform on
:math:`[0, 1]` (Dawid, 1984; Gneiting, Balabdaoui and Raftery, 2007). A
U-shaped PIT histogram indicates underdispersed forecasts, a hump-shaped one
overdispersed forecasts, and a sloped one bias. For the Gaussian,
:math:`u_i = \Phi(\omega_i)`, and for the Student-t,
:math:`u_i = F_\nu(\omega_i)`; their histograms use :math:`B` equal bins.

For a quantile forecast the PIT is known only up to the bin between two
consecutive predicted quantiles: row :math:`i` falls in bin
:math:`j \in \{0, \dots, K\}`, the number of predicted quantiles strictly
below :math:`y_i`. Under calibration bin :math:`j` has probability
:math:`\tau_{j+1} - \tau_j`, with :math:`\tau_0 = 0` and
:math:`\tau_{K+1} = 1`. Quantiles are equivariant under monotone maps, so
the bins are the same on both scales.

Uniformity is tested with Pearson's chi-square statistic
:math:`\sum_j (c_j - n p_j)^2 / (n p_j)` on the bin counts :math:`c_j` and
probabilities :math:`p_j`, with one degree of freedom fewer than the number
of bins, and, for a continuous PIT, with the one-sample Kolmogorov-Smirnov
test. Both treat rows as independent. Titles of one publisher or release
year share shocks, so the p-values are approximate and small p-values should
be read together with the histogram.

References
----------
Gneiting, T. and Ranjan, R. (2011). Comparing density forecasts using
threshold- and quantile-weighted scoring rules. Journal of Business and
Economic Statistics, 29(3), 411-422.

Jordan, A., Krüger, F., and Lerch, S. (2019). Evaluating probabilistic
forecasts with scoringRules. Journal of Statistical Software, 90(12), 1-37.

Lerch, S., Thorarinsdottir, T. L., Ravazzolo, F. and Gneiting, T. (2017).
Forecaster's dilemma: extreme events and forecast evaluation. Statistical
Science, 32(1), 106-127.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import special, stats

PROBABILISTIC_METRICS: Final = ("crps_log", "crps")
# Parts of the distribution that the quantile-weighted CRPS emphasizes.
QUANTILE_EMPHASES: Final = ("lower", "center", "upper")
HISTOGRAM_COLUMNS: Final = ("lower", "upper", "count", "share", "expected")
TEST_KEYS: Final = ("statistic", "dof", "p_value")


def _as_vector(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must hold finite values")
    return array


def _check_levels(levels: ArrayLike) -> np.ndarray:
    values = _as_vector(levels, "levels")
    if not ((values > 0.0) & (values < 1.0)).all():
        raise ValueError("levels must lie strictly between 0 and 1")
    if (np.diff(values) <= 0.0).any():
        raise ValueError("levels must be strictly increasing")
    return values


def _as_quantiles(
    y_true: ArrayLike, quantiles: ArrayLike, levels: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    true = _as_vector(y_true, "y_true")
    tau = _check_levels(levels)
    values = np.asarray(quantiles, dtype=np.float64)
    if values.shape != (true.size, tau.size):
        raise ValueError(
            f"quantiles must have shape ({true.size}, {tau.size}), got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("quantiles must hold finite values")
    return true, np.sort(values, axis=1), tau


def quantile_grid(n_levels: int) -> np.ndarray:
    """Equally spaced quantile levels :math:`k / (K + 1)`, :math:`k = 1..K`.

    Raises
    ------
    ValueError
        If ``n_levels`` is not a positive integer.
    """
    if isinstance(n_levels, bool) or not isinstance(n_levels, int) or n_levels < 1:
        raise ValueError(f"n_levels must be a positive integer, got {n_levels!r}")
    return np.arange(1, n_levels + 1, dtype=np.float64) / (n_levels + 1)


def quantile_weights(levels: ArrayLike, emphasis: str) -> np.ndarray:
    """Weights :math:`v(\\tau)` of the quantile-weighted CRPS.

    Parameters
    ----------
    levels : array-like of float
        Strictly increasing quantile levels in (0, 1).
    emphasis : {"lower", "center", "upper"}
        :math:`(1 - \\tau)^2`, :math:`\\tau (1 - \\tau)` or :math:`\\tau^2`.

    Returns
    -------
    numpy.ndarray
        One weight per level. ``lower`` plus ``upper`` plus twice ``center``
        is one at every level.

    Raises
    ------
    ValueError
        If ``emphasis`` is unknown or the levels are invalid.
    """
    tau = _check_levels(levels)
    if emphasis == "lower":
        return (1.0 - tau) ** 2
    if emphasis == "center":
        return tau * (1.0 - tau)
    if emphasis == "upper":
        return tau**2
    raise ValueError(f"emphasis must be one of {QUANTILE_EMPHASES}, got {emphasis!r}")


def quantile_crps(
    y_true: ArrayLike,
    quantiles: ArrayLike,
    levels: ArrayLike,
    weights: ArrayLike | None = None,
) -> float:
    """Mean CRPS of quantile forecasts, as twice the mean pinball loss.

    Parameters
    ----------
    y_true : array-like of shape (n_rows,)
        Observed values.
    quantiles : array-like of shape (n_rows, n_levels)
        Predicted quantiles on the scale of ``y_true``.
    levels : array-like of shape (n_levels,)
        Strictly increasing quantile levels in (0, 1).
    weights : array-like of shape (n_levels,), optional
        Non-negative weights :math:`v(\\tau_k)` of the levels, one by
        default, for example from :func:`quantile_weights`.

    Returns
    -------
    float
        Mean over rows of :math:`\\mathrm{CRPS}_K`, or of
        :math:`\\mathrm{CRPS}_K^v` with weights.

    Raises
    ------
    ValueError
        If the shapes disagree, a value is not finite, a weight is negative
        or the levels are invalid.
    """
    true, values, tau = _as_quantiles(y_true, quantiles, levels)
    residual = true[:, None] - values
    loss = residual * (tau[None, :] - (residual < 0))
    if weights is not None:
        v = _as_vector(weights, "weights")
        if v.shape != tau.shape or (v < 0.0).any():
            raise ValueError("weights must hold one non-negative value per level")
        loss = loss * v
    return float(2.0 * loss.mean())


def quantile_crps_metrics(
    y_true: ArrayLike,
    quantiles: ArrayLike,
    levels: ArrayLike,
    weights: ArrayLike | None = None,
) -> dict[str, float]:
    """CRPS of quantile forecasts on the ``log1p`` and the original scale.

    Parameters
    ----------
    y_true : array-like of shape (n_rows,)
        Observed sales on the original scale, non-negative.
    quantiles : array-like of shape (n_rows, n_levels)
        Predicted quantiles of the sales on the original scale, clipped at
        zero before scoring.
    levels : array-like of shape (n_levels,)
        Strictly increasing quantile levels in (0, 1).
    weights : array-like of shape (n_levels,), optional
        As for :func:`quantile_crps`.

    Returns
    -------
    dict of str to float
        Values of :data:`PROBABILISTIC_METRICS`, in that order.

    Raises
    ------
    ValueError
        If the inputs are invalid or a sale is negative.
    """
    true, values, tau = _as_quantiles(y_true, quantiles, levels)
    if (true < 0).any():
        raise ValueError("observed sales must be non-negative")
    values = np.clip(values, 0.0, None)
    return {
        "crps_log": quantile_crps(np.log1p(true), np.log1p(values), tau, weights),
        "crps": quantile_crps(true, values, tau, weights),
    }


def _gaussian(
    z_true: ArrayLike, mean: ArrayLike, std: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    z = _as_vector(z_true, "z_true")
    mu = np.broadcast_to(np.asarray(mean, dtype=np.float64), z.shape)
    sigma = np.broadcast_to(np.asarray(std, dtype=np.float64), z.shape)
    if not (np.isfinite(mu).all() and np.isfinite(sigma).all()):
        raise ValueError("mean and std must hold finite values")
    if (sigma <= 0.0).any():
        raise ValueError("std must be positive")
    return (z - mu) / sigma, sigma


def gaussian_crps(z_true: ArrayLike, mean: ArrayLike, std: ArrayLike) -> float:
    """Mean closed-form CRPS of Gaussian forecasts of the modelling-scale target.

    Parameters
    ----------
    z_true : array-like of shape (n_rows,)
        Observed target on the modelling scale.
    mean, std : array-like or float
        Mean and positive standard deviation of each forecast, broadcast to
        the shape of ``z_true``.

    Returns
    -------
    float
        Mean CRPS on the modelling scale.
    """
    omega, sigma = _gaussian(z_true, mean, std)
    score = sigma * (
        omega * (2.0 * stats.norm.cdf(omega) - 1.0)
        + 2.0 * stats.norm.pdf(omega)
        - 1.0 / math.sqrt(math.pi)
    )
    return float(score.mean())


def gaussian_pit(z_true: ArrayLike, mean: ArrayLike, std: ArrayLike) -> np.ndarray:
    """PIT values :math:`\\Phi((z - \\mu) / \\sigma)` of Gaussian forecasts."""
    omega, _ = _gaussian(z_true, mean, std)
    return stats.norm.cdf(omega)


def _check_df(df: ArrayLike, shape: tuple[int, ...]) -> np.ndarray:
    if isinstance(df, bool):
        raise ValueError("df must be a number, got a boolean")
    values = np.broadcast_to(np.asarray(df, dtype=np.float64), shape)
    if np.isnan(values).any() or (values <= 1.0).any():
        raise ValueError(f"df must exceed 1 for a finite CRPS, got {df}")
    return values


def _standard_t_crps(omega: np.ndarray, df: np.ndarray) -> np.ndarray:
    """CRPS of the standard t at ``omega``, Gaussian where ``df`` is infinite."""
    score = (
        omega * (2.0 * stats.norm.cdf(omega) - 1.0)
        + 2.0 * stats.norm.pdf(omega)
        - 1.0 / math.sqrt(math.pi)
    )
    finite = np.isfinite(df)
    if not finite.any():
        return score
    # A placeholder of 2 keeps the t terms finite where the Gaussian applies.
    nu = np.where(finite, df, 2.0)
    # Log-beta terms keep the constant accurate for large df.
    log_ratio = special.betaln(0.5, nu - 0.5) - 2.0 * special.betaln(0.5, nu / 2.0)
    t_score = (
        omega * (2.0 * stats.t.cdf(omega, nu) - 1.0)
        + 2.0 * stats.t.pdf(omega, nu) * (nu + omega**2) / (nu - 1.0)
        - 2.0 * np.sqrt(nu) * np.exp(log_ratio) / (nu - 1.0)
    )
    return np.where(finite, t_score, score)


def student_t_crps(
    z_true: ArrayLike, loc: ArrayLike, scale: ArrayLike, df: ArrayLike
) -> float:
    """Mean closed-form CRPS of location-scale Student-t forecasts.

    Parameters
    ----------
    z_true : array-like of shape (n_rows,)
        Observed target on the modelling scale.
    loc, scale : array-like or float
        Location and positive scale of each forecast, broadcast to the shape
        of ``z_true``.
    df : array-like or float
        Degrees of freedom of each forecast, greater than one and broadcast
        to the shape of ``z_true``; ``inf`` gives the Gaussian score of
        :func:`gaussian_crps`.

    Returns
    -------
    float
        Mean CRPS on the modelling scale.
    """
    omega, sigma = _gaussian(z_true, loc, scale)
    nu = _check_df(df, omega.shape)
    return float((sigma * _standard_t_crps(omega, nu)).mean())


def student_t_pit(
    z_true: ArrayLike, loc: ArrayLike, scale: ArrayLike, df: ArrayLike
) -> np.ndarray:
    """PIT values :math:`F_\\nu((z - \\mu) / \\sigma)` of Student-t forecasts.

    ``df`` is broadcast as for :func:`student_t_crps`; where it is infinite
    the PIT is the Gaussian one of :func:`gaussian_pit`.
    """
    omega, _ = _gaussian(z_true, loc, scale)
    nu = _check_df(df, omega.shape)
    finite = np.isfinite(nu)
    gaussian = stats.norm.cdf(omega)
    if not finite.any():
        return gaussian
    return np.where(finite, stats.t.cdf(omega, np.where(finite, nu, 2.0)), gaussian)


def standard_quantiles(levels: ArrayLike, df: float) -> np.ndarray:
    """Quantiles of the standard t at ``levels``, Gaussian when ``df`` is infinite."""
    tau = np.asarray(levels, dtype=np.float64)
    if math.isinf(df):
        return stats.norm.ppf(tau)
    return stats.t.ppf(tau, df)


def standard_cdf(values: ArrayLike, df: float) -> np.ndarray:
    """Distribution function of the standard t, Gaussian when ``df`` is infinite."""
    x = np.asarray(values, dtype=np.float64)
    if math.isinf(df):
        return stats.norm.cdf(x)
    return stats.t.cdf(x, df)


def quantile_pit_bins(
    y_true: ArrayLike, quantiles: ArrayLike, levels: ArrayLike
) -> np.ndarray:
    """Index of the bin between predicted quantiles that holds each outcome.

    Returns
    -------
    numpy.ndarray of int
        Number of predicted quantiles strictly below each outcome, in
        ``0..n_levels``. An outcome equal to a quantile falls in the bin
        below it.
    """
    true, values, _ = _as_quantiles(y_true, quantiles, levels)
    return (values < true[:, None]).sum(axis=1)


def _histogram(
    counts: np.ndarray, edges: np.ndarray, expected: np.ndarray
) -> pd.DataFrame:
    total = counts.sum()
    return pd.DataFrame(
        {
            "lower": edges[:-1],
            "upper": edges[1:],
            "count": counts.astype(np.int64),
            "share": counts / total,
            "expected": expected,
        },
        columns=list(HISTOGRAM_COLUMNS),
    )


def quantile_pit_histogram(
    y_true: ArrayLike, quantiles: ArrayLike, levels: ArrayLike
) -> pd.DataFrame:
    """PIT histogram of quantile forecasts with the bins set by the levels.

    Parameters
    ----------
    y_true : array-like of shape (n_rows,)
        Observed values.
    quantiles : array-like of shape (n_rows, n_levels)
        Predicted quantiles on the scale of ``y_true``.
    levels : array-like of shape (n_levels,)
        Strictly increasing quantile levels in (0, 1).

    Returns
    -------
    pandas.DataFrame
        One row per bin with the columns of :data:`HISTOGRAM_COLUMNS`: the
        bounding levels, the count and share of outcomes, and the share
        expected under calibration.
    """
    tau = _check_levels(levels)
    return pit_bin_histogram(quantile_pit_bins(y_true, quantiles, tau), tau)


def pit_bin_histogram(bins: ArrayLike, levels: ArrayLike) -> pd.DataFrame:
    """PIT histogram from the bin indices of :func:`quantile_pit_bins`.

    Parameters
    ----------
    bins : array-like of int
        Bin of each outcome, in ``0..n_levels``.
    levels : array-like of shape (n_levels,)
        Strictly increasing quantile levels in (0, 1) that bound the bins.

    Returns
    -------
    pandas.DataFrame
        As for :func:`quantile_pit_histogram`.

    Raises
    ------
    ValueError
        If ``bins`` is empty or holds an index outside ``0..n_levels``.
    """
    tau = _check_levels(levels)
    index = np.asarray(bins)
    if index.ndim != 1 or index.size == 0:
        raise ValueError("bins must be a non-empty one-dimensional array")
    if not np.issubdtype(index.dtype, np.integer):
        raise ValueError("bins must hold integers")
    if ((index < 0) | (index > tau.size)).any():
        raise ValueError(f"bins must lie in 0..{tau.size}")
    edges = np.concatenate([[0.0], tau, [1.0]])
    counts = np.bincount(index, minlength=edges.size - 1).astype(np.float64)
    return _histogram(counts, edges, np.diff(edges))


def pit_histogram(pit: ArrayLike, n_bins: int = 10) -> pd.DataFrame:
    """Histogram of continuous PIT values on ``n_bins`` equal bins.

    Parameters
    ----------
    pit : array-like of float
        PIT values in [0, 1].
    n_bins : int, default 10
        Number of equal-width bins.

    Returns
    -------
    pandas.DataFrame
        As for :func:`quantile_pit_histogram`.
    """
    values = _as_vector(pit, "pit")
    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError("PIT values must lie in [0, 1]")
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
        raise ValueError(f"n_bins must be an integer >= 2, got {n_bins!r}")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    counts, _ = np.histogram(values, bins=edges)
    return _histogram(counts.astype(np.float64), edges, np.diff(edges))


def chi_square_uniformity(histogram: pd.DataFrame) -> dict[str, float]:
    """Pearson's chi-square test of PIT counts against their expected shares.

    Parameters
    ----------
    histogram : pandas.DataFrame
        Output of :func:`pit_histogram` or :func:`quantile_pit_histogram`.

    Returns
    -------
    dict of str to float
        ``statistic``, degrees of freedom ``dof`` and ``p_value``.

    Raises
    ------
    ValueError
        If the histogram has fewer than two bins or no observations.
    """
    missing = set(HISTOGRAM_COLUMNS) - set(histogram.columns)
    if missing:
        raise ValueError(f"histogram lacks the columns {sorted(missing)}")
    counts = histogram["count"].to_numpy(dtype=np.float64)
    expected = histogram["expected"].to_numpy(dtype=np.float64)
    if counts.size < 2 or counts.sum() <= 0:
        raise ValueError("the histogram needs two bins and at least one count")
    result = stats.chisquare(counts, f_exp=counts.sum() * expected / expected.sum())
    return {
        "statistic": float(result.statistic),
        "dof": float(counts.size - 1),
        "p_value": float(result.pvalue),
    }


def ks_uniformity(pit: ArrayLike) -> dict[str, float]:
    """One-sample Kolmogorov-Smirnov test of continuous PIT values.

    Returns
    -------
    dict of str to float
        ``statistic``, ``dof`` (not defined, NaN) and ``p_value``.
    """
    values = _as_vector(pit, "pit")
    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError("PIT values must lie in [0, 1]")
    result = stats.kstest(values, "uniform")
    return {
        "statistic": float(result.statistic),
        "dof": float("nan"),
        "p_value": float(result.pvalue),
    }
