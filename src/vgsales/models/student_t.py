r"""Student-t predictive distributions on the modelling scale.

The Gaussian distribution of :mod:`vgsales.models.gaussian` assumes light
tails for the standardized residuals on the log scale. Releases far above or
below their forecast are more frequent than a Gaussian allows, which shows
as a tail ratio above one and as excess mass in the outer bins of the PIT.
The location-scale Student-t family keeps the point model and the scale
model of the Gaussian method and adds a degrees-of-freedom parameter
:math:`\nu` that controls the weight of the tails:

.. math::

    z \mid x = \hat\mu(x) + \hat c \, \hat s(x) \, T_\nu,
    \qquad T_\nu \sim t_\nu.

As :math:`\nu \to \infty` the distribution becomes the Gaussian; for
:math:`\nu \le 2` it has no variance, and for :math:`\nu \le 1` no mean.

Calibration
-----------

With the standardized residuals :math:`e_i = (z_i - \hat\mu(x_i)) / \hat
s(x_i)` of the :math:`n` calibration rows, the factor :math:`c` and the
degrees of freedom are estimated jointly by maximum likelihood with the
location held at zero,

.. math::

    (\hat c, \hat\nu) = \arg\max_{c > 0,\; \nu \in [\nu_{\min}, \nu_{\max}]}
        \sum_{i=1}^{n} \left[\log f_\nu(e_i / c) - \log c\right],

with :math:`f_\nu` the density of the standard t. The lower bound
:math:`\nu_{\min} = 1.5` keeps the mean and the CRPS finite; the upper bound
:math:`\nu_{\max} = 200` stands for the Gaussian limit, which the estimate
reaches when the residuals show no excess kurtosis. The scale factor is not
the standard deviation of the residuals: the standard deviation of the
distribution is :math:`\hat c \, \hat s(x) \sqrt{\nu / (\nu - 2)}` for
:math:`\nu > 2`.

The central :math:`(1 - \alpha)` interval is :math:`\hat\mu(x) \pm
t_{\nu, 1 - \alpha/2} \, \hat c \, \hat s(x)`. Like the Gaussian interval it
carries no finite-sample guarantee: its coverage is nominal only if the
standardized residuals follow the fitted t distribution. With a small
calibration set the estimate of :math:`\nu` is imprecise, since it rests on
the few largest residuals.

References
----------
Lange, K. L., Little, R. J. A., and Taylor, J. M. G. (1989). Robust
statistical modeling using the t distribution. Journal of the American
Statistical Association, 84(408), 881-896.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import optimize, stats
from sklearn.utils.validation import check_is_fitted

from vgsales.models.gaussian import GaussianRegressor

DF_BOUNDS: Final = (1.5, 200.0)
# Width, in log units, of the search interval of the scale factor around the
# root mean square of the residuals.
_LOG_SCALE_RANGE: Final = 5.0
_START_DF: Final = 10.0


def fit_student_t(
    residuals: ArrayLike, df_bounds: tuple[float, float] = DF_BOUNDS
) -> tuple[float, float]:
    """Maximum likelihood scale and degrees of freedom of a centred t.

    Parameters
    ----------
    residuals : array-like of float
        Standardized residuals, or their absolute values; the centred t is
        symmetric, so the likelihood depends on their magnitudes only.
    df_bounds : tuple of float, default (1.5, 200.0)
        Range of the degrees of freedom, with a lower bound above one.

    Returns
    -------
    scale, df : float
        Estimates :math:`\\hat c` and :math:`\\hat\\nu`.

    Raises
    ------
    ValueError
        If there are fewer than three finite residuals, they are all zero,
        or the bounds are invalid.
    """
    values = np.asarray(residuals, dtype=np.float64).ravel()
    if values.size < 3 or not np.isfinite(values).all():
        raise ValueError("at least three finite residuals are needed")
    low, high = (float(bound) for bound in df_bounds)
    if not 1.0 < low < high < math.inf:
        raise ValueError(f"df_bounds must satisfy 1 < low < high, got {df_bounds}")
    rms = float(np.sqrt(np.mean(values**2)))
    if not rms > 0.0:
        raise ValueError("the residuals are all zero")
    n = values.size

    def negative_log_likelihood(theta: np.ndarray) -> float:
        log_scale, df = theta
        scaled = values / math.exp(log_scale)
        return -(float(stats.t.logpdf(scaled, df).sum()) - n * log_scale)

    start = np.array([math.log(rms), min(max(_START_DF, low), high)])
    bounds = [
        (start[0] - _LOG_SCALE_RANGE, start[0] + _LOG_SCALE_RANGE),
        (low, high),
    ]
    result = optimize.minimize(
        negative_log_likelihood, start, method="L-BFGS-B", bounds=bounds
    )
    log_scale, df = result.x
    return math.exp(float(log_scale)), float(df)


class StudentTRegressor(GaussianRegressor):
    """Student-t predictive distribution with a fitted, calibrated scale.

    Parameters are those of
    :class:`vgsales.models.normalized.NormalizedConformalRegressor`. The
    point model, the scale model and the standardized calibration residuals
    are those of :class:`vgsales.models.gaussian.GaussianRegressor`; the
    calibration estimates the degrees of freedom together with the factor of
    the scale.

    Attributes
    ----------
    estimator_, scale_estimator_, mean_abs_residual_, scale_floor_
        As for :class:`vgsales.models.normalized.NormalizedConformalRegressor`.
    calibration_years_, n_train_, n_calibration_, scores_
        As for :class:`vgsales.models.gaussian.GaussianRegressor`.
    scale_factor_ : float
        Factor :math:`\\hat c` of the scale.
    df_ : float
        Degrees of freedom :math:`\\hat\\nu`.
    quantile_ : float
        Half-width of the central interval in units of the scale,
        :math:`t_{\\hat\\nu, 1 - \\alpha/2} \\hat c`.
    conformal_quantile_ : float
        Conformal quantile of the :math:`|e_i|` at level :math:`1 - \\alpha`.
    """

    def _fit_scale_factor(self) -> None:
        """Estimate the factor of the scale and the degrees of freedom."""
        if not float(np.max(self.scores_)) > 0.0:
            raise ValueError("the calibration residuals of the point model are zero")
        factor, df = fit_student_t(self.scores_)
        self.scale_factor_ = factor
        self.df_ = df
        self.conformal_quantile_ = self.quantile_
        self.quantile_ = float(stats.t.ppf(1.0 - self.alpha / 2.0, df)) * factor

    def predict_distribution(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Location and scale of the predictive distribution of ``z``.

        Returns
        -------
        loc, scale : numpy.ndarray
            :math:`\\hat\\mu(x)` and :math:`\\hat c \\hat s(x)` on the
            modelling scale; the degrees of freedom are in ``df_``.
        """
        check_is_fitted(self, "df_")
        return super().predict_distribution(X)

    def interval_diagnostics(self, X: pd.DataFrame) -> dict[str, float]:
        """Diagnostics of the Gaussian method and the degrees of freedom."""
        check_is_fitted(self, "df_")
        return {**super().interval_diagnostics(X), "degrees_of_freedom": self.df_}
