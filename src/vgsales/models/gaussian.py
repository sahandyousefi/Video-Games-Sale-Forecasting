r"""Gaussian predictive distributions on the modelling scale.

The interval methods of :mod:`vgsales.models.conformal` and
:mod:`vgsales.models.normalized` define a central interval and a point
forecast, three quantiles of the sales of a release. A full predictive
distribution of :math:`z = \log(1 + y)` gives every quantile and can be
scored by the CRPS in closed form. With a point model :math:`\hat\mu` and a
scale model :math:`\hat s`, both fitted on the proper training set
:math:`\mathcal{D}_1`, the predictive distribution is

.. math::

    z \mid x \sim N\left(\hat\mu(x), \hat\sigma(x)^2\right), \qquad
    \hat\sigma(x) = \hat c \, \hat s(x).

Scale model
-----------

The residuals are modelled as :math:`z - \mu(x) = \sigma(x) \, \eta` with
:math:`\eta` independent of :math:`x`. Then
:math:`\log |z - \mu(x)| = \log \sigma(x) + \log |\eta|`, and a regression
of the log absolute residuals on the features estimates :math:`\log
\sigma(x)` up to the constant :math:`E \log |\eta|`, the two-step estimator
of multiplicative heteroscedasticity of Harvey (1976). The residuals
:math:`r_i` are cross-fitted over title folds as for the normalized method,
raised to the floor :math:`c_0 \bar r` (``scale_floor`` times their mean)
before the logarithm is taken, and

.. math::

    \hat s(x) = \max\left\{\exp \hat g(x), \; c_0 \bar r\right\},

with :math:`\hat g` the scale model fitted on :math:`\log \max\{r_i, c_0
\bar r\}`, the log link of the normalized method (``scale_link``), which is the
default here. On the log scale the fitted scale cannot fall to zero, which a
linear model of the absolute residuals can do, and a single calibration row
with such a scale and an ordinary residual would inflate the factor below.

Calibration
-----------

The factor :math:`\hat c` is estimated on the calibration set
:math:`\mathcal{D}_2` of the latest release years. With the standardized
residuals :math:`e_i = (z_i - \hat\mu(x_i)) / \hat s(x_i)` of its
:math:`n` rows, the maximum likelihood estimate of :math:`c` for a Gaussian
with the mean held at :math:`\hat\mu` is

.. math::

    \hat c = \left( \frac{1}{n} \sum_{i \in \mathcal{D}_2} e_i^2
        \right)^{1/2},

so that the standardized residuals of the calibration rows have unit mean
square. It absorbs the constant :math:`\exp(-E \log |\eta|)`, which equals
:math:`\exp\{(\gamma + \log 2) / 2\} \approx 1.89` for Gaussian
:math:`\eta`, with :math:`\gamma` the Euler-Mascheroni constant, and
corrects the overall level of the scale for a change in spread between
:math:`\mathcal{D}_1` and the latest years, as the conformal quantile does
for the normalized interval.

The central :math:`(1 - \alpha)` interval is
:math:`\hat\mu(x) \pm z_{1 - \alpha/2} \, \hat\sigma(x)`, with
:math:`z_{1 - \alpha/2}` the standard normal quantile. Unlike the conformal
interval it carries no finite-sample coverage guarantee: its coverage is
nominal only if the standardized residuals are Gaussian with mean zero.
Heavy tails are visible in the ratio of the conformal quantile of the
:math:`|e_i|` to :math:`z_{1 - \alpha/2} \hat c` (``tail_ratio``); above
one, the calibration residuals exceed the Gaussian quantile more often than
:math:`\alpha` and the interval undercovers at that level.

On the original scale :math:`1 + y` is log-normal. Its median
:math:`e^{\hat\mu(x)}` gives the point forecast :math:`e^{\hat\mu(x)} - 1`,
as for the other interval methods; its mean is
:math:`e^{\hat\mu(x) + \hat\sigma(x)^2 / 2}`.

References
----------
Harvey, A. C. (1976). Estimating regression models with multiplicative
heteroscedasticity. Econometrica, 44(3), 461-465.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from vgsales.config import LOG_LINK
from vgsales.models.normalized import NormalizedConformalRegressor

GAUSSIAN_DIAGNOSTICS: Final = ("scale_factor", "tail_ratio")


class GaussianRegressor(NormalizedConformalRegressor):
    """Gaussian predictive distribution with a fitted, calibrated scale.

    Parameters are those of
    :class:`vgsales.models.normalized.NormalizedConformalRegressor`, with
    ``scale_link="log"`` by default: the scale model is fitted on the log of
    the floored absolute residuals. The point model and the residuals are
    obtained in the same way, and the calibration set sets the factor of the
    scale instead of a conformal quantile.

    Attributes
    ----------
    estimator_, scale_estimator_, mean_abs_residual_, scale_floor_
        As for :class:`vgsales.models.normalized.NormalizedConformalRegressor`.
    calibration_years_, n_train_, n_calibration_
        As for :class:`vgsales.models.conformal.SplitConformalRegressor`.
    scores_ : numpy.ndarray
        Absolute standardized residuals :math:`|e_i|` of the calibration rows.
    scale_factor_ : float
        Factor :math:`\\hat c` of the scale.
    quantile_ : float
        Half-width of the central interval in units of the scale,
        :math:`z_{1 - \\alpha/2} \\hat c`.
    conformal_quantile_ : float
        Conformal quantile of the :math:`|e_i|` at level :math:`1 - \\alpha`.
    """

    scale_link = LOG_LINK

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        scale_estimator: BaseEstimator | None = None,
        alpha: float = 0.1,
        calibration_years: int = 2,
        scale_folds: int | None = 3,
        scale_floor: float = 0.05,
        scale_link: str = LOG_LINK,
    ) -> None:
        super().__init__(
            estimator,
            scale_estimator,
            alpha=alpha,
            calibration_years=calibration_years,
            scale_folds=scale_folds,
            scale_floor=scale_floor,
            scale_link=scale_link,
        )

    def _calibrate(self, X: pd.DataFrame) -> None:
        super()._calibrate(X)
        self._fit_scale_factor()

    def _fit_scale_factor(self) -> None:
        """Estimate the factor of the scale from the calibration scores."""
        factor = float(np.sqrt(np.mean(self.scores_**2)))
        if not factor > 0.0:
            raise ValueError("the calibration residuals of the point model are zero")
        self.scale_factor_ = factor
        self.conformal_quantile_ = self.quantile_
        self.quantile_ = float(stats.norm.ppf(1.0 - self.alpha / 2.0)) * factor

    def predict_distribution(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of the predictive distribution of ``z``.

        Parameters
        ----------
        X : pandas.DataFrame
            Pre-release feature frame.

        Returns
        -------
        mean, std : numpy.ndarray
            :math:`\\hat\\mu(x)` and :math:`\\hat\\sigma(x)` on the modelling
            scale.
        """
        check_is_fitted(self, "scale_factor_")
        return self.predict(X), self.scale_factor_ * self.predict_scale(X)

    def interval_diagnostics(self, X: pd.DataFrame) -> dict[str, float]:
        """Spread of the scale over the batch ``X`` and the calibration of the tails.

        Returns
        -------
        dict of str to float
            The diagnostics of the normalized method, the scale factor
            :math:`\\hat c` and the tail ratio of the calibration residuals.
        """
        check_is_fitted(self, "scale_factor_")
        return {
            **super().interval_diagnostics(X),
            "scale_factor": self.scale_factor_,
            "tail_ratio": self.conformal_quantile_ / self.quantile_,
        }
