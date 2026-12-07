r"""Gaussian predictive distributions on the modelling scale.

The interval methods of :mod:`vgsales.models.conformal` and
:mod:`vgsales.models.normalized` define a central interval and a point
forecast, three quantiles of the sales of a release. A full predictive
distribution of :math:`z = \log(1 + y)` gives every quantile and can be
scored by the CRPS in closed form. With a point model :math:`\hat\mu` and
the floored scale :math:`\hat s` of the normalized method, both fitted on
the proper training set :math:`\mathcal{D}_1`, the predictive distribution
is

.. math::

    z \mid x \sim N\left(\hat\mu(x), \hat\sigma(x)^2\right), \qquad
    \hat\sigma(x) = \hat c \, \hat s(x).

The factor :math:`\hat c` is estimated on the calibration set
:math:`\mathcal{D}_2` of the latest release years. With the standardized
residuals :math:`e_i = (z_i - \hat\mu(x_i)) / \hat s(x_i)` of its
:math:`n` rows, the maximum likelihood estimate of :math:`c` for a Gaussian
with the mean held at :math:`\hat\mu` is

.. math::

    \hat c = \left( \frac{1}{n} \sum_{i \in \mathcal{D}_2} e_i^2
        \right)^{1/2},

so that the standardized residuals of the calibration rows have unit mean
square. The scale model estimates the conditional mean absolute deviation,
which for a Gaussian equals :math:`\sigma \sqrt{2 / \pi}`; :math:`\hat c`
therefore lies near :math:`\sqrt{\pi / 2} \approx 1.25` when the residuals
are Gaussian and their spread on :math:`\mathcal{D}_2` matches that on
:math:`\mathcal{D}_1`. Estimating it on the latest years corrects the
overall level of the scale for a change in spread between the two sets,
as the conformal quantile does for the normalized interval.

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
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.utils.validation import check_is_fitted

from vgsales.models.normalized import NormalizedConformalRegressor

GAUSSIAN_DIAGNOSTICS: Final = ("scale_factor", "tail_ratio")


class GaussianRegressor(NormalizedConformalRegressor):
    """Gaussian predictive distribution with a fitted, calibrated scale.

    Parameters are those of
    :class:`vgsales.models.normalized.NormalizedConformalRegressor`; the
    point and scale models are fitted in the same way, and the calibration
    set sets the factor of the scale instead of a conformal quantile.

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

    def _calibrate(self, X: pd.DataFrame) -> None:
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
