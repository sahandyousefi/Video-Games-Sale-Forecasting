r"""Recalibration of a parametric predictive distribution.

The Gaussian and Student-t distributions of :mod:`vgsales.models.gaussian`
and :mod:`vgsales.models.student_t` fix the shape of the standardized
residual: symmetric, with tails set by one parameter at most. When the shape
is wrong, the probability integral transform :math:`u = F(z \mid x)` of later
releases is not uniform, which the PIT histograms of ``vgsales intervals``
show but do not correct. Recalibration (Kuleshov et al., 2018) corrects the
shape without a new parametric family.

Both distributions fit the point model :math:`\hat\mu` and the scale model
:math:`\hat s` on the training years before the latest
``calibration_years`` and estimate the scale factor (and the degrees of
freedom) on the calibration years. With :math:`u_i = F(z_i \mid x_i)` the
PIT values of the :math:`n` calibration rows, the recalibrated distribution
function is :math:`\hat R(F(z \mid x))`, with :math:`\hat R` the empirical
distribution function of the :math:`u_i`. Its quantile at level
:math:`\tau` is

.. math::

    \tilde q_\tau(x) = F^{-1}\big(\hat Q_u(\tau) \mid x\big),

where :math:`\hat Q_u` is the empirical quantile function of the
:math:`u_i`, interpolated linearly between order statistics and clipped to
:math:`[1 / (2n), 1 - 1 / (2n)]` so that every quantile is finite. The map
:math:`\tau \mapsto \hat Q_u(\tau)` is non-decreasing, so the recalibrated
quantiles do not cross, and it estimates the identity when :math:`F` has the
right shape. Kuleshov et al. estimate :math:`\hat R` by isotonic regression
of the empirical frequencies on the :math:`u_i`; the frequencies are already
monotone, so the fit is the empirical distribution function itself.

The point and scale models are fitted without the calibration rows, so the
:math:`u_i` are out of sample for them. The scale factor and the degrees of
freedom are estimated on the same rows; they fix the spread of the
:math:`u_i`, and the map then corrects their shape, such as skewness or
tails heavier than the family allows. Estimating the map on the rows that
calibrate the distribution keeps the two consistent: a map estimated on one
fit and applied to a refitted distribution would mix the sampling error of
two scale factors. The map does not correct a change of shape between the
calibration years and the forecast years, and, like its base distribution,
the recalibrated distribution has no finite-sample coverage guarantee.

The recalibrated distribution is known through its quantiles on the grid
:math:`k / (K + 1)` (:func:`vgsales.evaluation.probabilistic.quantile_grid`),
which must contain the levels of the central interval, and is scored like
the quantile grid of :mod:`vgsales.models.quantile`.

References
----------
Kuleshov, V., Fenner, N. and Ermon, S. (2018). Accurate uncertainties for
deep learning using calibrated regression. Proceedings of the 35th
International Conference on Machine Learning, PMLR 80.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted

from vgsales.data.temporal import RELEASE_YEAR
from vgsales.evaluation.probabilistic import (
    ks_uniformity,
    quantile_grid,
    standard_cdf,
    standard_quantiles,
    student_t_pit,
)
from vgsales.models.conformal import calibration_split
from vgsales.models.quantile import grid_interval_index

RECALIBRATION_DIAGNOSTICS: Final = ("pit_ks", "lower_level", "upper_level")


def recalibrated_levels(pit: ArrayLike, levels: ArrayLike) -> np.ndarray:
    """Levels of the base distribution that give the target levels.

    Parameters
    ----------
    pit : array-like of float
        PIT values of the calibration rows in [0, 1], at least two.
    levels : array-like of float
        Target levels in (0, 1).

    Returns
    -------
    numpy.ndarray
        :math:`\\hat Q_u(\\tau)` for every level, the empirical quantile of
        ``pit`` interpolated linearly and clipped to
        :math:`[1 / (2n), 1 - 1 / (2n)]`.

    Raises
    ------
    ValueError
        If there are fewer than two PIT values, a PIT value lies outside
        [0, 1] or a level outside (0, 1).
    """
    u = np.asarray(pit, dtype=np.float64).ravel()
    if u.size < 2 or not np.isfinite(u).all():
        raise ValueError("at least two finite PIT values are needed")
    if ((u < 0.0) | (u > 1.0)).any():
        raise ValueError("PIT values must lie in [0, 1]")
    tau = np.asarray(levels, dtype=np.float64)
    if not ((tau > 0.0) & (tau < 1.0)).all():
        raise ValueError("levels must lie strictly between 0 and 1")
    floor = 0.5 / u.size
    return np.clip(np.quantile(u, tau), floor, 1.0 - floor)


def _distribution(
    model: BaseEstimator, X: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, float]:
    loc, scale = model.predict_distribution(X)
    df = float(getattr(model, "df_", math.inf))
    return np.asarray(loc, dtype=np.float64), np.asarray(scale, dtype=np.float64), df


class RecalibratedRegressor(RegressorMixin, BaseEstimator):
    """Parametric predictive distribution recalibrated on its calibration years.

    Parameters
    ----------
    estimator : estimator
        Unfitted split-calibrated distribution with ``predict_distribution``
        and a ``calibration_years`` parameter, such as
        :class:`vgsales.models.gaussian.GaussianRegressor` or
        :class:`vgsales.models.student_t.StudentTRegressor`, fitted on the
        modelling-scale target.
    n_levels : int, default 19
        Number :math:`K` of levels :math:`k / (K + 1)` of the returned grid,
        which must contain :math:`\\alpha / 2`, 1/2 and
        :math:`1 - \\alpha / 2`.
    alpha : float, default 0.1
        Nominal miscoverage of the central interval read from the grid.

    Attributes
    ----------
    estimator_ : estimator
        Fitted distribution whose quantiles are recalibrated.
    levels_ : tuple of float
        Grid levels.
    interval_index_ : tuple of int
        Positions in ``levels_`` of the lower bound, the median and the
        upper bound.
    recalibrated_levels_ : numpy.ndarray
        Level :math:`\\hat Q_u(\\tau_k)` of the base distribution at which
        each grid quantile is read.
    pit_ : numpy.ndarray
        Sorted PIT values of the calibration rows under the base
        distribution.
    n_calibration_ : int
        Number of calibration rows.
    """

    def __init__(
        self, estimator: BaseEstimator, n_levels: int = 19, alpha: float = 0.1
    ) -> None:
        self.estimator = estimator
        self.n_levels = n_levels
        self.alpha = alpha

    def fit(self, X: pd.DataFrame, y: ArrayLike) -> RecalibratedRegressor:
        """Fit the distribution and estimate the map on its calibration rows.

        Parameters
        ----------
        X : pandas.DataFrame
            Pre-release feature frame with the ``release_year`` column.
        y : array-like of float
            Target on the modelling scale.

        Returns
        -------
        RecalibratedRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If the grid lacks the interval levels or the training rows span
            too few years.
        TypeError
            If the estimator gives no parametric predictive distribution or
            has no ``calibration_years`` parameter.
        """
        if not isinstance(X, pd.DataFrame) or RELEASE_YEAR not in X.columns:
            raise ValueError(f"X must be a DataFrame with a '{RELEASE_YEAR}' column")
        if not hasattr(self.estimator, "predict_distribution"):
            raise TypeError(
                f"{type(self.estimator).__name__} gives no parametric predictive "
                "distribution"
            )
        calibration_years = self.estimator.get_params().get("calibration_years")
        if calibration_years is None:
            raise TypeError(
                f"{type(self.estimator).__name__} has no calibration_years parameter"
            )
        self.interval_index_ = grid_interval_index(self.n_levels, self.alpha)
        levels = quantile_grid(self.n_levels)
        z = np.asarray(y, dtype=np.float64)
        model = clone(self.estimator).fit(X, z)
        # The same deterministic split as inside the distribution's fit.
        _, cal_idx = calibration_split(X, calibration_years)
        loc, scale, df = _distribution(model, X.iloc[cal_idx])
        pit = student_t_pit(z[cal_idx], loc, scale, df)
        self.estimator_ = model
        self.pit_ = np.sort(pit)
        self.recalibrated_levels_ = recalibrated_levels(pit, levels)
        self.levels_ = tuple(float(t) for t in levels)
        self.n_calibration_ = int(cal_idx.size)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict_quantile_grid(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Grid levels and the recalibrated quantiles of each row.

        Returns
        -------
        levels : numpy.ndarray of shape (n_levels,)
            The grid levels.
        quantiles : numpy.ndarray of shape (n_rows, n_levels)
            Quantiles on the modelling scale, non-decreasing within each row.
        """
        check_is_fitted(self, "recalibrated_levels_")
        loc, scale, df = _distribution(self.estimator_, X)
        standard = standard_quantiles(self.recalibrated_levels_, df)
        quantiles = loc[:, None] + scale[:, None] * standard[None, :]
        return np.asarray(self.levels_, dtype=np.float64), quantiles

    def predict_cdf(self, X: pd.DataFrame, z: ArrayLike) -> np.ndarray:
        """Recalibrated distribution function of each row at ``z``.

        Parameters
        ----------
        X : pandas.DataFrame
            Forecast rows.
        z : array-like of shape (n_rows,) or (n_rows, n_points)
            Points on the modelling scale.

        Returns
        -------
        numpy.ndarray
            :math:`\\hat R(F(z \\mid x))` with the shape of ``z``, where
            :math:`\\hat R` inverts the interpolated quantile function of
            the calibration PIT values. It is zero below the smallest and one
            above the largest of them.
        """
        check_is_fitted(self, "recalibrated_levels_")
        points = np.asarray(z, dtype=np.float64)
        if points.ndim not in (1, 2) or points.shape[0] != len(X):
            raise ValueError("z must have one row per row of X")
        loc, scale, df = _distribution(self.estimator_, X)
        shape = (-1,) + (1,) * (points.ndim - 1)
        u = standard_cdf((points - loc.reshape(shape)) / scale.reshape(shape), df)
        return np.interp(u, self.pit_, np.linspace(0.0, 1.0, self.pit_.size))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict the recalibrated median on the modelling scale."""
        _, quantiles = self.predict_quantile_grid(X)
        return quantiles[:, self.interval_index_[1]]

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper bounds of the central interval on the modelling scale."""
        _, quantiles = self.predict_quantile_grid(X)
        lower, _, upper = self.interval_index_
        return quantiles[:, lower], quantiles[:, upper]

    def interval_diagnostics(self, X: pd.DataFrame) -> dict[str, float]:
        """Diagnostics of the base distribution and of the map.

        Returns
        -------
        dict of str to float
            The diagnostics of the fitted distribution for the batch ``X``,
            the Kolmogorov-Smirnov distance of the calibration PIT values
            from the uniform (``pit_ks``), and the levels of the base
            distribution at which the bounds of the central interval are
            read (``lower_level`` and ``upper_level``, :math:`\\alpha / 2`
            and :math:`1 - \\alpha / 2` without recalibration).
        """
        check_is_fitted(self, "recalibrated_levels_")
        method = getattr(self.estimator_, "interval_diagnostics", None)
        base = {} if method is None else dict(method(X))
        lower, _, upper = self.interval_index_
        return {
            **base,
            "pit_ks": ks_uniformity(self.pit_)["statistic"],
            "lower_level": float(self.recalibrated_levels_[lower]),
            "upper_level": float(self.recalibrated_levels_[upper]),
        }
