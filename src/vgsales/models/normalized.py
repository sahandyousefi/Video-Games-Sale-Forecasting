r"""Normalized split conformal intervals whose width varies with the release.

The split conformal interval of :mod:`vgsales.models.conformal` has the same
width :math:`2 \hat q` on the modelling scale :math:`z = \log(1 + y)` for
every release. A sequel of an established franchise and a new title from a
small publisher get the same relative band, although their residual spread
differs. Normalized, or locally weighted, conformal prediction (Lei et al.,
2018) divides the nonconformity score by an estimate of the residual scale.

With the proper training set :math:`\mathcal{D}_1` and the calibration set
:math:`\mathcal{D}_2` of the latest release years, a point model
:math:`\hat\mu` and a scale model :math:`\hat\sigma > 0` are fitted on
:math:`\mathcal{D}_1` only. The score of a calibration row is

.. math::

    s_i = \frac{|z_i - \hat\mu(x_i)|}{\hat\sigma(x_i)},

and with :math:`\hat q` the conformal quantile of the :math:`s_i` at level
:math:`1 - \alpha` the interval of a new row is

.. math::

    \left[\hat\mu(x) - \hat q \, \hat\sigma(x), \;
          \hat\mu(x) + \hat q \, \hat\sigma(x)\right].

Since :math:`\hat\mu` and :math:`\hat\sigma` do not depend on
:math:`\mathcal{D}_2`, the scores of calibration rows and of a new row are
exchangeable whenever the rows are, and the coverage guarantee of the split
conformal interval holds unchanged. The scale model affects only the width:
the better :math:`\hat\sigma` tracks the conditional spread of the
residuals, the closer the coverage within groups of releases comes to the
nominal level. Only the relative scale matters, because a constant factor
in :math:`\hat\sigma` is absorbed by :math:`\hat q`.

The scale model is a regressor fitted on the absolute residuals
:math:`r_i = |z_i - \hat\mu(x_i)|` of :math:`\mathcal{D}_1`, an estimate of
the conditional mean absolute deviation. In-sample residuals of a flexible
point model are smaller where the model has fitted noise, so by default the
residuals are cross-fitted: :math:`\mathcal{D}_1` is divided into
``scale_folds`` folds by title, and each fold receives the residuals of a
point model fitted on the other folds. These models serve only to build the
scale target; the interval is centred on :math:`\hat\mu` fitted on all of
:math:`\mathcal{D}_1`. With ``scale_folds=None`` the in-sample residuals of
:math:`\hat\mu` are used.

A scale model can predict values near zero or below it (a ridge regression
on absolute residuals is not constrained to be positive), which would give
unbounded scores and degenerate intervals. The scale is therefore floored at
``scale_floor`` times the mean absolute residual :math:`\bar r` of
:math:`\mathcal{D}_1`,

.. math::

    \hat\sigma(x) = \max\left\{\hat s(x), \; c \, \bar r\right\},

with :math:`\hat s` the fitted scale model and :math:`c` = ``scale_floor``.

The floor bounds the damage but does not remove its cause. Releases at the
floor have their residuals divided by a small number that says nothing about
their spread, and an ordinary residual of such a release can be the largest
score of the calibration set. The quantile :math:`\hat q` then describes the
floor, and every other interval is wider than it needs to be. With
``scale_link="log"`` the scale model is fitted on the logarithm of the floored
residuals instead,

.. math::

    \hat g \approx E[\log \max\{r_i, c \, \bar r\} \mid x], \qquad
    \hat\sigma(x) = \max\left\{e^{\hat g(x)}, \; c \, \bar r\right\},

the log-linear variance model of Harvey (1976) when :math:`\hat g` is linear. It
is positive by construction, and effects multiply, so a small scale in two
attributes gives a smaller scale and not a negative one. The exponential
estimates a geometric mean of the residuals, which is below their mean by a
factor that is constant when the standardized residuals have the same
distribution in every release, and a constant factor is absorbed by
:math:`\hat q`. The guarantee does not depend on the link. The floor enters the
target of the log link: it raises the smallest residuals, most of them from
releases with a small spread, so the fitted scale varies less between releases
than the true one, the more so the higher the floor. Neither link is better in
general, and the comparison is made on the folds.

``top_floored_share``, the share of releases at the floor among the largest
tenth of the calibration scores, shows whether the quantile rests on the floor.

References
----------
Harvey, A. C. (1976). Estimating regression models with multiplicative
heteroscedasticity. Econometrica, 44(3), 461-465.

Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J. and Wasserman, L. (2018).
Distribution-free predictive inference for regression. Journal of the American
Statistical Association, 113(523), 1094-1111.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import GroupKFold
from sklearn.utils.validation import check_is_fitted

from vgsales.config import IDENTITY_LINK, LOG_LINK, SCALE_LINKS
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.conformal import SplitConformalRegressor

DIAGNOSTICS: Final = ("scale_spread", "floored_share", "top_floored_share")
TOP_SHARE: Final = 0.1


def _fold_groups(X: pd.DataFrame) -> np.ndarray:
    """Integer title codes, or one group per row when titles are absent."""
    if GROUP_COLUMN in X.columns:
        return pd.factorize(X[GROUP_COLUMN])[0]
    return np.arange(len(X))


def cross_fitted_residuals(
    estimator: BaseEstimator, X: pd.DataFrame, z: np.ndarray, n_folds: int
) -> np.ndarray:
    """Absolute residuals of each row from a model fitted without its fold.

    Parameters
    ----------
    estimator : estimator
        Unfitted point regressor, cloned for every fold.
    X : pandas.DataFrame
        Training rows; folds are formed by ``title_key`` when present.
    z : numpy.ndarray
        Target on the modelling scale.
    n_folds : int
        Number of folds, at least 2.

    Returns
    -------
    numpy.ndarray
        :math:`|z_i - \\hat\\mu^{(-k(i))}(x_i)|` for every row.

    Raises
    ------
    ValueError
        If there are fewer titles than folds.
    """
    groups = _fold_groups(X)
    n_groups = np.unique(groups).size
    if n_groups < n_folds:
        raise ValueError(
            f"{n_groups} titles are too few for {n_folds} cross-fitting folds"
        )
    predictions = np.empty(len(X), dtype=np.float64)
    for train, held_out in GroupKFold(n_splits=n_folds).split(X, z, groups):
        model = clone(estimator).fit(X.iloc[train], z[train])
        predictions[held_out] = model.predict(X.iloc[held_out])
    return np.abs(z - predictions)


class NormalizedConformalRegressor(SplitConformalRegressor):
    """Split conformal intervals scaled by a fitted model of the residual spread.

    Parameters
    ----------
    estimator : estimator
        Unfitted point regressor that takes the pre-release feature frame
        and the modelling-scale target.
    scale_estimator : estimator
        Unfitted regressor that takes the same frame and is fitted on the
        absolute residuals of the point model.
    alpha : float, default 0.1
        Nominal miscoverage of the interval.
    calibration_years : int, default 2
        Number of latest release years of the training rows that form the
        calibration set.
    scale_folds : int or None, default 3
        Number of title folds for the cross-fitted residuals of the scale
        target, or None for the in-sample residuals of the point model.
    scale_floor : float, default 0.05
        Lower bound of the scale as a fraction of the mean absolute residual
        of the proper training set, in (0, 1].
    scale_link : {"identity", "log"}, default "identity"
        Whether the scale model is fitted on the absolute residuals or on the
        logarithm of the floored ones, with its exponential as the scale.

    Attributes
    ----------
    estimator_, calibration_years_, n_train_, n_calibration_
        As for :class:`vgsales.models.conformal.SplitConformalRegressor`.
    scale_estimator_ : estimator
        Scale model fitted on the proper training set.
    mean_abs_residual_ : float
        Mean absolute residual :math:`\\bar r` of the scale target.
    scale_floor_ : float
        Lower bound :math:`c \\, \\bar r` of the scale.
    scores_ : numpy.ndarray
        Normalized scores of the calibration rows.
    quantile_ : float
        Conformal quantile :math:`\\hat q` of the normalized scores.
    top_floored_share_ : float
        Share of rows with the scale at its floor among the largest tenth of
        the calibration scores.
    """

    # Estimators pickled before the option existed fitted the residuals.
    scale_link = IDENTITY_LINK

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        scale_estimator: BaseEstimator | None = None,
        alpha: float = 0.1,
        calibration_years: int = 2,
        scale_folds: int | None = 3,
        scale_floor: float = 0.05,
        scale_link: str = IDENTITY_LINK,
    ) -> None:
        super().__init__(
            estimator=estimator, alpha=alpha, calibration_years=calibration_years
        )
        self.scale_estimator = scale_estimator
        self.scale_folds = scale_folds
        self.scale_floor = scale_floor
        self.scale_link = scale_link

    def _check_scale_params(self) -> None:
        if self.scale_estimator is None:
            raise ValueError("a scale estimator is required")
        folds = self.scale_folds
        if folds is not None and (
            isinstance(folds, bool) or not isinstance(folds, int) or folds < 2
        ):
            raise ValueError(
                f"scale_folds must be None or an integer >= 2, got {folds}"
            )
        floor = self.scale_floor
        if isinstance(floor, bool) or not isinstance(floor, int | float):
            raise TypeError(f"scale_floor must be a number, got {floor!r}")
        if not 0.0 < floor <= 1.0:
            raise ValueError(f"scale_floor must lie in (0, 1], got {floor}")
        if self.scale_link not in SCALE_LINKS:
            raise ValueError(
                f"scale_link must be one of {SCALE_LINKS}, got {self.scale_link!r}"
            )

    def fit(self, X: pd.DataFrame, y: ArrayLike) -> NormalizedConformalRegressor:
        """Fit the point and scale models on the earlier years, then calibrate.

        Parameters
        ----------
        X : pandas.DataFrame
            Pre-release feature frame with the ``release_year`` column.
        y : array-like of float
            Target on the modelling scale.

        Returns
        -------
        NormalizedConformalRegressor
            The fitted estimator.
        """
        self._check_scale_params()
        super().fit(X, y)
        return self

    def _fit_auxiliary(self, X: pd.DataFrame, z: np.ndarray) -> None:
        if self.scale_folds is None:
            residuals = np.abs(z - self.estimator_.predict(X))
        else:
            residuals = cross_fitted_residuals(self.estimator, X, z, self.scale_folds)
        mean = float(residuals.mean())
        if not mean > 0.0:
            raise ValueError("the residuals of the point model are all zero")
        self.mean_abs_residual_ = mean
        self.scale_floor_ = float(self.scale_floor) * mean
        target = self._scale_target(residuals)
        self.scale_estimator_ = clone(self.scale_estimator).fit(X, target)

    def _scale_target(self, residuals: np.ndarray) -> np.ndarray:
        """Target of the scale model: the residuals or the log of the floored ones."""
        if self.scale_link == LOG_LINK:
            return np.log(np.maximum(residuals, self.scale_floor_))
        return residuals

    def _calibrate(self, X: pd.DataFrame) -> None:
        n_top = int(np.ceil(TOP_SHARE * self.scores_.size))
        top = np.argsort(self.scores_, kind="stable")[-n_top:]
        at_floor = self.predict_scale(X.iloc[top]) <= self.scale_floor_
        self.top_floored_share_ = float(at_floor.mean())

    def predict_scale(self, X: pd.DataFrame) -> np.ndarray:
        """Floored scale :math:`\\hat\\sigma(x)` of each row of ``X``."""
        check_is_fitted(self, "scale_estimator_")
        prediction = np.asarray(self.scale_estimator_.predict(X), dtype=np.float64)
        if self.scale_link == LOG_LINK:
            prediction = np.exp(prediction)
        return np.maximum(prediction, self.scale_floor_)

    def _scores(self, X: pd.DataFrame, z: np.ndarray) -> np.ndarray:
        """Absolute residuals of the calibration rows divided by their scale."""
        return np.abs(z - self.estimator_.predict(X)) / self.predict_scale(X)

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper bounds of the normalized interval on the modelling scale."""
        check_is_fitted(self, "quantile_")
        center = self.predict(X)
        half_width = self.quantile_ * self.predict_scale(X)
        return center - half_width, center + half_width

    def interval_diagnostics(self, X: pd.DataFrame) -> dict[str, float]:
        """Summarise how the interval width varies over the batch ``X``.

        Returns
        -------
        dict of str to float
            The keys of :data:`DIAGNOSTICS`: the ratio of the 90th to the
            10th percentile of the scale over the batch, the share of rows
            whose scale is at the floor, and that share among the largest
            tenth of the calibration scores. All are NaN for an empty batch.
        """
        if not len(X):
            return dict.fromkeys(DIAGNOSTICS, float("nan"))
        scale = self.predict_scale(X)
        low, high = np.quantile(scale, [0.1, 0.9])
        return {
            "scale_spread": float(high / low),
            "floored_share": float(np.mean(scale <= self.scale_floor_)),
            "top_floored_share": self.top_floored_share_,
        }
