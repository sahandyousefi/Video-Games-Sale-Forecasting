r"""Fit on the modelling scale of the target, predict on the original scale.

With the ``log1p`` transform a model fits :math:`z = \log(1 + y)`. If
:math:`z = m(x) + \varepsilon` with :math:`E[\varepsilon \mid x] = 0`, the
naive retransformation :math:`\hat y = e^{\hat m(x)} - 1` estimates the
geometric mean of :math:`1 + y` minus one, which lies below the conditional
mean whenever :math:`\varepsilon` has positive variance. When the errors are
independent of :math:`x`,

.. math::

    E[y \mid x] = e^{m(x)}\, E[e^{\varepsilon}] - 1,

and the smearing estimate of Duan (1983) replaces :math:`E[e^{\varepsilon}]`
by the mean of :math:`e^{r_i}` over residuals :math:`r_i`. In-sample
residuals of flexible models understate the error of new forecasts, so by
default the residuals are taken out of sample: the model is fitted on the
training rows before the latest ``validation_years``, its residuals on those
years give the smearing factor, and the model is then refitted on all rows.
Out-of-sample residuals also carry any shift in the level of :math:`z`
between the earlier and the latest years, so the factor corrects such a
shift together with the retransformation bias.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.utils.validation import check_is_fitted

from vgsales.config import RETRANSFORMS, TARGET_TRANSFORMS, TargetConfig
from vgsales.models.conformal import calibration_split

__all__ = [
    "RETRANSFORMS",
    "SmearedTargetRegressor",
    "smearing_factor",
    "with_target_transform",
    "wrap_target",
]


def smearing_factor(residuals: ArrayLike) -> float:
    r"""Return the smearing factor :math:`n^{-1} \sum_i e^{r_i}` of Duan (1983).

    Parameters
    ----------
    residuals : array-like of float
        Residuals :math:`z_i - \hat m(x_i)` on the log scale.

    Raises
    ------
    ValueError
        If ``residuals`` is empty or holds non-finite values.
    """
    values = np.asarray(residuals, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("residuals must not be empty")
    if not np.isfinite(values).all():
        raise ValueError("residuals must be finite")
    return float(np.mean(np.exp(values)))


def _subset(params: dict[str, Any], idx: np.ndarray, n: int) -> dict[str, Any]:
    out = {}
    for name, value in params.items():
        if value is not None and not np.isscalar(value) and len(value) == n:
            value = np.asarray(value)[idx]
        out[name] = value
    return out


class SmearedTargetRegressor(TransformedTargetRegressor):
    r"""Log1p target model whose forecasts in units estimate the conditional mean.

    Parameters
    ----------
    regressor : estimator
        Unfitted regressor or pipeline fitted on :math:`\log(1 + y)`.
    validation_years : int or None, default 2
        Number of latest release years whose out-of-sample residuals give the
        smearing factor, with titles purged across the boundary. ``None``
        uses the in-sample residuals of the final fit, as in Duan (1983).

    Attributes
    ----------
    regressor_ : estimator
        The regressor fitted on all rows.
    smearing_factor_ : float
        Mean of :math:`e^{r_i}` over the residuals used.
    n_smearing_ : int
        Number of residuals used.

    Notes
    -----
    :meth:`predict` returns :math:`(1 + \hat y_{naive})\, \hat S - 1` and
    :meth:`predict_naive` returns :math:`\hat y_{naive} = e^{\hat z} - 1`.
    Quantiles are equivariant under the monotone map :math:`z \mapsto e^z - 1`,
    so interval bounds derived from :attr:`regressor_` are not smeared.
    """

    def __init__(
        self,
        regressor: BaseEstimator | None = None,
        *,
        validation_years: int | None = 2,
    ) -> None:
        super().__init__(regressor=regressor, func=np.log1p, inverse_func=np.expm1)
        self.validation_years = validation_years

    def _residuals(
        self, X: pd.DataFrame, y: np.ndarray, fit_params: dict[str, Any]
    ) -> np.ndarray:
        if self.validation_years is None:
            return np.log1p(y) - np.asarray(self.regressor_.predict(X)).ravel()
        fit_idx, val_idx = calibration_split(X, self.validation_years)
        first = TransformedTargetRegressor(
            regressor=clone(self.regressor), func=np.log1p, inverse_func=np.expm1
        )
        first.fit(X.iloc[fit_idx], y[fit_idx], **_subset(fit_params, fit_idx, len(y)))
        predicted = np.asarray(first.regressor_.predict(X.iloc[val_idx])).ravel()
        return np.log1p(y[val_idx]) - predicted

    def fit(
        self, X: pd.DataFrame, y: ArrayLike, **fit_params: Any
    ) -> SmearedTargetRegressor:
        """Fit the regressor on all rows and estimate the smearing factor.

        Parameters
        ----------
        X : pandas.DataFrame
            Feature frame with ``release_year`` and, for purging,
            ``title_key`` when ``validation_years`` is set.
        y : array-like of float
            Observed sales on the original scale.
        **fit_params
            Passed to the regressor; arrays with one value per row are
            subset for the fit on the earlier years.

        Returns
        -------
        SmearedTargetRegressor
            The fitted estimator.
        """
        if self.validation_years is not None and (
            isinstance(self.validation_years, bool)
            or not isinstance(self.validation_years, int)
            or self.validation_years < 1
        ):
            raise ValueError("validation_years must be a positive integer or None")
        target = np.asarray(y, dtype=np.float64)
        super().fit(X, target, **fit_params)
        residuals = self._residuals(X, target, fit_params)
        self.smearing_factor_ = smearing_factor(residuals)
        self.n_smearing_ = int(residuals.size)
        return self

    def predict_naive(self, X: pd.DataFrame) -> np.ndarray:
        r"""Return the naive forecasts :math:`e^{\hat z} - 1`."""
        return np.asarray(super().predict(X), dtype=np.float64)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return the smeared forecasts of mean sales in millions of units."""
        check_is_fitted(self, "smearing_factor_")
        return (1.0 + self.predict_naive(X)) * self.smearing_factor_ - 1.0


def with_target_transform(
    estimator: BaseEstimator,
    transform: str,
    *,
    retransform: str = "naive",
    smearing_years: int | None = 2,
) -> BaseEstimator:
    r"""Wrap a regressor so that it learns the transformed target.

    Parameters
    ----------
    estimator : estimator
        Unfitted scikit-learn regressor or pipeline.
    transform : {"log1p", "identity"}
        Transform from ``target.transform`` in the configuration.
    retransform : {"naive", "smearing"}, default "naive"
        Back-transformation of ``log1p`` forecasts to units.
    smearing_years : int or None, default 2
        ``validation_years`` of :class:`SmearedTargetRegressor`.

    Returns
    -------
    estimator
        For ``"log1p"``, a ``TransformedTargetRegressor`` that fits
        ``estimator`` on :math:`\log(1 + y)` and returns
        :math:`\exp(\hat z) - 1`, or with ``retransform="smearing"`` a
        :class:`SmearedTargetRegressor`. For ``"identity"``, ``estimator``
        itself. In all cases :meth:`fit` takes and :meth:`predict` returns
        sales on the original scale.

    Raises
    ------
    ValueError
        If ``transform`` or ``retransform`` is not supported, or smearing is
        requested without the ``log1p`` transform.
    """
    if transform not in TARGET_TRANSFORMS:
        raise ValueError(
            f"transform must be one of {TARGET_TRANSFORMS}, got {transform!r}"
        )
    if retransform not in RETRANSFORMS:
        raise ValueError(
            f"retransform must be one of {RETRANSFORMS}, got {retransform!r}"
        )
    if transform == "identity":
        if retransform != "naive":
            raise ValueError("smearing applies to the log1p transform only")
        return estimator
    if retransform == "smearing":
        return SmearedTargetRegressor(estimator, validation_years=smearing_years)
    return TransformedTargetRegressor(
        regressor=estimator, func=np.log1p, inverse_func=np.expm1
    )


def wrap_target(estimator: BaseEstimator, target: TargetConfig) -> BaseEstimator:
    """Wrap ``estimator`` with the transform and retransform of ``target``.

    Parameters
    ----------
    estimator : estimator
        Unfitted scikit-learn regressor or pipeline.
    target : TargetConfig
        The ``target`` section of the configuration.

    Returns
    -------
    estimator
        See :func:`with_target_transform`.
    """
    return with_target_transform(
        estimator,
        target.transform,
        retransform=target.retransform,
        smearing_years=target.smearing_years,
    )
