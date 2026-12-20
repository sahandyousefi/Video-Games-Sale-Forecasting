r"""Exponential recency weights over release years.

The relation between pre-release attributes and lifetime sales changes with
the market: platform generations, the share of digital distribution and the
population of titles that VGChartz tracks all shift across release years.
Rows from old release years are then less informative about the next release
years than recent rows, and an unweighted fit averages over the whole
history.

Let :math:`t_i` be the release year of training row :math:`i`, :math:`T` the
latest release year among the training rows and :math:`h > 0` the half-life
in years. The recency weight of row :math:`i` is

.. math::

    w_i = c\, 2^{-(T - t_i)/h},

which halves with every :math:`h` years of release age. The constant
:math:`c` scales the weights to mean one over the training rows, so that
regularisation expressed in sums of weights (the ridge penalty against the
weighted squared error, minimum hessian sums in tree leaves) keeps the scale
it has in an unweighted fit. :math:`h = \infty` gives equal weights.

The effective sample size of Kish (1965),

.. math::

    n_{\mathrm{eff}} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2},

counts the equally weighted rows that the weighted sample is worth. A short
half-life lowers the bias from older market conditions and raises the
variance of the fit through a smaller :math:`n_{\mathrm{eff}}`; the half-life
is chosen on the release-year folds by
:func:`vgsales.evaluation.recency.select_half_life`.

The weights enter the final estimator only. Encoders of the preprocessing
pipeline, including the temporal target encoder, are fitted unweighted.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted, has_fit_parameter

from vgsales.data.temporal import RELEASE_YEAR

__all__ = [
    "RecencyWeightedRegressor",
    "accepts_sample_weight",
    "check_half_life",
    "effective_sample_size",
    "final_step",
    "recency_weights",
    "sample_weight_params",
]


def check_half_life(half_life: float | None) -> float | None:
    """Validate a half-life in years.

    Returns
    -------
    float or None
        The half-life as a float, or None for equal weights (also returned
        for an infinite half-life).

    Raises
    ------
    TypeError
        If ``half_life`` is not a number or None.
    ValueError
        If ``half_life`` is not positive.
    """
    if half_life is None:
        return None
    if isinstance(half_life, bool) or not isinstance(half_life, int | float):
        raise TypeError(f"half_life must be a number or None, got {half_life!r}")
    if math.isnan(half_life) or half_life <= 0:
        raise ValueError(f"half_life must be positive, got {half_life}")
    return None if math.isinf(half_life) else float(half_life)


def recency_weights(
    release_year: ArrayLike,
    half_life: float | None,
    reference_year: int | None = None,
) -> np.ndarray:
    """Return recency weights with mean one.

    Parameters
    ----------
    release_year : array-like of int
        Release year of each row.
    half_life : float or None
        Half-life in years; None or ``inf`` gives equal weights.
    reference_year : int, optional
        Year of weight one before scaling, by default the latest release
        year. Rows released after it are not up-weighted beyond it.

    Returns
    -------
    numpy.ndarray
        Positive weights with mean one.

    Raises
    ------
    ValueError
        If ``release_year`` is empty or not finite, or ``half_life`` is not
        positive.
    """
    years = np.asarray(release_year, dtype=np.float64).ravel()
    if years.size == 0:
        raise ValueError("release_year must not be empty")
    if not np.isfinite(years).all():
        raise ValueError("release_year must be finite")
    half_life = check_half_life(half_life)
    if half_life is None:
        return np.ones(years.size)
    latest = years.max() if reference_year is None else float(reference_year)
    age = np.clip(latest - years, 0.0, None)
    # Ages are shifted by their minimum so that the largest raw weight is one
    # and no weight underflows before the scaling.
    raw = np.exp2(-(age - age.min()) / half_life)
    return raw / raw.mean()


def effective_sample_size(weights: ArrayLike) -> float:
    """Return the effective sample size of Kish (1965).

    Raises
    ------
    ValueError
        If ``weights`` is empty, holds negative or non-finite values or sums
        to zero.
    """
    values = np.asarray(weights, dtype=np.float64).ravel()
    if values.size == 0 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("weights must be non-empty, finite and non-negative")
    total = values.sum()
    if total == 0:
        raise ValueError("weights must not sum to zero")
    return float(total**2 / np.sum(values**2))


def final_step(estimator: BaseEstimator) -> tuple[BaseEstimator, str]:
    """Return the final estimator and the prefix of its fit parameters.

    For a pipeline these are its last step and ``<step>__``, otherwise
    ``estimator`` itself and the empty string.
    """
    if isinstance(estimator, Pipeline):
        name, final = estimator.steps[-1]
        return final, f"{name}__"
    return estimator, ""


def accepts_sample_weight(estimator: BaseEstimator) -> bool:
    """Return whether ``estimator``, or the last step of a pipeline, takes weights."""
    final, _ = final_step(estimator)
    return has_fit_parameter(final, "sample_weight")


def sample_weight_params(
    estimator: BaseEstimator, weights: np.ndarray
) -> dict[str, np.ndarray]:
    """Return the keyword arguments that pass ``weights`` to the final estimator.

    For a pipeline the weights are routed to its last step.

    Raises
    ------
    TypeError
        If the final estimator does not accept sample weights.
    """
    final, prefix = final_step(estimator)
    if not has_fit_parameter(final, "sample_weight"):
        raise TypeError(f"{type(final).__name__} does not accept sample weights")
    return {f"{prefix}sample_weight": weights}


class RecencyWeightedRegressor(RegressorMixin, BaseEstimator):
    """Fit a regressor with exponential recency weights over release years.

    Parameters
    ----------
    regressor : estimator
        Unfitted regressor or pipeline whose final estimator accepts
        ``sample_weight``. It receives the full feature frame.
    half_life : float or None, default None
        Half-life in years. None fits ``regressor`` without weights.

    Attributes
    ----------
    regressor_ : estimator
        The fitted clone of ``regressor``.
    reference_year_ : int
        Latest release year of the training rows.
    effective_size_ : float
        Kish effective sample size of the training weights.
    n_features_in_ : int
        Number of input columns.
    feature_names_in_ : numpy.ndarray
        Names of the input columns.
    """

    def __init__(
        self, regressor: BaseEstimator | None = None, half_life: float | None = None
    ) -> None:
        self.regressor = regressor
        self.half_life = half_life

    def fit(self, X: pd.DataFrame, y: ArrayLike) -> RecencyWeightedRegressor:
        """Compute the weights of the training rows and fit the regressor.

        Parameters
        ----------
        X : pandas.DataFrame
            Feature frame with the ``release_year`` column.
        y : array-like of float
            Target on the modelling scale.

        Returns
        -------
        RecencyWeightedRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``X`` has no ``release_year`` column or ``half_life`` is not
            positive.
        TypeError
            If weights are requested and the regressor does not accept them.
        """
        if self.regressor is None:
            raise ValueError("regressor must be given")
        if not isinstance(X, pd.DataFrame) or RELEASE_YEAR not in X.columns:
            raise ValueError(f"X must be a DataFrame with a '{RELEASE_YEAR}' column")
        half_life = check_half_life(self.half_life)
        weights = recency_weights(X[RELEASE_YEAR], half_life)
        self.regressor_ = clone(self.regressor)
        params: dict[str, Any] = {}
        if half_life is not None:
            params = sample_weight_params(self.regressor_, weights)
        self.regressor_.fit(X, y, **params)
        self.reference_year_ = int(X[RELEASE_YEAR].max())
        self.effective_size_ = effective_sample_size(weights)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict with the fitted regressor."""
        check_is_fitted(self, "regressor_")
        return np.asarray(self.regressor_.predict(X), dtype=np.float64)
