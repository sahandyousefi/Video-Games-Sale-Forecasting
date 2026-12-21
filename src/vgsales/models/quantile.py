r"""LightGBM quantile regression for central prediction intervals.

For a nominal miscoverage :math:`\alpha`, three conditional quantiles of the
modelling-scale target :math:`z = \log(1 + y)` are estimated at the levels
:math:`\tau \in \{\alpha / 2, 1 / 2, 1 - \alpha / 2\}`. Each level gets its
own LightGBM model (Ke et al., 2017) trained on the pinball loss
:math:`\rho_\tau` (Koenker and Bassett, 1978), with the preprocessing and
native categorical splits of :class:`vgsales.models.boosting.LightGBMRegressor`.
The number of rounds of each model is selected by temporal early stopping on
the pinball loss at its own level, evaluated on the latest
``validation_years`` of the training rows, so the outer validation years of a
cross-validation fold never influence it.

Quantiles estimated separately can cross. The three predictions of each row
are sorted, the rearrangement of Chernozhukov et al. (2010), which yields
monotone quantile estimates and does not increase their :math:`L^p`
distance to the true quantile function. The median is the point prediction,
and :math:`[\hat q_{\alpha/2}, \hat q_{1-\alpha/2}]` is the interval. Because
quantiles are equivariant under the monotone map :math:`z \mapsto e^z - 1`,
the bounds back-transformed to the original scale are quantiles of the
sales :math:`y` at the same levels.

Quantile regression targets nominal coverage only asymptotically and under
a correctly specified model; the coverage on later release years is checked
empirically and can be corrected by conformal calibration.

Three quantiles describe the predictive distribution only coarsely.
:class:`QuantileGridRegressor` estimates the quantiles at the :math:`K`
equally spaced levels :math:`\tau_k = k / (K + 1)`, :math:`k = 1, \dots,
K`, one LightGBM model per level, and rearranges them in the same way. On
this grid the mean pinball loss :math:`\mathrm{CRPS}_K` of
:mod:`vgsales.evaluation.probabilistic` approximates the CRPS of the
distribution, and the grid contains the median and the bounds of the
central interval when :math:`(K + 1) \alpha / 2` is an integer and
:math:`K` is odd, for example :math:`K = 19` for :math:`\alpha = 0.1`. The
:math:`K` models are fitted independently, so the cost of a fit grows
linearly in :math:`K`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor

from vgsales.config import FeatureConfig
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.evaluation.probabilistic import quantile_grid
from vgsales.models.boosting import WRAPPER_PARAMS, LightGBMRegressor


def _check_level(value: float, name: str) -> float:
    if not 0.0 < float(value) < 1.0:
        raise ValueError(f"{name} must lie strictly between 0 and 1, got {value}")
    return float(value)


def interval_levels(alpha: float) -> tuple[float, float, float]:
    """Quantile levels of the lower bound, the median and the upper bound.

    Raises
    ------
    ValueError
        If ``alpha`` lies outside (0, 1).
    """
    alpha = _check_level(alpha, "alpha")
    return (alpha / 2, 0.5, 1 - alpha / 2)


def rearrange_quantiles(quantiles: ArrayLike) -> np.ndarray:
    """Sort the predicted quantiles of each row into increasing order.

    Parameters
    ----------
    quantiles : array-like of shape (n_rows, n_levels)
        Predictions for increasing quantile levels.

    Returns
    -------
    numpy.ndarray
        Row-wise sorted copy.
    """
    values = np.asarray(quantiles, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("quantiles must be a two-dimensional array")
    return np.sort(values, axis=1)


class LightGBMQuantileRegressor(LightGBMRegressor):
    """LightGBM on the pinball loss at one quantile level.

    Parameters
    ----------
    quantile : float, default 0.5
        Quantile level :math:`\\tau` in (0, 1). The training objective and
        the early-stopping metric are the pinball loss at this level.
    config, n_estimators, learning_rate, early_stopping_rounds,
    validation_years, refit, random_state, params
        As for :class:`vgsales.models.boosting.LightGBMRegressor`.
    """

    def __init__(
        self,
        quantile: float = 0.5,
        config: FeatureConfig | None = None,
        n_estimators: int = 2000,
        learning_rate: float = 0.05,
        early_stopping_rounds: int = 100,
        validation_years: int = 2,
        refit: bool = True,
        random_state: int = 0,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            config=config,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            early_stopping_rounds=early_stopping_rounds,
            validation_years=validation_years,
            refit=refit,
            random_state=random_state,
            params=params,
        )
        self.quantile = quantile

    def _check_params(self) -> None:
        super()._check_params()
        _check_level(self.quantile, "quantile")

    def _objective(self) -> dict[str, Any]:
        return {
            "objective": "quantile",
            "alpha": float(self.quantile),
            "metric": "quantile",
        }


class QuantileIntervalRegressor(RegressorMixin, BaseEstimator):
    """Median and central interval from three LightGBM quantile models.

    Parameters
    ----------
    alpha : float, default 0.1
        Nominal miscoverage of the central interval.
    config : FeatureConfig, optional
        Feature configuration of the preprocessing pipeline.
    n_estimators, learning_rate, early_stopping_rounds, validation_years,
    refit, random_state, params
        Passed to every :class:`LightGBMQuantileRegressor`.

    Attributes
    ----------
    levels_ : tuple of float
        Quantile levels of the lower bound, the median and the upper bound.
    interval_index_ : tuple of int
        Positions in ``levels_`` of the lower bound, the median and the
        upper bound.
    models_ : list of LightGBMQuantileRegressor
        Fitted model of each level.
    n_estimators_ : tuple of int
        Selected number of rounds of each model.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        config: FeatureConfig | None = None,
        n_estimators: int = 2000,
        learning_rate: float = 0.05,
        early_stopping_rounds: int = 100,
        validation_years: int = 2,
        refit: bool = True,
        random_state: int = 0,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        self.alpha = alpha
        self.config = config
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_years = validation_years
        self.refit = refit
        self.random_state = random_state
        self.params = params

    def _base_model(self) -> LightGBMQuantileRegressor:
        return LightGBMQuantileRegressor(
            config=self.config,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            early_stopping_rounds=self.early_stopping_rounds,
            validation_years=self.validation_years,
            refit=self.refit,
            random_state=self.random_state,
            params=self.params,
        )

    def fit(self, X: pd.DataFrame, y: ArrayLike) -> QuantileIntervalRegressor:
        """Fit one quantile model per level on the modelling-scale target.

        Parameters
        ----------
        X : pandas.DataFrame
            Pre-release feature frame with the ``release_year`` column.
        y : array-like of float
            Target on the modelling scale.

        Returns
        -------
        QuantileIntervalRegressor
            The fitted estimator.
        """
        if not isinstance(X, pd.DataFrame) or RELEASE_YEAR not in X.columns:
            raise ValueError(f"X must be a DataFrame with a '{RELEASE_YEAR}' column")
        self.levels_, self.interval_index_ = self._levels()
        base = self._base_model()
        self.models_ = [
            clone(base).set_params(quantile=level).fit(X, y) for level in self.levels_
        ]
        self.n_estimators_ = tuple(model.n_estimators_ for model in self.models_)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def _levels(self) -> tuple[tuple[float, ...], tuple[int, int, int]]:
        return interval_levels(self.alpha), (0, 1, 2)

    def predict_quantiles(self, X: pd.DataFrame) -> np.ndarray:
        """Rearranged quantile predictions on the modelling scale.

        Returns
        -------
        numpy.ndarray of shape (n_rows, n_levels)
            Predictions at the levels of ``levels_``, sorted within each row;
            for this class the lower bound, the median and the upper bound.
        """
        columns = [model.predict(X) for model in self.models_]
        return rearrange_quantiles(np.column_stack(columns))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict the conditional median on the modelling scale."""
        return self.predict_quantiles(X)[:, self.interval_index_[1]]

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper bounds of the central interval on the modelling scale."""
        quantiles = self.predict_quantiles(X)
        lower, _, upper = self.interval_index_
        return quantiles[:, lower], quantiles[:, upper]


def grid_interval_index(n_levels: int, alpha: float) -> tuple[int, int, int]:
    """Positions of the interval levels on the grid :math:`k / (K + 1)`.

    Parameters
    ----------
    n_levels : int
        Number :math:`K` of grid levels.
    alpha : float
        Nominal miscoverage of the central interval.

    Returns
    -------
    tuple of int
        Zero-based positions of :math:`\\alpha / 2`, 1/2 and
        :math:`1 - \\alpha / 2` in
        :func:`vgsales.evaluation.probabilistic.quantile_grid`.

    Raises
    ------
    ValueError
        If ``n_levels`` is not a positive integer, ``alpha`` lies outside
        (0, 1) or a level of the interval is not on the grid.
    """
    levels = quantile_grid(n_levels)
    index: list[int] = []
    for level in interval_levels(alpha):
        # Levels are k / (K + 1); rounding tolerates binary representation.
        k = round(level * (n_levels + 1))
        if not (1 <= k <= n_levels and np.isclose(levels[k - 1], level)):
            raise ValueError(
                f"the grid of {n_levels} levels k / {n_levels + 1} does not "
                f"contain the level {level:g}; choose n_levels so that "
                f"(n_levels + 1) * alpha / 2 is an integer and n_levels is odd"
            )
        index.append(k - 1)
    lower, median, upper = index
    return lower, median, upper


class QuantileGridRegressor(QuantileIntervalRegressor):
    """Quantiles on an equally spaced grid from LightGBM quantile models.

    Parameters
    ----------
    n_levels : int, default 19
        Number :math:`K` of levels :math:`k / (K + 1)`. The grid must contain
        :math:`\\alpha / 2`, 1/2 and :math:`1 - \\alpha / 2`
        (:func:`grid_interval_index`).
    alpha, config, n_estimators, learning_rate, early_stopping_rounds,
    validation_years, refit, random_state, params
        As for :class:`QuantileIntervalRegressor`.

    Attributes
    ----------
    levels_ : tuple of float
        The grid levels.
    interval_index_ : tuple of int
        Positions in ``levels_`` of the lower bound, the median and the
        upper bound.
    models_, n_estimators_
        As for :class:`QuantileIntervalRegressor`, one entry per level.
    """

    def __init__(
        self,
        n_levels: int = 19,
        alpha: float = 0.1,
        config: FeatureConfig | None = None,
        n_estimators: int = 2000,
        learning_rate: float = 0.05,
        early_stopping_rounds: int = 100,
        validation_years: int = 2,
        refit: bool = True,
        random_state: int = 0,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            alpha=alpha,
            config=config,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            early_stopping_rounds=early_stopping_rounds,
            validation_years=validation_years,
            refit=refit,
            random_state=random_state,
            params=params,
        )
        self.n_levels = n_levels

    def _levels(self) -> tuple[tuple[float, ...], tuple[int, int, int]]:
        index = grid_interval_index(self.n_levels, self.alpha)
        return tuple(float(t) for t in quantile_grid(self.n_levels)), index

    def predict_quantile_grid(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Grid levels and the rearranged quantiles of each row.

        Returns
        -------
        levels : numpy.ndarray of shape (n_levels,)
            The grid levels.
        quantiles : numpy.ndarray of shape (n_rows, n_levels)
            Quantiles on the modelling scale, increasing within each row.
        """
        return np.asarray(self.levels_, dtype=np.float64), self.predict_quantiles(X)


def make_quantile_interval(
    alpha: float = 0.1, config: FeatureConfig | None = None, **params: Any
) -> QuantileIntervalRegressor:
    """Build an unfitted quantile interval model.

    Parameters
    ----------
    alpha : float, default 0.1
        Nominal miscoverage of the central interval.
    config : FeatureConfig, optional
        Feature configuration of the preprocessing pipeline.
    **params
        Arguments listed in :data:`vgsales.models.boosting.WRAPPER_PARAMS`;
        every other keyword is passed to the LightGBM boosters, as for
        :func:`vgsales.models.boosting.make_boosting`.

    Returns
    -------
    QuantileIntervalRegressor
        Unfitted estimator.
    """
    wrapper = {key: params.pop(key) for key in WRAPPER_PARAMS if key in params}
    return QuantileIntervalRegressor(
        alpha=alpha, config=config, params=params or None, **wrapper
    )


def make_quantile_grid(
    n_levels: int = 19,
    alpha: float = 0.1,
    config: FeatureConfig | None = None,
    **params: Any,
) -> QuantileGridRegressor:
    """Build an unfitted quantile grid model.

    Parameters
    ----------
    n_levels : int, default 19
        Number of grid levels.
    alpha, config, **params
        As for :func:`make_quantile_interval`.

    Returns
    -------
    QuantileGridRegressor
        Unfitted estimator.

    Raises
    ------
    ValueError
        If the grid does not contain the levels of the interval.
    """
    grid_interval_index(n_levels, alpha)
    wrapper = {key: params.pop(key) for key in WRAPPER_PARAMS if key in params}
    return QuantileGridRegressor(
        n_levels=n_levels, alpha=alpha, config=config, params=params or None, **wrapper
    )


def predict_sales_interval(
    model: BaseEstimator, X: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Interval bounds on the original scale from a fitted interval model.

    Parameters
    ----------
    model : estimator
        Fitted estimator with ``predict_interval``, either bare (fitted on
        sales) or wrapped by
        :func:`vgsales.models.target.with_target_transform`.
    X : pandas.DataFrame
        Feature frame.

    Returns
    -------
    tuple of numpy.ndarray
        Lower and upper bounds in millions of units.

    Raises
    ------
    TypeError
        If the model does not predict intervals.
    """
    if isinstance(model, TransformedTargetRegressor):
        inner, inverse = model.regressor_, model.inverse_func
    else:
        inner, inverse = model, None
    if not hasattr(inner, "predict_interval"):
        raise TypeError(f"{type(inner).__name__} does not predict intervals")
    lower, upper = inner.predict_interval(X)
    if inverse is not None:
        lower, upper = inverse(lower), inverse(upper)
    return np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
