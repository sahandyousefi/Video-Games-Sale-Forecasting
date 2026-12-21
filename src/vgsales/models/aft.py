r"""XGBoost with the accelerated failure time loss for censored sales.

Barnwal, Cho and Hocking (2022) fit boosted trees to labels that are intervals
:math:`[l_i, u_i]` of a positive outcome :math:`Y_i`, under the accelerated failure
time model :math:`\log Y_i = T(x_i) + \sigma \varepsilon_i`. With
:math:`Y = 1 + \text{sales}` and the ``log1p`` target transform,
:math:`\log Y_i = z_i` is the modelling scale, a release with final sales has
:math:`l_i = u_i = 1 + y_i`, and a release inside the censoring window has
:math:`l_i = 1 + y_i` and :math:`u_i = \infty`. For Gaussian errors the loss is the
negative log-likelihood of :mod:`vgsales.models.censored` with the linear predictor
replaced by a tree ensemble. Its assumption on the censoring points, and the bias
when recorded sales grow with lifetime sales, carry over.

XGBoost takes :math:`\sigma` as a constant. Here it is the maximum likelihood
estimate of :class:`vgsales.models.censored.TobitRidge` on the standardized inputs
of the same rows. The labels are passed as
:math:`\exp\{(z_i - \bar z) / \hat\sigma\}` with a unit scale, so that the hessian
of a row with final sales is one, as for the squared error. Penalties and minimum
hessian sums then have the meaning they have for ``xgboost``, and without censored
rows the two models coincide up to single precision, apart from standardized
residuals beyond 15, whose gradient XGBoost clips for this loss.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.preprocessing import StandardScaler

from vgsales.config import FeatureConfig
from vgsales.models.boosting import XGBoostRegressor, build_boosting, require
from vgsales.models.censored import TobitRidge, censoring_flags

__all__ = ["AFTBooster", "XGBoostAFTRegressor", "make_aft"]

# Largest exponent whose exponential is finite in the single precision of labels.
_MAX_EXPONENT = 88.0


class AFTBooster:
    """Native XGBoost booster trained on interval-valued labels.

    The scikit-learn interface of XGBoost does not accept interval labels.

    Parameters
    ----------
    params : dict
        Booster parameters under their native names.
    n_estimators : int
        Maximum number of rounds.
    early_stopping_rounds : int, optional
        Rounds without improvement of the validation loss after which boosting
        stops.

    Attributes
    ----------
    location_, scale_ : float
        Constants :math:`\\bar z` and :math:`\\hat\\sigma` of the standardized labels.
    best_iteration : int
        Index of the best round under early stopping, else of the last round.
    """

    def __init__(
        self,
        params: dict[str, Any],
        n_estimators: int,
        early_stopping_rounds: int | None = None,
    ) -> None:
        self.params = dict(params)
        self.n_estimators = n_estimators
        self.early_stopping_rounds = early_stopping_rounds

    def set_params(self, **params: Any) -> AFTBooster:
        """Update the booster parameters."""
        self.params.update(params)
        return self

    def _matrix(
        self, X: np.ndarray, bounds: np.ndarray, weight: np.ndarray | None = None
    ) -> Any:
        exponents = (bounds - self.location_) / self.scale_
        if exponents[:, 0].max() > _MAX_EXPONENT:
            raise ValueError(
                f"the residual scale {self.scale_:.3g} is too small for the range of "
                "the target"
            )
        matrix = require("xgboost").DMatrix(X, weight=weight)
        with np.errstate(over="ignore"):
            labels = np.exp(exponents)
        matrix.set_float_info("label_lower_bound", labels[:, 0])
        matrix.set_float_info("label_upper_bound", labels[:, 1])
        return matrix

    def fit(
        self,
        X: np.ndarray,
        bounds: np.ndarray,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> AFTBooster:
        """Estimate the label scale and train the booster.

        Parameters
        ----------
        X : numpy.ndarray
            Model matrix without missing values.
        bounds : numpy.ndarray of shape (n_samples, 2)
            Lower and upper bound of every target on the modelling scale.
        eval_set : tuple of numpy.ndarray, optional
            Model matrix and bounds of the rows that stop the training.
        sample_weight : numpy.ndarray, optional
            Row weights.

        Returns
        -------
        AFTBooster
            The fitted booster.
        """
        lower, censored = bounds[:, 0], np.isinf(bounds[:, 1])
        linear = TobitRidge().fit(
            StandardScaler().fit_transform(X), lower, sample_weight, censored
        )
        self.scale_ = linear.scale_
        self.location_ = float(np.average(lower, weights=sample_weight))
        evals = [] if eval_set is None else [(self._matrix(*eval_set), "validation")]
        self.booster_ = require("xgboost").train(
            self.params,
            self._matrix(X, bounds, sample_weight),
            num_boost_round=self.n_estimators,
            evals=evals,
            early_stopping_rounds=self.early_stopping_rounds,
            verbose_eval=False,
        )
        self.best_iteration = self.n_estimators - 1
        if self.early_stopping_rounds is not None:
            self.best_iteration = int(self.booster_.best_iteration)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the uncensored target on the modelling scale."""
        margin = self.booster_.predict(
            require("xgboost").DMatrix(X),
            output_margin=True,
            iteration_range=(0, self.best_iteration + 1),
        )
        return self.location_ + self.scale_ * margin.astype(np.float64)


class XGBoostAFTRegressor(XGBoostRegressor):
    """XGBoost that takes the sales of censored releases as lower bounds.

    The inputs and parameters are those of
    :class:`vgsales.models.boosting.XGBoostRegressor`; keyword arguments of the
    booster use its native names. The feature frame must carry the ``censored``
    flag while fitting. Early stopping minimizes the loss on the inner validation
    fold, whose censored rows enter as lower bounds too. ``validation_rmse_`` takes
    their recorded sales as final.
    """

    def _labels(self, X: pd.DataFrame, z: np.ndarray) -> np.ndarray:
        upper = np.where(censoring_flags(X), np.inf, z)
        return np.column_stack([z, upper])

    def _make_booster(self, n_estimators: int, early_stopping: bool) -> AFTBooster:
        require("xgboost")
        params = self._booster_params(
            {
                "objective": "survival:aft",
                "eval_metric": "aft-nloglik",
                "aft_loss_distribution": "normal",
                "aft_loss_distribution_scale": 1.0,
                # Zero on the log scale, the mean of the standardized labels.
                "base_score": 1.0,
                "learning_rate": self.learning_rate,
                "seed": self.random_state,
            }
        )
        rounds = self.early_stopping_rounds if early_stopping else None
        return AFTBooster(params, n_estimators, rounds)

    def _fit_booster(
        self,
        booster: AFTBooster,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: tuple[np.ndarray, np.ndarray] | None,
        sample_weight: ArrayLike | None = None,
    ) -> None:
        weights = None if sample_weight is None else np.asarray(sample_weight)
        booster.fit(X, y, eval_set, weights)


def make_aft(config: FeatureConfig | None = None, **params: Any) -> XGBoostAFTRegressor:
    """Build an unfitted :class:`XGBoostAFTRegressor`.

    Parameters are as for :func:`vgsales.models.boosting.make_boosting`.
    """
    return build_boosting(XGBoostAFTRegressor, config, params)
