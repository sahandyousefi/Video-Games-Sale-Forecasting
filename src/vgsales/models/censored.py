r"""Censored Gaussian regression of log sales with a ridge penalty.

The recorded sales of a release close to the data snapshot are a lower bound of
its lifetime sales. Let :math:`z_i` be the lifetime sales of release :math:`i`
on the modelling scale, :math:`c_i` the recorded value and :math:`\delta_i = 1`
when the release lies inside the censoring window, so that
:math:`z_i \ge c_i`, and :math:`z_i = c_i` otherwise. The model of Tobin (1958)
with one censoring point per row is

.. math::

    z_i = \beta_0 + x_i^\top \beta + \sigma \varepsilon_i,
    \qquad \varepsilon_i \sim \mathcal{N}(0, 1),

and :class:`TobitRidge` minimizes the penalized negative log-likelihood

.. math::

    -\sum_{\delta_i = 0} w_i \left[ \log \phi(r_i) - \log \sigma \right]
    - \sum_{\delta_i = 1} w_i \log \Phi(-r_i)
    + \frac{\alpha}{2 \sigma^2} \lVert \beta \rVert^2,
    \qquad r_i = \frac{c_i - \beta_0 - x_i^\top \beta}{\sigma},

with row weights :math:`w_i`. In the parameters :math:`\gamma = \beta / \sigma`,
:math:`\gamma_0 = \beta_0 / \sigma` and :math:`\theta = 1 / \sigma` the objective
is convex (Olsen, 1978), and the penalty becomes
:math:`\alpha \lVert \gamma \rVert^2 / 2`. It is minimized by Newton's method
with step halving. Without censored rows the coefficients are those of ridge
regression with penalty :math:`\alpha` on the squared error, and

.. math::

    \hat\sigma^2 = \frac{\sum_i w_i (c_i - \hat z_i)^2
                         + \alpha \lVert \hat\beta \rVert^2}{\sum_i w_i}.

The likelihood of a censored row assumes that, given :math:`x_i`, the censoring
point carries no information on :math:`z_i`. Recorded sales violate it: they
accumulate towards the lifetime sales, so :math:`c_i` grows with :math:`z_i`.
The bound :math:`z_i \ge c_i` holds for every censored row, but
:math:`P(z_i \ge c_i)` increases with the location whatever the recorded value
is, so the fit overstates the lifetime sales, by more the larger the share of
censored rows and the closer their recorded values are to the final ones. Taking
the recorded values as final has the opposite bias.

:class:`CensoredRegressor` reads the flags from the ``censored`` column of the
feature frame and passes them to the final estimator of a pipeline, so a censored
model is cross-validated, calibrated and served like any other. The encoders of
the preprocessing pipeline take the recorded values as final. The flags depend on
the snapshot date and are never model inputs.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.linalg import solve
from scipy.special import erfcx, log_ndtr
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from vgsales.config import FeatureConfig
from vgsales.data.temporal import CENSORED
from vgsales.features.pipeline import make_preprocessor
from vgsales.models.weighting import final_step, sample_weight_params

__all__ = [
    "CENSORED_NAMES",
    "CensoredRegressor",
    "TobitRidge",
    "censoring_flags",
    "check_censored",
    "inverse_mills_ratio",
    "make_censored",
]

CENSORED_NAMES: Final = ("tobit", "xgboost_aft")

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_ARMIJO = 1e-4
_MIN_STEP = 1e-12


def check_censored(censored: ArrayLike | None, n: int) -> np.ndarray:
    """Return the censoring flags of ``n`` rows, all False when None.

    Raises
    ------
    ValueError
        If ``censored`` does not hold ``n`` values of 0 or 1.
    """
    if censored is None:
        return np.zeros(n, dtype=bool)
    flags = np.asarray(censored)
    if flags.shape != (n,):
        raise ValueError(f"censored must hold {n} values")
    if not np.isin(flags, (0, 1)).all():
        raise ValueError("censored must hold booleans")
    return flags.astype(bool)


def inverse_mills_ratio(v: ArrayLike) -> np.ndarray:
    r"""Return :math:`\phi(v) / \Phi(v)`, the derivative of :math:`\log \Phi(v)`.

    Both terms underflow below :math:`v \approx -38`, so the ratio is computed
    from the scaled complementary error function :math:`e^{t^2} \mathrm{erfc}(t)`
    at :math:`t = -v / \sqrt 2`.
    """
    v = np.asarray(v, dtype=np.float64)
    return math.sqrt(2.0 / math.pi) / erfcx(-v / math.sqrt(2.0))


class TobitRidge(RegressorMixin, BaseEstimator):
    r"""Ridge-penalized Gaussian regression with right-censored targets.

    Parameters
    ----------
    alpha : float, default 1.0
        Positive penalty :math:`\alpha`, on the scale of the squared error as in
        ``sklearn.linear_model.Ridge``. The intercept is not penalized.
    max_iter : int, default 100
        Maximum number of Newton steps.
    tol : float, default 1e-10
        The fit stops when half the squared Newton decrement, an estimate of the
        distance to the minimum of the objective, is at most ``tol`` times the
        sum of the weights.

    Attributes
    ----------
    coef_ : numpy.ndarray
        Coefficients :math:`\beta`.
    intercept_ : float
        Intercept :math:`\beta_0`.
    scale_ : float
        Standard deviation :math:`\sigma` of the errors.
    n_censored_ : int
        Number of censored training rows.
    objective_ : float
        Penalized negative log-likelihood at the estimate.
    n_iter_ : int
        Number of Newton steps.
    n_features_in_ : int
        Number of input columns.
    """

    def __init__(
        self, alpha: float = 1.0, max_iter: int = 100, tol: float = 1e-10
    ) -> None:
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol

    def _check_params(self) -> None:
        if not (math.isfinite(self.alpha) and self.alpha > 0):
            raise ValueError("alpha must be positive and finite")
        if self.max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        if not self.tol > 0:
            raise ValueError("tol must be positive")

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        censored: ArrayLike | None = None,
    ) -> TobitRidge:
        """Fit the model by penalized maximum likelihood.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Numeric inputs, standardized when the penalty should treat them
            alike.
        y : array-like of shape (n_samples,)
            Recorded target on the modelling scale.
        sample_weight : array-like of float, optional
            Non-negative row weights.
        censored : array-like of bool, optional
            True for rows whose ``y`` is a lower bound. None treats every value
            as final.

        Returns
        -------
        TobitRidge
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter or an input is invalid, or fewer than two uncensored
            rows have a positive weight, in which case the scale is not
            identified.
        """
        self._check_params()
        inputs, z = check_X_y(X, y, dtype=np.float64, y_numeric=True)
        flags = check_censored(censored, len(z))
        weights = np.ones(len(z))
        if sample_weight is not None:
            weights = np.asarray(sample_weight, dtype=np.float64)
            if weights.shape != z.shape:
                raise ValueError(f"sample_weight must hold {len(z)} values")
            if not np.isfinite(weights).all() or (weights < 0).any():
                raise ValueError("sample_weight must be finite and non-negative")
        if np.count_nonzero(weights[~flags]) < 2:
            raise ValueError("at least two uncensored rows need a positive weight")

        start = Ridge(alpha=self.alpha).fit(inputs, z, sample_weight=weights)
        residuals = z - start.predict(inputs)
        scale = math.sqrt(np.average(residuals**2, weights=weights))
        if scale <= np.finfo(np.float64).eps * max(1.0, float(np.abs(z).max())):
            raise ValueError("the inputs fit the target exactly; no scale to estimate")
        params = np.concatenate([start.coef_, [start.intercept_, 1.0]]) / scale

        # The linear predictor of the scaled model is A @ params, with the sign
        # chosen so that it equals the argument of Phi for censored rows.
        design = np.column_stack([inputs, np.ones(len(z)), -z])
        penalty = np.full(design.shape[1], float(self.alpha))
        penalty[-2:] = 0.0
        params = self._minimize(design, flags, weights, penalty, params)

        self.scale_ = float(1.0 / params[-1])
        self.coef_ = params[:-2] * self.scale_
        self.intercept_ = float(params[-2] * self.scale_)
        self.n_censored_ = int(flags.sum())
        self.n_features_in_ = inputs.shape[1]
        return self

    @staticmethod
    def _objective(
        design: np.ndarray,
        flags: np.ndarray,
        weights: np.ndarray,
        penalty: np.ndarray,
        params: np.ndarray,
    ) -> float:
        if params[-1] <= 0:
            return math.inf
        v = design @ params
        loss = np.where(
            flags, -log_ndtr(v), 0.5 * v**2 + _LOG_SQRT_2PI - math.log(params[-1])
        )
        return float(weights @ loss + 0.5 * penalty @ params**2)

    def _minimize(
        self,
        design: np.ndarray,
        flags: np.ndarray,
        weights: np.ndarray,
        penalty: np.ndarray,
        params: np.ndarray,
    ) -> np.ndarray:
        n_final = float(weights[~flags].sum())
        value = self._objective(design, flags, weights, penalty, params)
        threshold = self.tol * float(weights.sum())
        converged = False
        for step in range(1, self.max_iter + 1):
            self.n_iter_ = step
            v = design @ params
            ratio = inverse_mills_ratio(v)
            slope = np.where(flags, -ratio, v)
            # The second derivative of -log Phi lies in (0, 1).
            curvature = np.where(flags, np.clip(ratio * (v + ratio), 0.0, 1.0), 1.0)
            gradient = design.T @ (weights * slope) + penalty * params
            gradient[-1] -= n_final / params[-1]
            hessian = (design * (weights * curvature)[:, None]).T @ design
            hessian[np.diag_indices_from(hessian)] += penalty
            hessian[-1, -1] += n_final / params[-1] ** 2
            direction = -solve(hessian, gradient, assume_a="pos")
            decrement = float(-gradient @ direction)
            if decrement / 2.0 <= threshold:
                converged = True
                break
            size = 1.0
            while size >= _MIN_STEP:
                candidate = params + size * direction
                new = self._objective(design, flags, weights, penalty, candidate)
                if new <= value - _ARMIJO * size * decrement:
                    params, value = candidate, new
                    break
                size /= 2.0
            else:
                break
        if not converged:
            warnings.warn(
                f"TobitRidge did not converge in {self.n_iter_} Newton steps",
                ConvergenceWarning,
                stacklevel=3,
            )
        self.objective_ = value
        return params

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Return the mean of the uncensored target on the modelling scale."""
        check_is_fitted(self, "coef_")
        inputs = check_array(X, dtype=np.float64)
        if inputs.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {inputs.shape[1]} columns, not {self.n_features_in_}"
            )
        return inputs @ self.coef_ + self.intercept_


def censoring_flags(X: pd.DataFrame) -> np.ndarray:
    """Return the censoring flags that the feature frame carries.

    Raises
    ------
    ValueError
        If ``X`` is not a frame with a ``censored`` column of booleans.
    """
    if not isinstance(X, pd.DataFrame) or CENSORED not in X.columns:
        raise ValueError(f"X must be a DataFrame with a '{CENSORED}' column")
    return check_censored(X[CENSORED].to_numpy(), len(X))


class CensoredRegressor(RegressorMixin, BaseEstimator):
    """Fit a regressor with the censoring flags of its training rows.

    Parameters
    ----------
    regressor : estimator
        Unfitted regressor, or pipeline whose last step is one, that takes the
        keyword ``censored`` in :meth:`fit`, such as :class:`TobitRidge`.

    Attributes
    ----------
    regressor_ : estimator
        The fitted clone of ``regressor``.
    n_censored_ : int
        Number of censored training rows.
    n_features_in_ : int
        Number of input columns.
    feature_names_in_ : numpy.ndarray
        Names of the input columns.
    """

    def __init__(self, regressor: BaseEstimator | None = None) -> None:
        self.regressor = regressor

    def fit(
        self, X: pd.DataFrame, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> CensoredRegressor:
        """Read the flags from ``X`` and fit the regressor.

        Parameters
        ----------
        X : pandas.DataFrame
            Feature frame with the ``censored`` column.
        y : array-like of float
            Recorded target on the modelling scale.
        sample_weight : array-like of float, optional
            Row weights, passed to the final estimator.

        Returns
        -------
        CensoredRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If no regressor is given or ``X`` has no ``censored`` column.
        """
        if self.regressor is None:
            raise ValueError("regressor must be given")
        flags = censoring_flags(X)
        self.regressor_ = clone(self.regressor)
        _, prefix = final_step(self.regressor_)
        params: dict[str, Any] = {f"{prefix}censored": flags}
        if sample_weight is not None:
            params |= sample_weight_params(self.regressor_, np.asarray(sample_weight))
        self.regressor_.fit(X, y, **params)
        self.n_censored_ = int(flags.sum())
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict the final value of the target; the flags are not read."""
        check_is_fitted(self, "regressor_")
        return np.asarray(self.regressor_.predict(X), dtype=np.float64)


def make_censored(
    name: str, config: FeatureConfig | None = None, **params: Any
) -> BaseEstimator:
    """Build an unfitted model of censored sales.

    Parameters
    ----------
    name : {"tobit", "xgboost_aft"}
        Model to build: :class:`TobitRidge` on the inputs of the ``ridge``
        baseline, or :class:`vgsales.models.aft.XGBoostAFTRegressor` on those of
        ``xgboost``. Without censored training rows they reduce to these models.
    config : FeatureConfig, optional
        Feature configuration of the preprocessing pipeline.
    **params
        Keyword arguments of :class:`TobitRidge`, or of
        :func:`vgsales.models.aft.make_aft`.

    Returns
    -------
    estimator
        Estimator that is fitted on a feature frame with the ``censored`` column.

    Raises
    ------
    ValueError
        If ``name`` is unknown.
    """
    if name not in CENSORED_NAMES:
        raise ValueError(f"unknown model {name!r}; choose from {CENSORED_NAMES}")
    if name == "xgboost_aft":
        # The module builds on this one.
        from vgsales.models.aft import make_aft

        return make_aft(config, **params)
    preprocessor = make_preprocessor(config, scale=True)
    return CensoredRegressor(make_pipeline(preprocessor, TobitRidge(**params)))
