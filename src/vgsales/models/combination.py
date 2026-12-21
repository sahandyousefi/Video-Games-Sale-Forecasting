r"""Combinations of point forecasts on the modelling scale.

A combination of :math:`M` component models with forecasts
:math:`\hat z_m(x)` on the modelling scale :math:`z = \log(1 + y)` is

.. math::

    \hat z_c(x) = \sum_{m=1}^{M} w_m \, \hat z_m(x), \qquad
    w_m \ge 0, \quad \sum_{m=1}^{M} w_m = 1.

Combined forecasts are often more accurate than the best component, because
the errors of different model families are imperfectly correlated (Bates
and Granger, 1969). Two weightings are provided:

- ``mean``: equal weights :math:`w_m = 1 / M`. They are not estimated, so
  they carry no estimation error, and in many applications they are not
  improved upon by estimated weights (Smith and Wallis, 2009).
- ``stacked``: weights estimated from out-of-fold forecasts (Wolpert, 1992;
  Breiman, 1996). The latest ``inner_folds`` release years of the training
  rows form an inner expanding-window split, one year per fold, with titles
  purged across every boundary. Each component is fitted on the years
  before each inner fold and predicts it, giving out-of-fold forecasts
  :math:`\tilde z_{im}` for the rows :math:`i \in \mathcal{O}` of those
  years, and

  .. math::

      \hat w = \arg\min_{w \in \Delta_M} \sum_{i \in \mathcal{O}}
          \Big(z_i - \sum_{m=1}^{M} w_m \tilde z_{im}\Big)^2,

  with :math:`\Delta_M` the probability simplex. Breiman (1996) found the
  non-negativity constraint essential for stable weights; the sum-to-one
  constraint keeps the combination within the range of the component
  forecasts. The quadratic programme is solved by sequential least squares.

After the weights are set, every component is refitted on all training
rows. The out-of-fold forecasts of the latest years come from components
trained on fewer years than the final fit, so the weights describe the
relative accuracy of the components on recent years under slightly shorter
training windows. When the training rows span too few years for the inner
split, the stacked combination falls back to equal weights with a warning.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted

from vgsales.config import COMBINATION_PREFIX
from vgsales.data.splits import ExpandingWindowSplit, Fold
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.features.prerelease import GROUP_COLUMN

METHODS: Final = ("mean", "stacked")
COMBINED: Final = "combination"
# Registered model names, one per weighting method.
COMBINATION_NAMES: Final = tuple(f"{COMBINATION_PREFIX}{m}" for m in METHODS)


def combination_method(name: str) -> str:
    """Return the weighting method of the registered combination ``name``.

    Raises
    ------
    ValueError
        If ``name`` is not a registered combination.
    """
    if name not in COMBINATION_NAMES:
        raise ValueError(
            f"{name!r} is not a combination; choose from {COMBINATION_NAMES}"
        )
    return name.removeprefix(COMBINATION_PREFIX)


def simplex_weights(predictions: ArrayLike, target: ArrayLike) -> np.ndarray:
    """Least-squares weights of forecasts constrained to the simplex.

    Parameters
    ----------
    predictions : array-like of shape (n_rows, n_models)
        Forecasts of each model.
    target : array-like of shape (n_rows,)
        Observed values.

    Returns
    -------
    numpy.ndarray of shape (n_models,)
        Non-negative weights that sum to one.

    Raises
    ------
    ValueError
        If the shapes disagree or a value is not finite.
    """
    P = np.asarray(predictions, dtype=np.float64)
    z = np.asarray(target, dtype=np.float64)
    if P.ndim != 2 or z.ndim != 1 or P.shape[0] != z.size or P.size == 0:
        raise ValueError("predictions must have shape (n_rows, n_models)")
    if not (np.isfinite(P).all() and np.isfinite(z).all()):
        raise ValueError("predictions and target must be finite")
    n_models = P.shape[1]
    if n_models == 1:
        return np.ones(1)
    # Scaling by the number of rows keeps the objective of order one.
    gram = P.T @ P / z.size
    cross = P.T @ z / z.size
    result = minimize(
        lambda w: w @ gram @ w - 2.0 * cross @ w,
        x0=np.full(n_models, 1.0 / n_models),
        jac=lambda w: 2.0 * (gram @ w - cross),
        bounds=[(0.0, 1.0)] * n_models,
        constraints=({"type": "eq", "fun": lambda w: w.sum() - 1.0},),
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    weights = np.clip(result.x, 0.0, None)
    return weights / weights.sum()


def inner_window_folds(
    X: pd.DataFrame, n_folds: int, min_train_years: int
) -> list[Fold] | None:
    """Expanding-window folds over the latest release years of the training rows.

    Parameters
    ----------
    X : pandas.DataFrame
        Pre-release feature frame with the ``release_year`` column. Titles
        are purged across fold boundaries when it has the ``title_key``
        column.
    n_folds : int
        Number of latest release years, one per fold.
    min_train_years : int
        Minimum number of distinct release years before the first fold.

    Returns
    -------
    list of Fold or None
        The folds with positional indices into ``X``, or None, with a
        warning, when the rows span too few release years. The caller then
        uses equal weights.
    """
    splitter = ExpandingWindowSplit(
        n_splits=n_folds,
        min_train_years=min_train_years,
        group_column=GROUP_COLUMN if GROUP_COLUMN in X.columns else None,
    )
    try:
        return splitter.folds(X)
    except ValueError:
        warnings.warn(
            f"the training rows span too few release years for {n_folds} inner "
            f"folds after {min_train_years} training years; the combination uses "
            "equal weights",
            UserWarning,
            stacklevel=3,
        )
        return None


def _rmse(z: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.sqrt(np.mean((z - prediction) ** 2)))


class CombinedRegressor(RegressorMixin, BaseEstimator):
    """Weighted combination of regressors on the modelling scale.

    Parameters
    ----------
    estimators : sequence of (str, estimator)
        Named unfitted regressors that take the pre-release feature frame
        and the modelling-scale target. Names must be distinct.
    method : {"mean", "stacked"}, default "mean"
        Equal weights, or simplex weights fitted on out-of-fold forecasts.
    inner_folds : int, default 3
        Number of latest training years, one per inner fold, whose
        out-of-fold forecasts set the stacked weights.
    min_train_years : int, default 5
        Minimum number of distinct release years before the first inner fold.

    Attributes
    ----------
    names_ : tuple of str
        Component names, in the order of ``estimators``.
    estimators_ : list of estimator
        Components refitted on all training rows.
    weights_ : numpy.ndarray
        Weight of each component.
    inner_years_ : tuple of int or None
        Release years of the inner folds, or None for equal weights.
    inner_scores_ : pandas.Series or None
        RMSE on the modelling scale of each component and of the stacked
        combination over the pooled out-of-fold rows, or None.
    """

    inner_years_: tuple[int, ...] | None
    inner_scores_: pd.Series | None

    def __init__(
        self,
        estimators: Sequence[tuple[str, BaseEstimator]] | None = None,
        method: str = "mean",
        inner_folds: int = 3,
        min_train_years: int = 5,
    ) -> None:
        self.estimators = estimators
        self.method = method
        self.inner_folds = inner_folds
        self.min_train_years = min_train_years

    def _check_params(self) -> tuple[tuple[str, ...], list[BaseEstimator]]:
        if not self.estimators:
            raise ValueError("estimators must name at least one regressor")
        names = tuple(str(name) for name, _ in self.estimators)
        if len(set(names)) != len(names):
            raise ValueError(f"estimator names must be distinct, got {names}")
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        for name, value in (
            ("inner_folds", self.inner_folds),
            ("min_train_years", self.min_train_years),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        return names, [estimator for _, estimator in self.estimators]

    def _stack(
        self,
        X: pd.DataFrame,
        z: np.ndarray,
        names: tuple[str, ...],
        components: list[BaseEstimator],
    ) -> None:
        folds = inner_window_folds(X, self.inner_folds, self.min_train_years)
        if folds is None:
            return
        rows, blocks = [], []
        for fold in folds:
            train, val = fold.train_idx, fold.val_idx
            blocks.append(
                np.column_stack(
                    [
                        clone(component)
                        .fit(X.iloc[train], z[train])
                        .predict(X.iloc[val])
                        for component in components
                    ]
                )
            )
            rows.append(val)
        held_out = np.concatenate(rows)
        oof = np.vstack(blocks)
        target = z[held_out]
        self.weights_ = simplex_weights(oof, target)
        scores = {name: _rmse(target, oof[:, m]) for m, name in enumerate(names)}
        scores[COMBINED] = _rmse(target, oof @ self.weights_)
        self.inner_scores_ = pd.Series(scores, name="rmse")
        years = X[RELEASE_YEAR].to_numpy()[held_out]
        self.inner_years_ = tuple(int(y) for y in np.unique(years))

    def fit(self, X: pd.DataFrame, y: ArrayLike) -> CombinedRegressor:
        """Set the weights and fit every component on all rows.

        Parameters
        ----------
        X : pandas.DataFrame
            Pre-release feature frame with the ``release_year`` column and,
            for purging, the ``title_key`` column.
        y : array-like of float
            Target on the modelling scale.

        Returns
        -------
        CombinedRegressor
            The fitted estimator.
        """
        names, components = self._check_params()
        z = np.asarray(y, dtype=np.float64)
        if len(X) != z.size:
            raise ValueError(f"X has {len(X)} rows and y has {z.size}")
        self.names_ = names
        self.weights_ = np.full(len(names), 1.0 / len(names))
        self.inner_years_ = None
        self.inner_scores_ = None
        if self.method == "stacked" and len(names) > 1:
            self._stack(X, z, names, components)
        self.estimators_ = [clone(component).fit(X, z) for component in components]
        return self

    def component_predictions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Forecasts of every fitted component, one column per name."""
        check_is_fitted(self, "estimators_")
        return pd.DataFrame(
            {
                name: np.asarray(estimator.predict(X), dtype=np.float64)
                for name, estimator in zip(self.names_, self.estimators_, strict=True)
            },
            index=X.index,
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Weighted combination of the component forecasts."""
        return self.component_predictions(X).to_numpy() @ self.weights_

    def weight_table(self) -> pd.Series:
        """Weights indexed by component name."""
        check_is_fitted(self, "estimators_")
        return pd.Series(self.weights_, index=list(self.names_), name="weight")
