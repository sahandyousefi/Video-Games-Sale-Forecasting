r"""Quantile averages of predictive distributions of log sales.

Let :math:`q_{m}(\tau \mid x)`, :math:`m = 1, \dots, M`, be the quantile
functions of :math:`M` predictive distributions of the modelling-scale target
:math:`z = \log(1 + y)` of a release with features :math:`x`. Their quantile
average is

.. math::

    q_c(\tau \mid x) = \sum_{m=1}^{M} w_m \, q_m(\tau \mid x), \qquad
    w_m \ge 0, \quad \sum_{m=1}^{M} w_m = 1,

evaluated at the levels :math:`\tau_k = k / (K + 1)` of the common grid
(:func:`vgsales.evaluation.probabilistic.quantile_grid`). It is a weighted
average of non-decreasing functions of :math:`\tau`, so it does not cross.

The alternative, the linear pool :math:`\sum_m w_m F_m`, averages the
distribution functions. Both have the same mean, but the quantile average has
the smaller variance (Lichtendahl et al., 2013): the linear pool adds the
disagreement between the locations of the components to the spread, so a
linear pool of calibrated distributions is overdispersed (Gneiting and
Ranjan, 2013). For components of one location-scale family the quantile
average stays in the family, with the weighted averages of their locations
and scales.

The pinball loss :math:`\rho_\tau` is convex in the quantile, so for any
weights on the simplex

.. math::

    \mathrm{CRPS}_K(q_c, z) \le \sum_{m=1}^{M} w_m \,
        \mathrm{CRPS}_K(q_m, z)

for every outcome: the average never scores worse than its components do on
average, although it can score worse than the best of them.

Two weightings are provided, as for the point forecasts of
:mod:`vgsales.models.combination`:

- ``mean``: equal weights :math:`w_m = 1 / M`.
- ``stacked``: the weights that minimize :math:`\mathrm{CRPS}_K` on
  out-of-fold quantiles. The latest ``inner_folds`` release years of the
  training rows form an inner expanding-window split, one year per fold, with
  titles purged across every boundary. Each component is fitted on the years
  before each inner fold and gives the quantiles :math:`\tilde q_{imk}` of
  its rows :math:`i \in \mathcal{O}`, and

  .. math::

      \hat w = \arg\min_{w \in \Delta_M} \sum_{i \in \mathcal{O}}
          \sum_{k=1}^{K} \rho_{\tau_k}\Big(z_i
          - \sum_{m=1}^{M} w_m \tilde q_{imk}\Big),

  with :math:`\Delta_M` the probability simplex. This is a quantile
  regression with constrained coefficients that are common to all levels,
  hence a linear programme (Koenker and Bassett, 1978). Its dual has one
  bounded variable per row and level and only :math:`M` constraints, so the
  dual is solved and the weights are read from its multipliers. The minimizer
  need not be unique, for example when two components coincide.

After the weights are set, every component is refitted on all training rows.
Components that hold out their own calibration years do so within the rows
they are given, in the inner folds and in the final fit. When the training
rows span too few years for the inner split, the weights are equal, with a
warning.

Sales are non-negative, so the quantiles of every component are raised to
zero on the modelling scale before they are averaged, as
:mod:`vgsales.evaluation.interval_cv` does before scoring. The bound above
then holds for the scores that are reported.

The weights are estimated on forecasts of the components trained on fewer
years than the final fit, and the average carries no finite-sample coverage
guarantee even when one of its components does.

References
----------
Gneiting, T. and Ranjan, R. (2013). Combining predictive distributions.
Electronic Journal of Statistics, 7, 1747-1782.

Koenker, R. and Bassett, G. (1978). Regression quantiles. Econometrica, 46(1),
33-50.

Lichtendahl, K. C., Grushka-Cockayne, Y. and Winkler, R. L. (2013). Is it
better to average probabilities or quantiles? Management Science, 59(7),
1594-1611.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import linprog
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted

from vgsales.data.temporal import RELEASE_YEAR
from vgsales.evaluation.interval_cv import predict_log_grid
from vgsales.evaluation.probabilistic import quantile_crps, quantile_grid
from vgsales.models.combination import COMBINED, METHODS, inner_window_folds
from vgsales.models.quantile import grid_interval_index

WEIGHT_PREFIX: Final = "weight_"


def crps_simplex_weights(
    quantiles: ArrayLike, target: ArrayLike, levels: ArrayLike
) -> np.ndarray:
    """Simplex weights of quantile forecasts that minimize :math:`CRPS_K`.

    Parameters
    ----------
    quantiles : array-like of shape (n_rows, n_levels, n_models)
        Quantiles of each model at the common levels.
    target : array-like of shape (n_rows,)
        Observed values on the scale of the quantiles.
    levels : array-like of shape (n_levels,)
        Strictly increasing quantile levels in (0, 1).

    Returns
    -------
    numpy.ndarray of shape (n_models,)
        Non-negative weights that sum to one.

    Raises
    ------
    ValueError
        If the shapes disagree, a value is not finite or a level lies outside
        (0, 1).
    RuntimeError
        If the linear programme is not solved.
    """
    Q = np.asarray(quantiles, dtype=np.float64)
    z = np.asarray(target, dtype=np.float64)
    tau = np.asarray(levels, dtype=np.float64)
    if Q.ndim != 3 or Q.size == 0 or Q.shape[:2] != (z.size, tau.size) or z.ndim != 1:
        raise ValueError("quantiles must have shape (n_rows, n_levels, n_models)")
    if not (np.isfinite(Q).all() and np.isfinite(z).all()):
        raise ValueError("quantiles and target must be finite")
    if not ((tau > 0.0) & (tau < 1.0)).all():
        raise ValueError("levels must lie strictly between 0 and 1")
    n_models = Q.shape[2]
    if n_models == 1:
        return np.ones(1)
    # With weights that sum to one, shifting the target and all models of a cell
    # by the same amount leaves the residual unchanged and improves the scaling.
    center = Q.mean(axis=2)
    cells = (Q - center[:, :, None]).reshape(-1, n_models)
    response = (z[:, None] - center).ravel()
    upper = np.tile(tau, z.size)
    # Variables: one multiplier per cell, then the multiplier of the sum of weights.
    # Presolve compares all pairs of duplicate columns, which arise when two
    # components differ by a constant, and takes quadratic time.
    result = linprog(
        c=-np.append(response, 1.0),
        A_ub=np.vstack([cells, np.ones(n_models)]).T,
        b_ub=np.zeros(n_models),
        bounds=np.column_stack(
            [np.append(upper - 1.0, -np.inf), np.append(upper, np.inf)]
        ),
        method="highs",
        options={"presolve": False},
    )
    if not result.success:
        raise RuntimeError(f"the weights could not be computed: {result.message}")
    weights = np.clip(-result.ineqlin.marginals, 0.0, None)
    return weights / weights.sum()


class QuantileAverageRegressor(RegressorMixin, BaseEstimator):
    """Weighted quantile average of predictive distributions.

    Parameters
    ----------
    estimators : sequence of (str, estimator)
        Named unfitted interval models fitted on the modelling-scale target,
        each with ``predict_quantile_grid`` on the grid of ``n_levels``
        levels or with ``predict_distribution``, whose quantiles are then
        evaluated on the grid. Names must be distinct.
    method : {"mean", "stacked"}, default "mean"
        Equal weights, or simplex weights that minimize
        :math:`\\mathrm{CRPS}_K` on out-of-fold quantiles.
    n_levels : int, default 19
        Number :math:`K` of levels :math:`k / (K + 1)` of the grid, which
        must contain :math:`\\alpha / 2`, 1/2 and :math:`1 - \\alpha / 2`.
    alpha : float, default 0.1
        Nominal miscoverage of the central interval read from the grid.
    inner_folds : int, default 3
        Number of latest training years, one per inner fold, whose
        out-of-fold quantiles set the stacked weights.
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
    levels_ : tuple of float
        Grid levels.
    interval_index_ : tuple of int
        Positions in ``levels_`` of the lower bound, the median and the
        upper bound.
    inner_years_ : tuple of int or None
        Release years of the inner folds, or None for equal weights.
    inner_scores_ : pandas.Series or None
        :math:`\\mathrm{CRPS}_K` on the modelling scale of each component and
        of the average over the pooled out-of-fold rows, or None.
    """

    inner_years_: tuple[int, ...] | None
    inner_scores_: pd.Series | None

    def __init__(
        self,
        estimators: Sequence[tuple[str, BaseEstimator]] | None = None,
        method: str = "mean",
        n_levels: int = 19,
        alpha: float = 0.1,
        inner_folds: int = 3,
        min_train_years: int = 5,
    ) -> None:
        self.estimators = estimators
        self.method = method
        self.n_levels = n_levels
        self.alpha = alpha
        self.inner_folds = inner_folds
        self.min_train_years = min_train_years

    def _check_params(self) -> tuple[tuple[str, ...], list[BaseEstimator]]:
        if not self.estimators:
            raise ValueError("estimators must name at least one interval model")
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
        for name, estimator in self.estimators:
            if not any(
                hasattr(estimator, method)
                for method in ("predict_quantile_grid", "predict_distribution")
            ):
                raise TypeError(f"component {name!r} gives no predictive distribution")
        return names, [estimator for _, estimator in self.estimators]

    def _quantiles(
        self, models: Sequence[BaseEstimator], X: pd.DataFrame
    ) -> np.ndarray:
        """Quantiles of fitted components, shape (n_rows, n_levels, n_models)."""
        levels = quantile_grid(self.n_levels)
        grids = []
        for model in models:
            grid = predict_log_grid(model, X, levels)
            if grid is None:
                raise TypeError(f"{type(model).__name__} gives no quantile grid")
            grids.append(grid[1])
        return np.maximum(np.stack(grids, axis=2), 0.0)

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
        blocks = []
        for fold in folds:
            train = fold.train_idx
            models = [clone(c).fit(X.iloc[train], z[train]) for c in components]
            blocks.append(self._quantiles(models, X.iloc[fold.val_idx]))
        held_out = np.concatenate([fold.val_idx for fold in folds])
        oof, target = np.concatenate(blocks), z[held_out]
        levels = quantile_grid(self.n_levels)
        self.weights_ = crps_simplex_weights(oof, target, levels)
        scores = {
            name: quantile_crps(target, oof[:, :, m], levels)
            for m, name in enumerate(names)
        }
        scores[COMBINED] = quantile_crps(target, oof @ self.weights_, levels)
        self.inner_scores_ = pd.Series(scores, name="crps_grid_log")
        years = X[RELEASE_YEAR].to_numpy()[held_out]
        self.inner_years_ = tuple(int(year) for year in np.unique(years))

    def fit(self, X: pd.DataFrame, y: ArrayLike) -> QuantileAverageRegressor:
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
        QuantileAverageRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid, the grid lacks the interval levels or
            ``X`` and ``y`` differ in length.
        TypeError
            If a component gives no predictive distribution.
        """
        names, components = self._check_params()
        self.interval_index_ = grid_interval_index(self.n_levels, self.alpha)
        z = np.asarray(y, dtype=np.float64)
        if len(X) != z.size:
            raise ValueError(f"X has {len(X)} rows and y has {z.size}")
        self.names_ = names
        self.levels_ = tuple(float(t) for t in quantile_grid(self.n_levels))
        self.weights_ = np.full(len(names), 1.0 / len(names))
        self.inner_years_ = None
        self.inner_scores_ = None
        if self.method == "stacked" and len(names) > 1:
            self._stack(X, z, names, components)
        self.estimators_ = [clone(component).fit(X, z) for component in components]
        return self

    def component_quantiles(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Grid quantiles of every fitted component, keyed by name.

        Returns
        -------
        dict of str to numpy.ndarray
            Arrays of shape ``(n_rows, n_levels)`` on the modelling scale,
            raised to zero.
        """
        check_is_fitted(self, "estimators_")
        quantiles = self._quantiles(self.estimators_, X)
        return {name: quantiles[:, :, m] for m, name in enumerate(self.names_)}

    def predict_quantile_grid(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Grid levels and the averaged quantiles of each row.

        Returns
        -------
        levels : numpy.ndarray of shape (n_levels,)
            The grid levels.
        quantiles : numpy.ndarray of shape (n_rows, n_levels)
            Quantiles on the modelling scale, non-decreasing within each row.
        """
        check_is_fitted(self, "estimators_")
        average = self._quantiles(self.estimators_, X) @ self.weights_
        return np.asarray(self.levels_, dtype=np.float64), average

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict the averaged median on the modelling scale."""
        _, quantiles = self.predict_quantile_grid(X)
        return quantiles[:, self.interval_index_[1]]

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper bounds of the central interval on the modelling scale."""
        _, quantiles = self.predict_quantile_grid(X)
        lower, _, upper = self.interval_index_
        return quantiles[:, lower], quantiles[:, upper]

    def weight_table(self) -> pd.Series:
        """Weights indexed by component name."""
        check_is_fitted(self, "estimators_")
        return pd.Series(self.weights_, index=list(self.names_), name="weight")

    def interval_diagnostics(self, X: pd.DataFrame) -> dict[str, float]:
        """Weight of every component, under ``weight_<name>``."""
        return {
            f"{WEIGHT_PREFIX}{name}": float(weight)
            for name, weight in self.weight_table().items()
        }
