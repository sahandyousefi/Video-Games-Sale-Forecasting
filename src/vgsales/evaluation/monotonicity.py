r"""Monotonicity of fitted models and constrained against unconstrained fits.

A monotone constraint (:mod:`vgsales.models.boosting`) encodes the prior
that the forecast does not fall when one input rises, all else equal. Two
questions decide whether to impose it: how often an unconstrained model
breaks the prior, and what the constraint costs in accuracy.

The first is answered with individual conditional expectation paths
(Goldstein et al., 2015). For a fitted model :math:`\hat f` on the
modelling scale, rows :math:`x_1, \dots, x_n`, a column :math:`j` and a grid
:math:`g_1 < \dots < g_G`, the path of row :math:`i` is
:math:`p_{il} = \hat f(x_i^{(j \leftarrow g_l)})`, the prediction with
:math:`x_{ij}` replaced by :math:`g_l`. Other columns can be held at fixed
values along the path; for the critic score the missingness indicator is
set to zero, so that every path describes a release whose score is known.
With direction :math:`d \in \{-1, 1\}` and step change
:math:`\Delta_{il} = p_{i,l+1} - p_{il}`, a step violates the constraint
when :math:`d \Delta_{il} < -\tau` for a small tolerance :math:`\tau`. The
reported statistics are the share of rows with at least one violating step,
the share of violating steps, the largest single drop
:math:`\max_{il} \max(0, -d \Delta_{il})` and the mean over rows of the
total drop :math:`\sum_l \max(0, -d \Delta_{il})`, all on the modelling
scale, where a drop of 0.1 is a fall of about 10% in :math:`1 + y`.

The second is answered on the expanding-window folds: the constrained and
the unconstrained model are fitted on the same training rows, scored on the
same validation rows, and their per-fold scores are compared with the
Wilcoxon signed-rank test (:mod:`vgsales.evaluation.significance`). The grid
of each fold is taken from the training rows of that fold, and the paths
are evaluated on its validation rows.

A model without violations on the grid can still be non-monotone between
grid points or outside the grid. Paths vary one input at a time, so they can
show values of the input that are rare for a given release, and they say
nothing about the joint effect of correlated inputs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, clone
from sklearn.compose import TransformedTargetRegressor

from vgsales.data.splits import ExpandingWindowSplit, Fold
from vgsales.evaluation.cv import CVResult, cross_validate, resolve_folds
from vgsales.evaluation.metrics import GREATER_IS_BETTER, METRIC_NAMES
from vgsales.evaluation.significance import signed_rank_test
from vgsales.models.boosting import check_monotone

UNCONSTRAINED: Final = "unconstrained"
CONSTRAINED: Final = "constrained"
VIOLATION_STATISTICS: Final = (
    "violating_rows",
    "violating_steps",
    "max_drop",
    "mean_drop",
)
TOLERANCE: Final = 1e-9


def value_grid(values: ArrayLike, n_points: int = 20) -> np.ndarray:
    """Return evenly spaced quantiles of the observed values as a grid.

    Parameters
    ----------
    values : array-like of float
        Values of one column; missing values are ignored.
    n_points : int, default 20
        Number of quantile levels, from the minimum to the maximum.

    Returns
    -------
    numpy.ndarray
        Sorted distinct grid values.

    Raises
    ------
    ValueError
        If fewer than two distinct values are observed or ``n_points < 2``.
    """
    if isinstance(n_points, bool) or not isinstance(n_points, int) or n_points < 2:
        raise ValueError(f"n_points must be an integer >= 2, got {n_points!r}")
    observed = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if observed.empty:
        raise ValueError("a grid needs at least two distinct observed values")
    levels = np.linspace(0.0, 1.0, n_points)
    grid = np.unique(np.quantile(observed.to_numpy(dtype=np.float64), levels))
    if grid.size < 2:
        raise ValueError("a grid needs at least two distinct observed values")
    return grid


def _modelling_scale(model: BaseEstimator) -> BaseEstimator:
    if isinstance(model, TransformedTargetRegressor):
        return model.regressor_
    return model


def prediction_paths(
    model: BaseEstimator,
    X: pd.DataFrame,
    column: str,
    grid: ArrayLike,
    fixed: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Predict every row of ``X`` with ``column`` set to each grid value.

    Parameters
    ----------
    model : estimator
        Fitted model. A model wrapped with the target transform is evaluated
        on the modelling scale.
    X : pandas.DataFrame
        Rows whose paths are computed.
    column : str
        Column that runs over the grid.
    grid : array-like of float
        Increasing grid values.
    fixed : mapping, optional
        Columns held at a fixed value along every path.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(len(X), len(grid))``.

    Raises
    ------
    ValueError
        If a column is missing from ``X`` or the grid is not increasing.
    """
    values = np.asarray(grid, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not (np.diff(values) > 0).all():
        raise ValueError("grid must hold at least two increasing values")
    missing = sorted({column, *(fixed or {})} - set(X.columns))
    if missing:
        raise ValueError(f"X has no columns {missing}")
    predictor = _modelling_scale(model)
    base = X.assign(**dict(fixed or {}))
    # One stacked prediction call: row i of grid value l sits at l * n + i.
    stacked = pd.concat(
        [base.assign(**{column: value}) for value in values], ignore_index=True
    )
    predictions = np.asarray(predictor.predict(stacked), dtype=np.float64)
    return predictions.reshape(values.size, len(X)).T


def violation_summary(
    paths: ArrayLike, direction: int = 1, tolerance: float = TOLERANCE
) -> dict[str, float]:
    """Summarise how often prediction paths break a monotone direction.

    Parameters
    ----------
    paths : array-like of shape (n_rows, n_grid)
        Output of :func:`prediction_paths`.
    direction : {1, -1}, default 1
        Required direction of the paths.
    tolerance : float, default 1e-9
        Changes against the direction up to this size are ignored.

    Returns
    -------
    dict of str to float
        The keys of :data:`VIOLATION_STATISTICS`; NaN for no rows.
    """
    if direction not in (-1, 1):
        raise ValueError(f"direction must be 1 or -1, got {direction!r}")
    values = np.asarray(paths, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("paths must be two-dimensional with at least two columns")
    if values.shape[0] == 0:
        return dict.fromkeys(VIOLATION_STATISTICS, float("nan"))
    drops = np.maximum(-direction * np.diff(values, axis=1), 0.0)
    violating = drops > tolerance
    return {
        "violating_rows": float(violating.any(axis=1).mean()),
        "violating_steps": float(violating.mean()),
        "max_drop": float(np.where(violating, drops, 0.0).max()),
        "mean_drop": float(np.where(violating, drops, 0.0).sum(axis=1).mean()),
    }


def monotone_parameter(estimator: BaseEstimator) -> str:
    """Return the name of the ``monotone`` parameter of a possibly nested model.

    Raises
    ------
    TypeError
        If the estimator takes no monotone constraints.
    """
    names = [
        name
        for name in estimator.get_params(deep=True)
        if name == "monotone" or name.endswith("__monotone")
    ]
    if not names:
        raise TypeError(
            f"{type(estimator).__name__} takes no monotone constraints; use a "
            "boosting model"
        )
    return min(names, key=len)


def constrained_pair(
    estimator: BaseEstimator, monotone: Mapping[str, int]
) -> dict[str, BaseEstimator]:
    """Return unfitted unconstrained and constrained copies of ``estimator``.

    Constraints already set on ``estimator`` are removed from the
    unconstrained copy and replaced by ``monotone`` in the constrained one.
    """
    constraints = check_monotone(monotone)
    if not constraints:
        raise ValueError("monotone must constrain at least one column")
    name = monotone_parameter(estimator)
    return {
        UNCONSTRAINED: clone(estimator).set_params(**{name: None}),
        CONSTRAINED: clone(estimator).set_params(**{name: constraints}),
    }


@dataclass(frozen=True)
class MonotoneComparison:
    """Constrained and unconstrained fits of one model on the same folds.

    Attributes
    ----------
    results : dict of str to CVResult
        Cross-validation results keyed by :data:`UNCONSTRAINED` and
        :data:`CONSTRAINED`.
    violations : pandas.DataFrame
        One row per variant and fold with ``variant``, ``fold``, ``n_rows``,
        ``n_grid`` and the :data:`VIOLATION_STATISTICS` of the validation
        rows.
    column : str
        Column whose paths are checked.
    direction : int
        Constraint direction of ``column``.
    monotone : dict of str to int
        Constraints of the constrained variant.
    """

    results: dict[str, CVResult]
    violations: pd.DataFrame
    column: str
    direction: int
    monotone: dict[str, int]

    def table(self, metric: str) -> pd.DataFrame:
        """Compare the two variants on ``metric`` and on monotonicity.

        Returns
        -------
        pandas.DataFrame
            One row per variant, indexed by ``variant``, with the fold
            ``mean``, ``std`` and ``pooled`` value of ``metric``,
            ``delta_mean`` and ``delta_pooled`` against the unconstrained
            variant, ``n_better`` and ``n_folds``, the signed-rank
            ``p_value`` of the per-fold differences, and the fold means of
            ``violating_rows`` and ``mean_drop`` with the largest
            ``max_drop``. The comparison columns are NaN for the
            unconstrained variant.

        Raises
        ------
        ValueError
            If ``metric`` was not computed.
        """
        if any(metric not in result.metrics for result in self.results.values()):
            raise ValueError(f"metric {metric!r} was not computed")
        sign = -1.0 if metric in GREATER_IS_BETTER else 1.0
        base = self.results[UNCONSTRAINED]
        base_scores = base.per_fold[metric].to_numpy(dtype=np.float64)
        base_pooled = float(base.summary().loc["pooled", metric])
        rows = {}
        for variant, result in self.results.items():
            scores = result.per_fold[metric].to_numpy(dtype=np.float64)
            pooled = float(result.summary().loc["pooled", metric])
            checks = self.violations[self.violations["variant"] == variant]
            row = {
                "mean": float(scores.mean()),
                "std": float(scores.std(ddof=1)) if scores.size > 1 else np.nan,
                "pooled": pooled,
                "delta_mean": np.nan,
                "delta_pooled": np.nan,
                "n_better": np.nan,
                "n_folds": int(scores.size),
                "p_value": np.nan,
                "violating_rows": float(checks["violating_rows"].mean()),
                "mean_drop": float(checks["mean_drop"].mean()),
                "max_drop": float(checks["max_drop"].max()),
            }
            if variant != UNCONSTRAINED:
                diff = scores - base_scores
                row.update(
                    delta_mean=float(diff.mean()),
                    delta_pooled=pooled - base_pooled,
                    n_better=int(np.sum(sign * diff < 0)),
                    p_value=signed_rank_test(diff).p_value,
                )
            rows[variant] = row
        table = pd.DataFrame.from_dict(rows, orient="index")
        table.index.name = "variant"
        return table


def compare_monotone(
    estimator: BaseEstimator,
    monotone: Mapping[str, int],
    X: pd.DataFrame,
    y: ArrayLike,
    cv: ExpandingWindowSplit | Sequence[Fold],
    *,
    column: str,
    fixed: Mapping[str, Any] | None = None,
    n_grid: int = 20,
    groups: ArrayLike | None = None,
    target_transform: str = "log1p",
    metrics: tuple[str, ...] = METRIC_NAMES,
) -> MonotoneComparison:
    """Cross-validate a model with and without monotone constraints.

    Parameters
    ----------
    estimator : estimator
        Unfitted model with a ``monotone`` parameter, such as a boosting
        model from :func:`vgsales.models.registry.make_model`.
    monotone : mapping of str to int
        Constraints of the constrained variant; must include ``column``.
    X, y, cv, groups, target_transform, metrics
        As in :func:`vgsales.evaluation.cv.cross_validate`.
    column : str
        Column whose prediction paths are checked on the validation rows.
    fixed : mapping, optional
        Columns held fixed along the paths.
    n_grid : int, default 20
        Number of quantile levels of the grid, taken from the training rows
        of each fold.

    Returns
    -------
    MonotoneComparison
        Scores and path violations of both variants on the same folds.

    Raises
    ------
    ValueError
        If ``column`` is not constrained or the estimator takes no
        constraints.
    """
    constraints = check_monotone(monotone)
    if column not in constraints:
        raise ValueError(f"column {column!r} is not among the constraints")
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")
    folds = resolve_folds(cv, X, groups)
    direction = constraints[column]
    records: list[dict[str, Any]] = []
    results = {}
    for variant, model in constrained_pair(estimator, constraints).items():

        def check(
            k: int, fold: Fold, fitted: BaseEstimator, variant: str = variant
        ) -> None:
            grid = value_grid(X[column].iloc[fold.train_idx], n_grid)
            rows = X.iloc[fold.val_idx]
            paths = prediction_paths(fitted, rows, column, grid, fixed)
            records.append(
                {
                    "variant": variant,
                    "fold": k,
                    "n_rows": len(rows),
                    "n_grid": int(grid.size),
                    **violation_summary(paths, direction),
                }
            )

        results[variant] = cross_validate(
            model,
            X,
            y,
            folds,
            target_transform=target_transform,
            metrics=metrics,
            on_fold=check,
        )
    return MonotoneComparison(
        results=results,
        violations=pd.DataFrame.from_records(records),
        column=column,
        direction=direction,
        monotone=constraints,
    )


def monotone_table(
    comparisons: Mapping[str, MonotoneComparison], metric: str
) -> pd.DataFrame:
    """Stack the tables of several models, indexed by ``model`` and ``variant``.

    Raises
    ------
    ValueError
        If ``comparisons`` is empty.
    """
    if not comparisons:
        raise ValueError("comparisons must not be empty")
    tables = {name: result.table(metric) for name, result in comparisons.items()}
    return pd.concat(tables, names=["model"])
