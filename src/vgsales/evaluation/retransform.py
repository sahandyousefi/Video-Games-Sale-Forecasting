r"""Naive and smeared forecasts in units, compared on the same folds.

For each fold one :class:`vgsales.models.target.SmearedTargetRegressor` is
fitted on the training rows. Its naive forecasts :math:`e^{\hat z} - 1` and
its smeared forecasts :math:`(1 + \hat y_{naive})\, \hat S_k - 1` come from
the same refitted model, so the two sets of out-of-fold predictions differ
only by the factor :math:`\hat S_k` of each fold, and their per-fold scores
are paired.

The log-scale metrics measure how well :math:`\hat z` ranks and scales
releases; smearing shifts every log forecast of a fold by
:math:`\log \hat S_k`. The quantities that smearing targets are on the
original scale: the mean error :math:`n^{-1} \sum_i (\hat y_i - y_i)` and the
ratio :math:`\sum_i \hat y_i / \sum_i y_i` of forecast to observed units,
which is the calibration of a forecast summed over a slate of releases.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, clone

from vgsales.data.splits import ExpandingWindowSplit, Fold, describe_folds
from vgsales.evaluation.cv import (
    FOLD_COLUMN,
    CVResult,
    check_target,
    resolve_folds,
)
from vgsales.evaluation.metrics import METRIC_NAMES, regression_metrics
from vgsales.models.target import SmearedTargetRegressor

NAIVE: Final = "naive"
SMEARING: Final = "smearing"
FACTOR_COLUMN: Final = "smearing_factor"
SMEARED_SUFFIX: Final = "+smearing"
TABLE_COLUMNS: Final = (
    "rmsle_mean",
    "rmsle_pooled",
    "rmse_pooled",
    "mae_pooled",
    "mean_error",
    "total_ratio",
    "smearing_factor_mean",
)


def compare_retransformations(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: ArrayLike,
    cv: ExpandingWindowSplit | Sequence[Fold],
    *,
    groups: ArrayLike | None = None,
    smearing_years: int | None = 2,
    metrics: tuple[str, ...] = METRIC_NAMES,
    on_fold: Callable[[int, Fold, BaseEstimator], None] | None = None,
) -> dict[str, CVResult]:
    r"""Cross-validate the naive and the smeared retransformation together.

    Parameters
    ----------
    estimator : estimator
        Unfitted regressor fitted on :math:`\log(1 + y)`; it is cloned for
        every fold.
    X, y, cv, groups, metrics, on_fold
        As in :func:`vgsales.evaluation.cv.cross_validate`.
    smearing_years : int or None, default 2
        Latest years of each training window whose out-of-sample residuals
        give the smearing factor; ``None`` uses in-sample residuals.

    Returns
    -------
    dict of str to CVResult
        Results keyed by ``"naive"`` and ``"smearing"``, computed on the same
        folds and fits. The per-fold table of the smeared result has a
        ``smearing_factor`` column. ``fit_seconds`` includes the extra fit
        on the earlier years of each window.

    Raises
    ------
    TypeError
        If ``X`` is not a DataFrame.
    ValueError
        If ``y`` is invalid, the folds overlap or a training window spans too
        few years for ``smearing_years``.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")
    target = check_target(y, len(X))
    folds = resolve_folds(cv, X, groups)
    rows: dict[str, list[dict[str, float]]] = {NAIVE: [], SMEARING: []}
    predictions: dict[str, list[pd.DataFrame]] = {NAIVE: [], SMEARING: []}
    for k, fold in enumerate(folds):
        model = SmearedTargetRegressor(
            clone(estimator), validation_years=smearing_years
        )
        start = time.perf_counter()
        model.fit(X.iloc[fold.train_idx], target[fold.train_idx])
        elapsed = time.perf_counter() - start
        if on_fold is not None:
            on_fold(k, fold, model)
        X_val, y_true = X.iloc[fold.val_idx], target[fold.val_idx]
        forecasts = {NAIVE: model.predict_naive(X_val), SMEARING: model.predict(X_val)}
        for name, y_pred in forecasts.items():
            row = {"fit_seconds": elapsed}
            if name == SMEARING:
                row[FACTOR_COLUMN] = model.smearing_factor_
            rows[name].append({**row, **regression_metrics(y_true, y_pred, metrics)})
            predictions[name].append(
                pd.DataFrame(
                    {FOLD_COLUMN: k, "y_true": y_true, "y_pred": y_pred},
                    index=X.index[fold.val_idx],
                )
            )
    layout = describe_folds(folds)
    return {
        name: CVResult(
            per_fold=pd.concat([layout, pd.DataFrame(rows[name])], axis=1),
            predictions=pd.concat(predictions[name]),
            metrics=tuple(metrics),
        )
        for name in (NAIVE, SMEARING)
    }


def compare_with_smearing(
    estimators: Mapping[str, BaseEstimator],
    X: pd.DataFrame,
    y: ArrayLike,
    cv: ExpandingWindowSplit | Sequence[Fold],
    *,
    groups: ArrayLike | None = None,
    smearing_years: int | None = 2,
    metrics: tuple[str, ...] = METRIC_NAMES,
    on_fold: Callable[[str, int, Fold, BaseEstimator], None] | None = None,
) -> dict[str, CVResult]:
    """Cross-validate several estimators with both retransformations.

    The folds are computed once, so every result is paired with every other.

    Parameters
    ----------
    estimators : mapping of str to estimator
        Unfitted estimators keyed by model name.
    X, y, cv, groups, smearing_years, metrics
        As in :func:`compare_retransformations`.
    on_fold : callable, optional
        As in :func:`compare_retransformations`, called with the model name
        first, once per fit.

    Returns
    -------
    dict of str to CVResult
        For each model, its naive result under its own name followed by its
        smeared result under the name with :data:`SMEARED_SUFFIX`.

    Raises
    ------
    ValueError
        If ``estimators`` is empty.
    """
    if not estimators:
        raise ValueError("estimators must not be empty")
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")
    folds = resolve_folds(cv, X, groups)
    results = {}
    for name, estimator in estimators.items():
        pair = compare_retransformations(
            estimator,
            X,
            y,
            folds,
            smearing_years=smearing_years,
            metrics=metrics,
            on_fold=None if on_fold is None else partial(on_fold, name),
        )
        results[name] = pair[NAIVE]
        results[f"{name}{SMEARED_SUFFIX}"] = pair[SMEARING]
    return results


def model_name(label: str) -> str:
    """Return the model name of a result label of :func:`compare_with_smearing`."""
    return label.removesuffix(SMEARED_SUFFIX)


def has_smearing(results: Mapping[str, CVResult]) -> bool:
    """Return whether any result holds smeared forecasts."""
    return any(FACTOR_COLUMN in result.per_fold for result in results.values())


def _fold_rmsle(predictions: pd.DataFrame) -> list[float]:
    return [
        regression_metrics(frame["y_true"], frame["y_pred"], ("rmsle",))["rmsle"]
        for _, frame in predictions.groupby(FOLD_COLUMN, sort=True)
    ]


def retransformation_table(results: Mapping[str, CVResult]) -> pd.DataFrame:
    """Tabulate log-scale and unit-scale scores of retransformed forecasts.

    Parameters
    ----------
    results : mapping of str to CVResult
        Results keyed by a label, for example the output of
        :func:`compare_retransformations`.

    Returns
    -------
    pandas.DataFrame
        One row per result with the columns of :data:`TABLE_COLUMNS`:
        fold mean and pooled RMSLE, pooled RMSE and MAE in millions of
        units, the pooled mean error, the ratio of forecast to observed
        total units and the fold mean of the smearing factor (1 for results
        without one). Forecasts are clipped at zero, as in the metrics.
    """
    table = {}
    for name, result in results.items():
        pooled = result.predictions
        y_true = pooled["y_true"].to_numpy(dtype=np.float64)
        y_pred = np.clip(pooled["y_pred"].to_numpy(dtype=np.float64), 0.0, None)
        scores = regression_metrics(y_true, y_pred, ("rmsle", "rmse", "mae"))
        folds = result.per_fold
        factor = folds[FACTOR_COLUMN].mean() if FACTOR_COLUMN in folds else 1.0
        observed = y_true.sum()
        table[name] = {
            "rmsle_mean": float(np.mean(_fold_rmsle(pooled))),
            "rmsle_pooled": scores["rmsle"],
            "rmse_pooled": scores["rmse"],
            "mae_pooled": scores["mae"],
            "mean_error": float(np.mean(y_pred - y_true)),
            "total_ratio": float(y_pred.sum() / observed) if observed else np.nan,
            "smearing_factor_mean": float(factor),
        }
    frame = pd.DataFrame.from_dict(table, orient="index")
    frame.index.name = "retransform"
    return frame.loc[:, list(TABLE_COLUMNS)]
