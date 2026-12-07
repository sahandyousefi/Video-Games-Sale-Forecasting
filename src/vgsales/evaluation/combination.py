r"""Weights of stacked combinations across cross-validation folds.

A stacked combination (:class:`vgsales.models.combination.CombinedRegressor`
with ``method="stacked"``) estimates its weights :math:`\hat w^{(k)}` inside
the training window of every outer fold :math:`k`, from out-of-fold
forecasts of the latest training years. Two diagnostics follow from each
fit:

- the weights themselves. Weights that move between components from one
  fold to the next indicate that their estimation error is large relative
  to the differences in accuracy between the components, the usual
  explanation of why estimated weights often fail to improve on equal
  weights (Smith and Wallis, 2009);
- the RMSE on the modelling scale of every component and of the stacked
  combination over the pooled inner out-of-fold rows. The combination is
  fitted on these rows, so its inner RMSE is optimistic, and only the outer
  fold scores of :func:`vgsales.evaluation.cv.compare_models` measure its
  accuracy.

:class:`WeightRecorder` collects both as a fold callback of
:func:`vgsales.evaluation.cv.compare_models` or
:func:`vgsales.evaluation.retransform.compare_with_smearing`. When the
training window spans too few years for the inner folds, the combination
uses equal weights and its inner scores are missing.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor

from vgsales.data.splits import Fold
from vgsales.models.combination import COMBINED, CombinedRegressor

WEIGHT_COLUMNS: Final = (
    "model",
    "fold",
    "inner_years",
    "component",
    "weight",
    "inner_rmse",
)


def _stacked(model: BaseEstimator) -> CombinedRegressor | None:
    inner = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    if isinstance(inner, CombinedRegressor) and inner.method == "stacked":
        return inner
    return None


def _years(years: tuple[int, ...] | None) -> str:
    if not years:
        return ""
    return str(years[0]) if len(years) == 1 else f"{years[0]}-{years[-1]}"


def combination_rows(
    name: str, fold: int, model: BaseEstimator
) -> list[dict[str, Any]]:
    """Rows of the weight table for one fitted model.

    Parameters
    ----------
    name : str
        Model name.
    fold : int
        Outer fold number.
    model : estimator
        Fitted model, bare or wrapped by
        :func:`vgsales.models.target.with_target_transform`.

    Returns
    -------
    list of dict
        One row per component and one for the combination (component
        ``"combination"``, weight missing), with the columns of
        :data:`WEIGHT_COLUMNS`; empty unless ``model`` is a stacked
        combination.
    """
    combined = _stacked(model)
    if combined is None:
        return []
    scores = combined.inner_scores_
    years = _years(combined.inner_years_)
    rows = []
    for component, weight in combined.weight_table().items():
        rmse = np.nan if scores is None else float(scores[component])
        rows.append((component, float(weight), rmse))
    rows.append(
        (COMBINED, np.nan, np.nan if scores is None else float(scores[COMBINED]))
    )
    return [
        dict(zip(WEIGHT_COLUMNS, (name, fold, years, *row), strict=True))
        for row in rows
    ]


class WeightRecorder:
    """Fold callback that collects the weights of stacked combinations.

    Passed as ``on_fold`` to :func:`vgsales.evaluation.cv.compare_models`, it
    is called with the model name, the fold number, the fold and the fitted
    model, and keeps the rows of :func:`combination_rows`.
    """

    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []

    def __call__(self, name: str, fold: int, _: Fold, model: BaseEstimator) -> None:
        self._rows.extend(combination_rows(name, fold, model))

    def table(self) -> pd.DataFrame:
        """Collected rows in the order of the fits, with the weight columns."""
        return pd.DataFrame(self._rows, columns=list(WEIGHT_COLUMNS))


def weight_matrix(table: pd.DataFrame, model: str) -> pd.DataFrame:
    """Weights and inner RMSE of one model, one row per fold.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :meth:`WeightRecorder.table`.
    model : str
        Model name.

    Returns
    -------
    pandas.DataFrame
        Indexed by fold, with the inner years, one weight column per
        component and one ``rmse <component>`` column per component and for
        the combination, in the order of the components.

    Raises
    ------
    ValueError
        If ``table`` has no rows for ``model``.
    """
    rows = table.loc[table["model"] == model]
    if rows.empty:
        raise ValueError(f"no stacked weights recorded for {model!r}")
    order = list(dict.fromkeys(rows["component"]))
    components = [c for c in order if c != COMBINED]
    weights = rows.pivot(index="fold", columns="component", values="weight")
    rmse = rows.pivot(index="fold", columns="component", values="inner_rmse")
    out = rows.groupby("fold", sort=True)[["inner_years"]].first()
    out = out.join(weights.loc[:, components])
    rmse = rmse.loc[:, order].rename(columns=lambda c: f"rmse {c}")
    return out.join(rmse)
