r"""Selection of the recency half-life on the release-year folds.

For a base estimator and candidate half-lives :math:`h_1, \dots, h_m`, every
candidate is cross-validated as a
:class:`vgsales.models.weighting.RecencyWeightedRegressor` on the same
expanding-window folds, next to the unweighted fit :math:`h = \infty`. The
weights of each fold are computed from its training rows, with :math:`T` the
latest training release year of that fold, so no validation year enters
them. The selected half-life minimises (or, for a coefficient of
determination, maximises) the fold mean of the selection metric, which
weights every validation block equally as in the hyperparameter search of
:mod:`vgsales.tuning.search`. Ties go to the longer half-life, and the
unweighted fit is kept unless a candidate improves on it.

For each candidate the table also reports the number of folds on which it
beats the unweighted fit and the mean share :math:`n_{\mathrm{eff}} / n` of
the training rows that its weights retain. The half-life is chosen on the
folds that also score it, so its cross-validated score is optimistic in the
same way as that of a tuned model; the holdout is not used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator

from vgsales.data.splits import ExpandingWindowSplit, Fold
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.evaluation.cv import CVResult, cross_validate, resolve_folds
from vgsales.evaluation.metrics import GREATER_IS_BETTER, METRIC_NAMES, PRIMARY_METRIC
from vgsales.models.weighting import (
    RecencyWeightedRegressor,
    accepts_sample_weight,
    check_half_life,
    effective_sample_size,
    recency_weights,
)

UNWEIGHTED: Final = math.inf
INDEX_NAME: Final = "half_life"


@dataclass(frozen=True)
class HalfLifeSelection:
    """Cross-validated scores of candidate half-lives of one estimator.

    Attributes
    ----------
    results : dict of float to CVResult
        Result of each half-life on the shared folds; ``inf`` is the
        unweighted fit.
    table : pandas.DataFrame
        One row per half-life (index ``half_life``, ``inf`` for equal
        weights) with the fold mean, fold standard deviation and pooled
        value of the selection metric, ``n_better`` (folds on which the
        candidate beats the unweighted fit), ``n_folds`` and ``ess_share``
        (fold mean of :math:`n_{\\mathrm{eff}} / n`).
    metric : str
        Selection metric.
    best : float
        Selected half-life; ``inf`` when no candidate beats equal weights.
    """

    results: dict[float, CVResult]
    table: pd.DataFrame
    metric: str
    best: float

    @property
    def best_half_life(self) -> float | None:
        """The selected half-life, or None for equal weights."""
        return None if math.isinf(self.best) else self.best


def candidate_half_lives(half_lives: Sequence[float]) -> list[float]:
    """Return the unweighted fit followed by the sorted, distinct candidates.

    Raises
    ------
    ValueError
        If ``half_lives`` is empty or holds a non-positive value.
    """
    if not half_lives:
        raise ValueError("half_lives must name at least one candidate")
    values = {check_half_life(h) for h in half_lives}
    finite = sorted(h for h in values if h is not None)
    return [UNWEIGHTED, *finite]


def fold_effective_share(
    X: pd.DataFrame, folds: Sequence[Fold], half_life: float | None
) -> np.ndarray:
    """Return :math:`n_{\\mathrm{eff}} / n` of the training weights of each fold."""
    shares = []
    for fold in folds:
        years = X[RELEASE_YEAR].to_numpy()[fold.train_idx]
        weights = recency_weights(years, half_life)
        shares.append(effective_sample_size(weights) / weights.size)
    return np.asarray(shares)


def _select(table: pd.DataFrame, metric: str) -> float:
    column = table[f"{metric}_mean"]
    best = column.max() if metric in GREATER_IS_BETTER else column.min()
    tied = column.index[np.isclose(column.to_numpy(), best, rtol=0.0, atol=1e-12)]
    return float(max(tied))


def select_half_life(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: ArrayLike,
    cv: ExpandingWindowSplit | Sequence[Fold],
    half_lives: Sequence[float],
    *,
    groups: ArrayLike | None = None,
    target_transform: str = "log1p",
    metric: str = PRIMARY_METRIC,
    metrics: tuple[str, ...] = METRIC_NAMES,
) -> HalfLifeSelection:
    """Cross-validate recency weights with each half-life and select one.

    Parameters
    ----------
    estimator : estimator
        Unfitted regressor or pipeline whose final estimator accepts
        ``sample_weight``.
    X, y, cv, groups, target_transform, metrics
        As in :func:`vgsales.evaluation.cv.cross_validate`. ``X`` must
        carry ``release_year``.
    half_lives : sequence of float
        Candidate half-lives in years; the unweighted fit is always added.
    metric : str, default "rmsle"
        Selection metric; it must be in ``metrics``.

    Returns
    -------
    HalfLifeSelection
        Results on the shared folds, the summary table and the selection.

    Raises
    ------
    ValueError
        If ``metric`` is not computed, a candidate is not positive or ``X``
        has no ``release_year`` column.
    TypeError
        If ``X`` is not a DataFrame or the estimator does not accept weights.
    """
    if metric not in metrics:
        raise ValueError(f"metric {metric!r} must be one of the computed {metrics}")
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")
    if RELEASE_YEAR not in X.columns:
        raise ValueError(f"X must carry '{RELEASE_YEAR}'")
    if not accepts_sample_weight(estimator):
        raise TypeError(f"{type(estimator).__name__} does not accept sample weights")
    folds = resolve_folds(cv, X, groups)
    candidates = candidate_half_lives(half_lives)
    results: dict[float, CVResult] = {}
    for half_life in candidates:
        weighted = RecencyWeightedRegressor(
            estimator, None if math.isinf(half_life) else half_life
        )
        results[half_life] = cross_validate(
            weighted,
            X,
            y,
            folds,
            target_transform=target_transform,
            metrics=metrics,
        )

    sign = -1.0 if metric in GREATER_IS_BETTER else 1.0
    reference = results[UNWEIGHTED].per_fold[metric].to_numpy()
    rows = {}
    for half_life, result in results.items():
        summary = result.summary()
        per_fold = result.per_fold[metric].to_numpy()
        share = fold_effective_share(
            X, folds, None if math.isinf(half_life) else half_life
        )
        rows[half_life] = {
            f"{metric}_mean": summary.loc["mean", metric],
            f"{metric}_std": summary.loc["std", metric],
            f"{metric}_pooled": summary.loc["pooled", metric],
            "n_better": int(np.sum(sign * (per_fold - reference) < 0)),
            "n_folds": len(folds),
            "ess_share": float(share.mean()),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = INDEX_NAME
    return HalfLifeSelection(
        results=results, table=table, metric=metric, best=_select(table, metric)
    )
