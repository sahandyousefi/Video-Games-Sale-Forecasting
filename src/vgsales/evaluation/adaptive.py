r"""Year-by-year evaluation of adaptive and split conformal intervals.

Adaptive conformal inference (:mod:`vgsales.models.adaptive`) is a
sequential method: the level of one forecast year depends on the coverage
realized in the years before it. It is evaluated over consecutive
validation blocks of an expanding window, one release year each in
``vgsales intervals``, in two stages.

1. For every block :math:`t`, a split conformal model
   (:class:`vgsales.models.conformal.SplitConformalRegressor`) is fitted on
   the training rows of the block: the point model :math:`\hat\mu_t` on the
   earlier training years and the absolute residuals of the latest
   ``calibration_years`` as calibration scores :math:`s_{t,i}`. The absolute
   residuals :math:`r_{t,j} = |z_j - \hat\mu_t(x_j)|` of the validation rows
   are kept with them (:func:`conformal_steps`). Nothing in this stage
   depends on the working level.
2. The level recursion runs over the stored blocks
   (:func:`adaptive_conformal`): row :math:`j` of block :math:`t` is
   covered when :math:`r_{t,j} \le \hat q_t(\alpha_t)`, the block
   miscoverage :math:`\mathrm{err}_t` updates the level, and the next block
   is scored at :math:`\alpha_{t+1}`.

Because the fits are shared, several step sizes, and split conformal
intervals as the step size :math:`\gamma = 0`, are compared on identical
point forecasts and calibration scores (:func:`compare_adaptive`). Any
difference in coverage comes from the working level alone.

Each block is scored on the modelling scale by its coverage, the width
:math:`2 \hat q_t` and the interval score at the nominal level,
:math:`2 \hat q_t + (2 / \alpha) \max\{r_{t,j} - \hat q_t, 0\}` (Gneiting
and Raftery, 2007). An unbounded interval has infinite width and score; an
empty set is scored as the degenerate interval at the point forecast. The
summary reports the mean of the yearly coverages, which is the quantity the
long-run bound refers to, the pooled coverage over rows, the largest and the
root mean square deviation of the yearly coverage from :math:`1 - \alpha`,
and the bound itself.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator

from vgsales.config import TARGET_TRANSFORMS
from vgsales.data.splits import ExpandingWindowSplit, Fold
from vgsales.evaluation.cv import check_target, resolve_folds
from vgsales.models.adaptive import AdaptiveLevel, long_run_bound
from vgsales.models.conformal import SplitConformalRegressor

SPLIT_METHOD: Final = "split"
METHOD_COLUMN: Final = "method"
STEP_COLUMNS: Final = (
    "fold",
    "val_start",
    "val_end",
    "n",
    "n_calibration",
    "level",
    "quantile",
    "unbounded",
    "empty",
    "coverage",
    "miscoverage",
    "width_log",
    "interval_score_log",
    "next_level",
)
SUMMARY_KEYS: Final = (
    "gamma",
    "n_steps",
    "mean_coverage",
    "pooled_coverage",
    "mean_miscoverage",
    "deviation",
    "bound",
    "max_deviation",
    "rms_deviation",
    "mean_width_log",
    "n_unbounded",
    "n_empty",
    "final_level",
)


@dataclass(frozen=True)
class ConformalStep:
    """Calibration scores and validation residuals of one forecast block.

    Attributes
    ----------
    fold : int
        Position of the block in the sequence.
    val_years : tuple of int
        First and last release year of the block.
    calibration_years : tuple of int
        First and last release year of the calibration set.
    n_train : int
        Rows of the proper training set of the point model.
    scores : numpy.ndarray
        Absolute residuals of the calibration rows.
    residuals : numpy.ndarray
        Absolute residuals of the validation rows on the modelling scale.
    index : pandas.Index
        Index labels of the validation rows.
    y_true : numpy.ndarray
        Observed sales of the validation rows on the original scale.
    center : numpy.ndarray
        Point forecasts of the validation rows on the modelling scale.
    """

    fold: int
    val_years: tuple[int, int]
    calibration_years: tuple[int, int]
    n_train: int
    scores: np.ndarray
    residuals: np.ndarray
    index: pd.Index
    y_true: np.ndarray
    center: np.ndarray

    @property
    def n(self) -> int:
        """Number of validation rows."""
        return int(self.residuals.size)


def _modelling_scale(y: np.ndarray, transform: str) -> np.ndarray:
    if transform not in TARGET_TRANSFORMS:
        raise ValueError(
            f"target_transform must be one of {TARGET_TRANSFORMS}, got {transform!r}"
        )
    return np.log1p(y) if transform == "log1p" else y


def _check_order(folds: Sequence[Fold]) -> None:
    for earlier, later in pairwise(folds):
        if later.val_years[0] <= earlier.val_years[1]:
            raise ValueError(
                "blocks must be in release-year order without overlap; got "
                f"{earlier.val_years} before {later.val_years}"
            )


def conformal_steps(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: ArrayLike,
    cv: ExpandingWindowSplit | Sequence[Fold],
    *,
    alpha: float = 0.1,
    calibration_years: int = 2,
    target_transform: str = "log1p",
) -> list[ConformalStep]:
    """Fit a split conformal model for every block and keep its residuals.

    Parameters
    ----------
    estimator : estimator
        Unfitted point regressor on the modelling scale.
    X : pandas.DataFrame
        Feature frame with the ``release_year`` column.
    y : array-like of float
        Observed sales on the original scale.
    cv : ExpandingWindowSplit or sequence of Fold
        Blocks in release-year order, typically one year each.
    alpha : float, default 0.1
        Nominal miscoverage; every calibration set must be large enough for
        its split conformal quantile.
    calibration_years : int, default 2
        Latest training years of each block that form its calibration set.
    target_transform : {"log1p", "identity"}, default "log1p"
        Modelling scale of the point model and the scores.

    Returns
    -------
    list of ConformalStep
        One entry per block, in order.

    Raises
    ------
    ValueError
        If the blocks overlap or are not in release-year order, or a
        calibration set is too small for ``alpha``.
    """
    target = check_target(y, len(X))
    z = _modelling_scale(target, target_transform)
    folds = resolve_folds(cv, X)
    _check_order(folds)
    steps = []
    for k, fold in enumerate(folds):
        model = SplitConformalRegressor(
            estimator, alpha=alpha, calibration_years=calibration_years
        )
        model.fit(X.iloc[fold.train_idx], z[fold.train_idx])
        X_val = X.iloc[fold.val_idx]
        center = model.predict(X_val)
        steps.append(
            ConformalStep(
                fold=k,
                val_years=fold.val_years,
                calibration_years=model.calibration_years_,
                n_train=model.n_train_,
                scores=model.scores_,
                residuals=np.abs(z[fold.val_idx] - center),
                index=X_val.index,
                y_true=target[fold.val_idx],
                center=center,
            )
        )
    return steps


def _interval_scores(
    residuals: np.ndarray, quantile: float, alpha: float
) -> tuple[float, float]:
    """Mean width and interval score of the band :math:`\\pm q` on the log scale."""
    if quantile == math.inf:
        return math.inf, math.inf
    half = max(quantile, 0.0)
    penalty = (2.0 / alpha) * np.maximum(residuals - half, 0.0)
    return 2.0 * half, float(np.mean(2.0 * half + penalty))


@dataclass(frozen=True)
class AdaptiveConformalResult:
    """Year-by-year intervals of adaptive conformal inference.

    Attributes
    ----------
    per_step : pandas.DataFrame
        One row per block with the columns of :data:`STEP_COLUMNS`.
    predictions : pandas.DataFrame
        Validation rows indexed by their labels, with ``fold``, ``y_true``,
        ``center_log``, ``lower_log``, ``upper_log`` and ``covered``.
    alpha : float
        Nominal miscoverage.
    gamma : float
        Step size; zero for split conformal intervals.
    initial : float
        Working level of the first block.
    """

    per_step: pd.DataFrame
    predictions: pd.DataFrame
    alpha: float
    gamma: float
    initial: float

    def summary(self) -> dict[str, float]:
        """Coverage, width and the long-run bound over all blocks.

        Returns
        -------
        dict of str to float
            Values of :data:`SUMMARY_KEYS`. ``mean_width_log`` averages the
            bounded blocks only; ``bound`` is infinite for ``gamma = 0``.
        """
        steps = self.per_step
        nominal = 1.0 - self.alpha
        gap = steps["coverage"].to_numpy() - nominal
        bounded = steps.loc[~steps["unbounded"], "width_log"]
        mean_miscoverage = float(steps["miscoverage"].mean())
        return {
            "gamma": self.gamma,
            "n_steps": len(steps),
            "mean_coverage": float(steps["coverage"].mean()),
            "pooled_coverage": float(self.predictions["covered"].mean()),
            "mean_miscoverage": mean_miscoverage,
            "deviation": abs(mean_miscoverage - self.alpha),
            "bound": long_run_bound(self.initial, self.gamma, len(steps)),
            "max_deviation": float(np.max(np.abs(gap))),
            "rms_deviation": float(np.sqrt(np.mean(gap**2))),
            "mean_width_log": float(bounded.mean()) if len(bounded) else math.inf,
            "n_unbounded": int(steps["unbounded"].sum()),
            "n_empty": int(steps["empty"].sum()),
            "final_level": float(steps["next_level"].iloc[-1]),
        }


def adaptive_conformal(
    steps: Sequence[ConformalStep],
    alpha: float,
    gamma: float,
    *,
    initial: float | None = None,
) -> AdaptiveConformalResult:
    """Run the level recursion of adaptive conformal inference over the blocks.

    Parameters
    ----------
    steps : sequence of ConformalStep
        Output of :func:`conformal_steps`, in release-year order.
    alpha : float
        Nominal miscoverage in (0, 1).
    gamma : float
        Step size, at least zero; zero gives split conformal intervals.
    initial : float, optional
        Working level of the first block, in [0, 1]; defaults to ``alpha``.

    Returns
    -------
    AdaptiveConformalResult
        Per-block scores and per-row intervals.

    Raises
    ------
    ValueError
        If ``steps`` is empty or a parameter is out of range.
    """
    if not steps:
        raise ValueError("at least one step is required")
    tracker = AdaptiveLevel(alpha, gamma, initial)
    rows, frames = [], []
    for step in steps:
        level = tracker.level
        quantile = tracker.quantile(step.scores)
        covered = step.residuals <= quantile
        miscoverage = 1.0 - float(covered.mean())
        width, score = _interval_scores(step.residuals, quantile, tracker.alpha)
        next_level = tracker.update(miscoverage)
        rows.append(
            {
                "fold": step.fold,
                "val_start": step.val_years[0],
                "val_end": step.val_years[1],
                "n": step.n,
                "n_calibration": int(step.scores.size),
                "level": level,
                "quantile": quantile,
                "unbounded": quantile == math.inf,
                "empty": quantile == -math.inf,
                "coverage": 1.0 - miscoverage,
                "miscoverage": miscoverage,
                "width_log": width,
                "interval_score_log": score,
                "next_level": next_level,
            }
        )
        frames.append(
            pd.DataFrame(
                {
                    "fold": step.fold,
                    "y_true": step.y_true,
                    "center_log": step.center,
                    "lower_log": step.center - quantile,
                    "upper_log": step.center + quantile,
                    "covered": covered,
                },
                index=step.index,
            )
        )
    return AdaptiveConformalResult(
        per_step=pd.DataFrame(rows, columns=list(STEP_COLUMNS)),
        predictions=pd.concat(frames),
        alpha=tracker.alpha,
        gamma=tracker.gamma,
        initial=tracker.initial,
    )


def method_name(gamma: float) -> str:
    """Label of a step size: ``split`` for zero, else ``aci_<gamma>``."""
    return SPLIT_METHOD if gamma == 0.0 else f"aci_{gamma:g}"


def compare_adaptive(
    steps: Sequence[ConformalStep],
    alpha: float,
    gammas: Iterable[float],
    *,
    initial: float | None = None,
) -> dict[str, AdaptiveConformalResult]:
    """Run split conformal and adaptive intervals on the same blocks.

    Parameters
    ----------
    steps : sequence of ConformalStep
        Output of :func:`conformal_steps`.
    alpha : float
        Nominal miscoverage.
    gammas : iterable of float
        Positive step sizes of the adaptive method.
    initial : float, optional
        Working level of the first block; defaults to ``alpha``.

    Returns
    -------
    dict of str to AdaptiveConformalResult
        ``split`` first, then one entry per step size labelled by
        :func:`method_name`.
    """
    values = [float(g) for g in gammas]
    if not values or any(not g > 0.0 for g in values):
        raise ValueError(f"gammas must be positive numbers, got {values}")
    if len(set(values)) != len(values):
        raise ValueError(f"gammas has duplicates: {values}")
    return {
        method_name(gamma): adaptive_conformal(steps, alpha, gamma, initial=initial)
        for gamma in [0.0, *values]
    }


def adaptive_table(results: Mapping[str, AdaptiveConformalResult]) -> pd.DataFrame:
    """Long table of the per-block scores of several methods."""
    frames = []
    for name, result in results.items():
        frame = result.per_step.copy()
        frame.insert(0, METHOD_COLUMN, name)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def adaptive_summary(results: Mapping[str, AdaptiveConformalResult]) -> pd.DataFrame:
    """Summary of :meth:`AdaptiveConformalResult.summary` by method."""
    table = pd.DataFrame.from_dict(
        {name: r.summary() for name, r in results.items()}, orient="index"
    )
    table.index.name = METHOD_COLUMN
    return table.loc[:, list(SUMMARY_KEYS)]
