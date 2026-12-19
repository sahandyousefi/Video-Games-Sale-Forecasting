r"""Comparison of the links of the scale model on the folds.

The normalized conformal intervals and the conformal predictive distribution
divide every residual by a fitted scale (:mod:`vgsales.models.normalized`). With
the identity link the scale model is a regression on the absolute residuals,
whose prediction can fall below zero and is then set to a floor; with the log
link it is a regression on their logarithm. Both give the same marginal
guarantee, so the choice rests on how the width is distributed over the
releases, which this module measures on the expanding-window folds. Each method
is fitted twice on the rows of every fold, with the same point model, the same
cross-fitting folds and the same calibration years, so the two results differ by
the link only.

For each method and link the summary gives the pooled coverage, the mean width
and the interval score on the log scale, :math:`\mathrm{CRPS}_3` and, for the
predictive distribution, :math:`\mathrm{CRPS}_K` on the grid. The spread of the
coverage over bins of the point forecast shows whether a scale follows the
residuals across the range of forecasts. The mean over the folds of the share of
releases at the floor, among the validation rows and among the largest tenth of
the calibration scores, shows how far the conformal quantile rests on the floor.

Two tests compare the links. The signed-rank test of the fold scores looks at the
variation between release years with the power that a few folds allow. The model
confidence set of the two links (:mod:`vgsales.evaluation.model_set`) resamples
titles; with two entries its p-value is that of a two-sided bootstrap test of
equal expected interval scores.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, clone

from vgsales.config import IDENTITY_LINK, LOG_LINK, SCALE_LINKS
from vgsales.data.splits import ExpandingWindowSplit, Fold
from vgsales.evaluation.coverage import coverage_by_forecast, coverage_homogeneity
from vgsales.evaluation.cv import resolve_folds
from vgsales.evaluation.interval_cv import IntervalCVResult, compare_intervals
from vgsales.evaluation.model_set import (
    ModelConfidenceSet,
    interval_losses,
    model_confidence_set,
)
from vgsales.evaluation.significance import signed_rank_test

SCALE_LINK_METHODS: Final = ("normalized", "conformal_distribution")
LINK_SCORES: Final = ("interval_score_log", "crps3_log", "crps_grid_log")
_POOLED: Final = ("coverage", "width_log", *LINK_SCORES)
_FOLD_MEANS: Final = ("floored_share", "top_floored_share")


@dataclass(frozen=True)
class ScaleLinkComparison:
    """Cross-validated intervals of each method under both links.

    Attributes
    ----------
    results : mapping of str to mapping of str to IntervalCVResult
        Results keyed by method and then by link, all on the same folds.
    model_sets : mapping of str to ModelConfidenceSet
        Model confidence set of the two links of each method by the interval
        score on the ``log1p`` scale.
    alpha : float
        Nominal miscoverage of the intervals.
    n_bins : int
        Number of bins of the point forecast behind the coverage spread.
    """

    results: Mapping[str, Mapping[str, IntervalCVResult]]
    model_sets: Mapping[str, ModelConfidenceSet]
    alpha: float
    n_bins: int

    def summary(self) -> pd.DataFrame:
        """Scores and floor shares of every method and link.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``method`` and ``link``, with the pooled ``coverage``,
            ``width_log`` and scores of :data:`LINK_SCORES` (NaN where a
            method has no grid), ``coverage_spread``, the fold means of
            ``floored_share`` and ``top_floored_share``, and ``in_set``.
        """
        rows = {}
        for method, links in self.results.items():
            bins = coverage_by_forecast(links, self.n_bins)
            spread = coverage_homogeneity(bins, self.alpha)["spread"]
            members = self.model_sets[method].members
            for link, result in links.items():
                pooled = result.pooled()
                rows[method, link] = {
                    **{name: pooled.get(name, np.nan) for name in _POOLED},
                    "coverage_spread": float(spread[link]),
                    **{n: float(result.per_fold[n].mean()) for n in _FOLD_MEANS},
                    "in_set": link in members,
                }
        table = pd.DataFrame.from_dict(rows, orient="index")
        table.index = pd.MultiIndex.from_tuples(table.index, names=["method", "link"])
        return table

    def paired_tests(self) -> pd.DataFrame:
        """Tests of the log link against the identity link.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``method`` and ``score``, with the median over folds of
            the score with the log link minus that with the identity link, the
            number of folds on which the log link scores lower, the number of
            folds, the signed-rank p-value with its smallest attainable value,
            and ``p_titles``, the p-value of the title bootstrap, which is
            computed for the interval score only.
        """
        rows = {}
        for method, links in self.results.items():
            for score in LINK_SCORES:
                if any(score not in result.metrics for result in links.values()):
                    continue
                folds = [links[k].per_fold[score].to_numpy() for k in SCALE_LINKS]
                difference = folds[1] - folds[0]
                test = signed_rank_test(difference)
                titles = self.model_sets[method].table["p_value"].min()
                rows[method, score] = {
                    "median_diff": float(np.median(difference)),
                    "n_better": int((difference < 0).sum()),
                    "n_folds": int(difference.size),
                    "p_value": test.p_value,
                    "p_min": test.p_min,
                    "p_titles": titles if score == "interval_score_log" else np.nan,
                }
        table = pd.DataFrame.from_dict(rows, orient="index")
        table.index = pd.MultiIndex.from_tuples(table.index, names=["method", "score"])
        return table


def compare_scale_links(
    models: Mapping[str, BaseEstimator],
    X: pd.DataFrame,
    y: ArrayLike,
    cv: ExpandingWindowSplit | Sequence[Fold],
    *,
    groups: pd.Series,
    alpha: float,
    target_transform: str = "log1p",
    n_levels: int | None = None,
    n_bins: int = 5,
    set_alpha: float = 0.1,
    n_resamples: int = 2000,
    seed: int | None = 0,
) -> ScaleLinkComparison:
    """Cross-validate interval methods with both links of their scale model.

    Parameters
    ----------
    models : mapping of str to estimator
        Unfitted interval models with a ``scale_link`` parameter, whose value
        is replaced by each link in turn.
    X, y, cv, alpha, target_transform, n_levels
        As for :func:`vgsales.evaluation.interval_cv.cross_validate_intervals`.
    groups : pandas.Series
        Title group of every row of ``X``, resampled together by the model
        confidence set.
    n_bins : int, default 5
        Bins of the point forecast behind the coverage spread.
    set_alpha : float, default 0.1
        One minus the confidence level of the model confidence sets.
    n_resamples : int, default 2000
        Bootstrap replicates of the model confidence sets.
    seed : int or None, default 0
        Seed of the bootstrap.

    Returns
    -------
    ScaleLinkComparison
        Results, summaries and tests.

    Raises
    ------
    ValueError
        If ``models`` is empty or a model has no scale model with a link.
    """
    if not models:
        raise ValueError("models must not be empty")
    without = [
        method
        for method, model in models.items()
        if not hasattr(model, "scale_link") or model.scale_estimator is None
    ]
    if without:
        raise ValueError(f"interval methods without a scale model: {without}")
    folds = resolve_folds(cv, X, None)
    results, model_sets = {}, {}
    for method, model in models.items():
        variants = {
            link: clone(model).set_params(scale_link=link)
            for link in (IDENTITY_LINK, LOG_LINK)
        }
        results[method] = compare_intervals(
            variants,
            X,
            y,
            folds,
            alpha=alpha,
            target_transform=target_transform,
            n_levels=n_levels,
        )
        losses = interval_losses(results[method])
        model_sets[method] = model_confidence_set(
            losses,
            groups.loc[losses.index],
            alpha=set_alpha,
            n_resamples=n_resamples,
            seed=seed,
            metric="interval_score_log",
        )
    return ScaleLinkComparison(
        results=results, model_sets=model_sets, alpha=float(alpha), n_bins=n_bins
    )
