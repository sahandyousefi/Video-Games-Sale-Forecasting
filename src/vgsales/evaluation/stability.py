r"""Sensitivity of cross-validated scores and forecasts to the random seed.

The boosting models subsample rows and columns, CatBoost draws random
permutations for its ordered target statistics, and the MLP depends on its
initialisation, dropout masks and batch order. Given the data, their scores
and forecasts are random. A difference between two models that is smaller
than the variation of one of them across seeds is not evidence that either
model is better.

A model is refitted with the seeds :math:`s = 1, \dots, S` on one set of
folds. With :math:`m_{ks}` the score of fold :math:`k` under seed :math:`s`
and :math:`\bar m_s = K^{-1} \sum_k m_{ks}` the fold mean of seed :math:`s`,
:meth:`SeedCVResult.summary` reports for each metric

- ``seed_mean``: the mean of :math:`\bar m_s` over the seeds;
- ``seed_sd``: the sample standard deviation of :math:`\bar m_s` across
  seeds, the seed noise of the fold mean that model comparisons report;
- ``fold_seed_sd``: the mean over folds of the standard deviation of
  :math:`m_{ks}` across seeds, the seed noise of a single fold's score;
- ``fold_sd``: the standard deviation across folds of the seed-averaged
  scores :math:`S^{-1} \sum_s m_{ks}`, the variation from one block of
  release years to the next, for comparison.

For the holdout, the model is fitted on all development rows with every
seed and predicts the holdout rows. With :math:`\hat z_{is}` the forecast of
row :math:`i` under seed :math:`s` on the modelling scale
:math:`z = \log(1 + y)`, the spread of a row is the sample standard
deviation :math:`d_i = \mathrm{sd}_s(\hat z_{is})`. On this scale a spread
of 0.05 corresponds to about 5% of the forecast in units.
:func:`forecast_spread` summarises the :math:`d_i` over rows, and
:func:`holdout_seed_scores` scores the forecasts of each seed.

The seeds vary only the randomness inside the fit. The folds, the
preprocessing and the data are the same for every seed, so the spread is a
lower bound on the uncertainty of the scores, not a confidence interval.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator

from vgsales.data.splits import ExpandingWindowSplit, Fold
from vgsales.evaluation.cv import (
    FOLD_COLUMN,
    CVResult,
    check_target,
    cross_validate,
    resolve_folds,
)
from vgsales.evaluation.metrics import METRIC_NAMES, regression_metrics
from vgsales.models.target import with_target_transform

SEED_COLUMN: Final = "seed"
SUMMARY_COLUMNS: Final = ("seed_mean", "seed_sd", "fold_seed_sd", "fold_sd")
SPREAD_KEYS: Final = (
    "mean_sd_log",
    "median_sd_log",
    "p90_sd_log",
    "max_sd_log",
)
TABLE_COLUMNS: Final = (*SUMMARY_COLUMNS, "holdout_mean", "holdout_sd", *SPREAD_KEYS)

Builder = Callable[[int], BaseEstimator]

logger = logging.getLogger(__name__)


def seed_sequence(base: int, n_seeds: int) -> tuple[int, ...]:
    """Consecutive seeds ``base, base + 1, ..., base + n_seeds - 1``.

    Raises
    ------
    ValueError
        If ``base`` is not a non-negative integer or ``n_seeds`` is below 2.
    """
    for name, value, minimum in (("base", base, 0), ("n_seeds", n_seeds, 2)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return tuple(range(base, base + n_seeds))


def _check_seeds(seeds: Sequence[int]) -> tuple[int, ...]:
    values = tuple(seeds)
    if len(values) < 2:
        raise ValueError("at least two seeds are needed to measure their spread")
    if len(set(values)) != len(values):
        raise ValueError(f"seeds must be distinct, got {values}")
    return values


@dataclass(frozen=True)
class SeedCVResult:
    """Cross-validation results of one model refitted with several seeds.

    Attributes
    ----------
    results : dict of int to CVResult
        Result of every seed, all on the same folds.
    """

    results: dict[int, CVResult]

    @property
    def seeds(self) -> tuple[int, ...]:
        """Seeds in the order they were fitted."""
        return tuple(self.results)

    @property
    def metrics(self) -> tuple[str, ...]:
        """Metric names shared by all seeds."""
        return next(iter(self.results.values())).metrics

    def scores(self) -> pd.DataFrame:
        """Per-fold scores of every seed in long form.

        Returns
        -------
        pandas.DataFrame
            Columns ``seed``, ``fold`` and one column per metric.
        """
        frames = []
        for seed, result in self.results.items():
            frame = result.per_fold.loc[:, [FOLD_COLUMN, *self.metrics]].copy()
            frame.insert(0, SEED_COLUMN, seed)
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    def fold_table(self, metric: str) -> pd.DataFrame:
        """Mean, standard deviation, minimum and maximum of a metric across seeds.

        Returns
        -------
        pandas.DataFrame
            One row per fold, indexed by ``fold``.

        Raises
        ------
        ValueError
            If ``metric`` was not computed.
        """
        if metric not in self.metrics:
            raise ValueError(f"metric {metric!r} was not computed")
        wide = self.scores().pivot(
            index=FOLD_COLUMN, columns=SEED_COLUMN, values=metric
        )
        return pd.DataFrame(
            {
                "mean": wide.mean(axis=1),
                "sd": wide.std(axis=1, ddof=1),
                "min": wide.min(axis=1),
                "max": wide.max(axis=1),
            }
        )

    def summary(self) -> pd.DataFrame:
        """Seed and fold variation of every metric.

        Returns
        -------
        pandas.DataFrame
            Indexed by metric, with the columns of :data:`SUMMARY_COLUMNS`.
        """
        scores = self.scores()
        rows = {}
        for metric in self.metrics:
            wide = scores.pivot(index=FOLD_COLUMN, columns=SEED_COLUMN, values=metric)
            fold_means = wide.mean(axis=0)
            rows[metric] = {
                "seed_mean": float(fold_means.mean()),
                "seed_sd": float(fold_means.std(ddof=1)),
                "fold_seed_sd": float(wide.std(axis=1, ddof=1).mean()),
                "fold_sd": float(wide.mean(axis=1).std(ddof=1)),
            }
        table = pd.DataFrame.from_dict(rows, orient="index")
        table.index.name = "metric"
        return table.loc[:, list(SUMMARY_COLUMNS)]


def cross_validate_seeds(
    build: Builder,
    X: pd.DataFrame,
    y: ArrayLike,
    cv: ExpandingWindowSplit | Sequence[Fold],
    seeds: Sequence[int],
    *,
    groups: ArrayLike | None = None,
    target_transform: str = "log1p",
    metrics: tuple[str, ...] = METRIC_NAMES,
) -> SeedCVResult:
    """Cross-validate a model once per seed on one set of folds.

    Parameters
    ----------
    build : callable
        Returns the unfitted model for a seed, for example
        ``lambda s: make_model(name, config, random_state=s)``.
    X : pandas.DataFrame
        Pre-release feature frame.
    y : array-like of float
        Observed sales on the original scale.
    cv : ExpandingWindowSplit or sequence of Fold
        Splitter or precomputed folds; the folds are computed once.
    seeds : sequence of int
        At least two distinct seeds.
    groups, target_transform, metrics
        As in :func:`vgsales.evaluation.cv.cross_validate`.

    Returns
    -------
    SeedCVResult
        Results keyed by seed.
    """
    seeds = _check_seeds(seeds)
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")
    folds = resolve_folds(cv, X, groups)
    results = {}
    for seed in seeds:
        logger.info("cross-validating seed %d on %d folds", seed, len(folds))
        results[seed] = cross_validate(
            build(seed),
            X,
            y,
            folds,
            target_transform=target_transform,
            metrics=metrics,
        )
    return SeedCVResult(results=results)


def seed_forecasts(
    build: Builder,
    X_train: pd.DataFrame,
    y_train: ArrayLike,
    X_test: pd.DataFrame,
    seeds: Sequence[int],
    *,
    target_transform: str = "log1p",
) -> pd.DataFrame:
    """Fit the model with every seed and forecast the test rows.

    Parameters
    ----------
    build : callable
        Returns the unfitted model for a seed.
    X_train : pandas.DataFrame
        Training rows, for example all development years.
    y_train : array-like of float
        Observed sales of the training rows on the original scale.
    X_test : pandas.DataFrame
        Rows to forecast, for example the holdout years.
    seeds : sequence of int
        At least two distinct seeds.
    target_transform : {"log1p", "identity"}, default "log1p"
        Scale on which the model is fitted.

    Returns
    -------
    pandas.DataFrame
        Forecasts on the original scale, indexed like ``X_test``, with one
        column per seed.
    """
    seeds = _check_seeds(seeds)
    target = check_target(y_train, len(X_train))
    columns = {}
    for seed in seeds:
        model = with_target_transform(build(seed), target_transform)
        model.fit(X_train, target)
        columns[seed] = np.asarray(model.predict(X_test), dtype=np.float64)
    frame = pd.DataFrame(columns, index=X_test.index)
    frame.columns.name = SEED_COLUMN
    return frame


def forecast_spread(forecasts: pd.DataFrame) -> dict[str, float]:
    """Summarise the across-seed spread of forecasts on the ``log1p`` scale.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        Output of :func:`seed_forecasts`; values are clipped at zero.

    Returns
    -------
    dict of str to float
        Mean, median, 90th percentile and maximum over rows of the
        per-row standard deviation across seeds, keyed by
        :data:`SPREAD_KEYS`.

    Raises
    ------
    ValueError
        If there are fewer than two seeds or no rows.
    """
    if forecasts.shape[1] < 2 or forecasts.shape[0] == 0:
        raise ValueError("forecasts need at least two seeds and one row")
    log = np.log1p(forecasts.to_numpy(dtype=np.float64).clip(0.0, None))
    spread = log.std(axis=1, ddof=1)
    return {
        "mean_sd_log": float(spread.mean()),
        "median_sd_log": float(np.median(spread)),
        "p90_sd_log": float(np.quantile(spread, 0.9)),
        "max_sd_log": float(spread.max()),
    }


def holdout_seed_scores(
    forecasts: pd.DataFrame,
    y_true: ArrayLike,
    metrics: tuple[str, ...] = METRIC_NAMES,
) -> pd.DataFrame:
    """Score the forecasts of every seed.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        Output of :func:`seed_forecasts`.
    y_true : array-like of float
        Observed sales of the forecast rows, aligned by position.
    metrics : tuple of str, optional
        Metric names from :data:`vgsales.evaluation.metrics.METRIC_NAMES`.

    Returns
    -------
    pandas.DataFrame
        One row per seed, indexed by ``seed``, one column per metric.
    """
    target = check_target(y_true, len(forecasts))
    rows = {
        seed: regression_metrics(target, forecasts[seed].to_numpy(), metrics)
        for seed in forecasts.columns
    }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = SEED_COLUMN
    return table.loc[:, list(metrics)]


@dataclass(frozen=True)
class StabilityRun:
    """Seed stability of one model on the folds and on the holdout.

    Attributes
    ----------
    cv : SeedCVResult
        Cross-validation results of every seed.
    holdout : pandas.DataFrame
        Holdout scores of every seed, from :func:`holdout_seed_scores`.
    spread : dict of str to float
        Spread of the holdout forecasts, from :func:`forecast_spread`.
    """

    cv: SeedCVResult
    holdout: pd.DataFrame
    spread: dict[str, float]


def stability_run(
    build: Builder,
    X: pd.DataFrame,
    y: ArrayLike,
    X_test: pd.DataFrame,
    y_test: ArrayLike,
    cv: ExpandingWindowSplit | Sequence[Fold],
    seeds: Sequence[int],
    *,
    target_transform: str = "log1p",
    metrics: tuple[str, ...] = METRIC_NAMES,
) -> StabilityRun:
    """Run the seed stability check of one model.

    Parameters
    ----------
    build : callable
        Returns the unfitted model for a seed.
    X, y : pandas.DataFrame and array-like
        Development rows and their sales, for the folds and the final fits.
    X_test, y_test : pandas.DataFrame and array-like
        Holdout rows and their sales.
    cv : ExpandingWindowSplit or sequence of Fold
        Splitter or precomputed folds of the development rows.
    seeds : sequence of int
        At least two distinct seeds.
    target_transform, metrics
        As in :func:`cross_validate_seeds`.

    Returns
    -------
    StabilityRun
        Fold scores, holdout scores and forecast spread across seeds.
    """
    result = cross_validate_seeds(
        build, X, y, cv, seeds, target_transform=target_transform, metrics=metrics
    )
    forecasts = seed_forecasts(
        build, X, y, X_test, seeds, target_transform=target_transform
    )
    return StabilityRun(
        cv=result,
        holdout=holdout_seed_scores(forecasts, y_test, metrics),
        spread=forecast_spread(forecasts),
    )


def stability_table(runs: Mapping[str, StabilityRun], metric: str) -> pd.DataFrame:
    """Tabulate the seed and fold variation of ``metric`` for several models.

    Parameters
    ----------
    runs : mapping of str to StabilityRun
        Runs keyed by model name.
    metric : str
        Metric computed by every run.

    Returns
    -------
    pandas.DataFrame
        One row per model, indexed by ``model``, with the columns of
        :data:`TABLE_COLUMNS`: the cross-validation summary of ``metric``,
        the mean and standard deviation of its holdout value across seeds,
        and the spread of the holdout forecasts.

    Raises
    ------
    ValueError
        If ``runs`` is empty or a run lacks ``metric``.
    """
    if not runs:
        raise ValueError("runs must not be empty")
    rows = {}
    for name, run in runs.items():
        if metric not in run.cv.metrics:
            raise ValueError(f"metric {metric!r} was not computed for {name}")
        holdout = run.holdout[metric]
        rows[name] = {
            **run.cv.summary().loc[metric].to_dict(),
            "holdout_mean": float(holdout.mean()),
            "holdout_sd": float(holdout.std(ddof=1)),
            **run.spread,
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "model"
    return table.loc[:, list(TABLE_COLUMNS)]
