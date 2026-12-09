r"""Evaluation of slate forecasts on release-year folds.

For each expanding-window fold :math:`k`, the Gaussian predictive model of
:mod:`vgsales.models.gaussian` is fitted on the training rows, and the
variance :math:`\hat\tau_k^2` of the year effect of
:mod:`vgsales.models.slate` is estimated from out-of-sample residuals of
the latest training years, each predicted by the point model fitted on
strictly earlier years. The releases of each validation year form one
slate, whose observed total :math:`S_t = \sum_{i \in t} y_i` is compared
with two forecasts drawn from the same fit: with independent releases
(``independent``, :math:`\tau = 0`) and with the shared year effect
(``year_effect``, :math:`\tau = \hat\tau_k`). Both forecasts use the same
random numbers, so their differences come from :math:`\tau` alone.

Each forecast of a total is scored by

- coverage of the central :math:`(1 - \alpha)` interval
  :math:`[l_t, u_t]` given by quantiles of the draws;
- the interval score :math:`S_\alpha(l, u; S)` of Gneiting and Raftery
  (2007) and the width on the :math:`\log(1 + S)` scale, which keep slates
  of different size comparable;
- the CRPS of the draws on the :math:`\log(1 + S)` scale, estimated from
  the :math:`m` draws :math:`x_j` as

  .. math::

      \widehat{\mathrm{CRPS}} = \frac{1}{m} \sum_j |x_j - s|
          - \frac{1}{2 m^2} \sum_j \sum_l |x_j - x_l|,

  the energy form of Gneiting and Raftery (2007), with the double sum
  computed from the sorted draws;
- the PIT :math:`\hat F(S_t)`, the share of draws below the observed total
  (ties counted as one half), which is uniform for calibrated forecasts;
- the log ratio :math:`\log(1 + S_t) - \log(1 + \tilde S_t)` of the
  observed total to the median forecast :math:`\tilde S_t`.

There is one slate per validation year, so the number of slates equals the
number of folds and the coverage of a few slates is a coarse check. The
per-slate interval scores of the two forecasts are compared with the
paired Wilcoxon signed-rank test of :mod:`vgsales.evaluation.significance`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator

from vgsales.data.splits import ExpandingWindowSplit, Fold, describe_folds
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.evaluation.coverage import wilson_interval
from vgsales.evaluation.cv import (
    FOLD_COLUMN,
    check_target,
    fit_fold_model,
    resolve_folds,
)
from vgsales.evaluation.interval_cv import check_alpha
from vgsales.evaluation.significance import signed_rank_test
from vgsales.models.slate import YearEffect, fit_year_effect, forecast_slate

INDEPENDENT: Final = "independent"
YEAR_EFFECT: Final = "year_effect"
SLATE_METHODS: Final = (INDEPENDENT, YEAR_EFFECT)
SLATE_COLUMNS: Final = (
    "method",
    FOLD_COLUMN,
    RELEASE_YEAR,
    "n_releases",
    "year_std",
    "observed",
    "mean",
    "median",
    "lower",
    "upper",
    "covered",
    "below",
    "above",
    "width_log",
    "interval_score_log",
    "crps_log",
    "pit",
    "log_ratio",
)
SUMMARY_COLUMNS: Final = (
    "n_slates",
    "covered",
    "coverage",
    "coverage_low",
    "coverage_high",
    "below",
    "above",
    "width_log",
    "interval_score_log",
    "crps_log",
    "mean_pit",
    "mean_log_ratio",
)
YEAR_EFFECT_COLUMNS: Final = (FOLD_COLUMN, "n_years", "first_year", "variance", "std")
_SCORES: Final = ("interval_score_log", "crps_log")


def sample_crps(draws: ArrayLike, observed: float) -> float:
    """CRPS of an empirical distribution given by draws.

    Parameters
    ----------
    draws : array-like of float
        Draws from the predictive distribution.
    observed : float
        Observed value.

    Returns
    -------
    float
        :math:`m^{-1} \\sum_j |x_j - s| - (2 m^2)^{-1} \\sum_{j, l} |x_j - x_l|`.

    Raises
    ------
    ValueError
        If ``draws`` is empty or a value is not finite.
    """
    x = np.sort(np.asarray(draws, dtype=np.float64).ravel())
    if x.size == 0:
        raise ValueError("draws must not be empty")
    if not (np.isfinite(x).all() and np.isfinite(observed)):
        raise ValueError("draws and observed must be finite")
    m = x.size
    # sum_{j, l} |x_j - x_l| = 2 sum_j (2 j - m - 1) x_(j) for sorted draws.
    spread = 2.0 * np.sum((2.0 * np.arange(1, m + 1) - m - 1.0) * x)
    return float(np.mean(np.abs(x - observed)) - spread / (2.0 * m**2))


def _slate_scores(draws: np.ndarray, observed: float, alpha: float) -> dict[str, float]:
    lower, median, upper = np.quantile(draws, [alpha / 2.0, 0.5, 1.0 - alpha / 2.0])
    log_true, log_low, log_high = np.log1p([observed, lower, upper])
    penalty = (2.0 / alpha) * (
        max(log_low - log_true, 0.0) + max(log_true - log_high, 0.0)
    )
    return {
        "observed": observed,
        "mean": float(np.mean(draws)),
        "median": float(median),
        "lower": float(lower),
        "upper": float(upper),
        "covered": float(lower <= observed <= upper),
        "below": float(observed < lower),
        "above": float(observed > upper),
        "width_log": float(log_high - log_low),
        "interval_score_log": float(log_high - log_low + penalty),
        "crps_log": sample_crps(np.log1p(draws), float(log_true)),
        "pit": float(np.mean(draws < observed) + 0.5 * np.mean(draws == observed)),
        "log_ratio": float(log_true - np.log1p(median)),
    }


@dataclass(frozen=True)
class SlateEvaluation:
    """Scores of slate forecasts with and without the year effect.

    Attributes
    ----------
    per_slate : pandas.DataFrame
        One row per method and slate, with the columns of
        :data:`SLATE_COLUMNS`; totals are in millions of units.
    year_effects : pandas.DataFrame
        One row per fold with the columns of :data:`YEAR_EFFECT_COLUMNS`:
        the number of years with residuals, the first of them and the
        estimated variance and standard deviation of the year effect.
    alpha : float
        Nominal miscoverage of the slate intervals.
    n_draws : int
        Number of Monte Carlo draws of each forecast.
    folds : pandas.DataFrame
        Year ranges and sizes of the outer folds, as returned by
        :func:`vgsales.data.splits.describe_folds`.
    """

    per_slate: pd.DataFrame
    year_effects: pd.DataFrame
    alpha: float
    n_draws: int
    folds: pd.DataFrame

    def summary(self, confidence: float = 0.95) -> pd.DataFrame:
        """Aggregate the slate scores of each method.

        Parameters
        ----------
        confidence : float, default 0.95
            Level of the Wilson interval of the coverage.

        Returns
        -------
        pandas.DataFrame
            Indexed by method in the order of :data:`SLATE_METHODS`, with
            the columns of :data:`SUMMARY_COLUMNS`. Scores are means over
            slates.
        """
        grouped = self.per_slate.groupby("method", sort=False)
        table = pd.DataFrame(
            {
                "n_slates": grouped.size(),
                "covered": grouped["covered"].sum().astype(int),
                "coverage": grouped["covered"].mean(),
                "below": grouped["below"].mean(),
                "above": grouped["above"].mean(),
                "width_log": grouped["width_log"].mean(),
                "interval_score_log": grouped["interval_score_log"].mean(),
                "crps_log": grouped["crps_log"].mean(),
                "mean_pit": grouped["pit"].mean(),
                "mean_log_ratio": grouped["log_ratio"].mean(),
            }
        )
        low, high = wilson_interval(table["covered"], table["n_slates"], confidence)
        table["coverage_low"], table["coverage_high"] = low, high
        table.index.name = "method"
        return table.loc[list(SLATE_METHODS), list(SUMMARY_COLUMNS)]

    def paired_tests(self) -> pd.DataFrame:
        """Signed-rank tests of the per-slate score differences.

        Returns
        -------
        pandas.DataFrame
            Indexed by score (``interval_score_log``, ``crps_log``), with the
            mean difference ``year_effect`` minus ``independent`` over
            slates, the number of slates on which the year effect scores
            lower, and the statistic, p-value and smallest attainable
            p-value of the two-sided test.
        """
        wide = self.per_slate.pivot_table(
            index=[FOLD_COLUMN, RELEASE_YEAR], columns="method", values=list(_SCORES)
        )
        rows = {}
        for score in _SCORES:
            difference = wide[score][YEAR_EFFECT] - wide[score][INDEPENDENT]
            test = signed_rank_test(difference.to_numpy())
            rows[score] = {
                "mean_diff": float(difference.mean()),
                "n_better": int((difference < 0).sum()),
                "n_slates": int(difference.size),
                "statistic": test.statistic,
                "p_value": test.p_value,
                "p_min": test.p_min,
            }
        table = pd.DataFrame.from_dict(rows, orient="index")
        table.index.name = "score"
        return table


def _fold_year_effect(
    point_estimator: BaseEstimator,
    X: pd.DataFrame,
    target: np.ndarray,
    fold: Fold,
    k: int,
    *,
    year_effect_years: int,
    min_train_years: int,
    gap_years: int,
    group_column: str | None,
) -> YearEffect:
    try:
        return fit_year_effect(
            point_estimator,
            X.iloc[fold.train_idx],
            target[fold.train_idx],
            n_years=year_effect_years,
            min_train_years=min_train_years,
            gap_years=gap_years,
            group_column=group_column,
        )
    except ValueError as error:
        raise ValueError(
            f"fold {k} ({fold.val_years[0]}-{fold.val_years[1]}): the year effect "
            f"of the training years cannot be estimated: {error}"
        ) from error


def evaluate_slates(
    estimator: BaseEstimator,
    point_estimator: BaseEstimator,
    X: pd.DataFrame,
    y: ArrayLike,
    cv: ExpandingWindowSplit | Sequence[Fold],
    *,
    alpha: float,
    year_effect_years: int,
    min_train_years: int,
    gap_years: int = 0,
    group_column: str | None = None,
    n_draws: int = 10_000,
    seed: int | None = None,
) -> SlateEvaluation:
    """Forecast the total sales of each validation year with and without a year effect.

    Parameters
    ----------
    estimator : estimator
        Unfitted model with a Gaussian predictive distribution, such as
        :class:`vgsales.models.gaussian.GaussianRegressor`; it is cloned and
        fitted on the ``log1p`` scale for every fold.
    point_estimator : estimator
        Unfitted point regressor whose out-of-sample residuals give the
        year effect, normally the point model of ``estimator``.
    X : pandas.DataFrame
        Pre-release feature frame with the ``release_year`` column.
    y : array-like of float
        Observed sales on the original scale.
    cv : ExpandingWindowSplit or sequence of Fold
        Outer folds; the releases of each year of a validation block form
        one slate.
    alpha : float
        Nominal miscoverage of the slate intervals.
    year_effect_years : int
        Latest training years of each fold with out-of-sample residuals.
    min_train_years : int
        Minimum number of distinct years before the first of them.
    gap_years : int, default 0
        Calendar years left out between training and prediction in the
        inner folds.
    group_column : str, optional
        Column of ``X`` holding the title groups, for purging in the inner
        folds.
    n_draws : int, default 10000
        Monte Carlo draws of each forecast.
    seed : int, optional
        Seed of the draws; the two forecasts of a slate share their draws.

    Returns
    -------
    SlateEvaluation
        Scores of every slate and the year effect of every fold.

    Raises
    ------
    ValueError
        If ``alpha`` is invalid, the folds overlap or a training window is
        too short for the inner folds.
    TypeError
        If the estimator gives no predictive distribution.
    """
    if not isinstance(X, pd.DataFrame) or RELEASE_YEAR not in X.columns:
        raise ValueError(f"X must be a DataFrame with a '{RELEASE_YEAR}' column")
    alpha = check_alpha(alpha)
    target = check_target(y, len(X))
    folds = resolve_folds(cv, X)
    rng = np.random.default_rng(seed)
    rows, effects = [], []
    for k, fold in enumerate(folds):
        model, _ = fit_fold_model(estimator, X, target, fold, "log1p")
        effect = _fold_year_effect(
            point_estimator,
            X,
            target,
            fold,
            k,
            year_effect_years=year_effect_years,
            min_train_years=min_train_years,
            gap_years=gap_years,
            group_column=group_column,
        )
        effects.append(
            {
                FOLD_COLUMN: k,
                "n_years": effect.n_years,
                "first_year": int(effect.per_year.index.min()),
                "variance": effect.variance,
                "std": effect.std,
            }
        )
        X_val, y_val = X.iloc[fold.val_idx], target[fold.val_idx]
        years = X_val[RELEASE_YEAR].to_numpy()
        for year in np.unique(years):
            members = years == year
            slate_seed = int(rng.integers(2**32))
            for method, tau in ((INDEPENDENT, 0.0), (YEAR_EFFECT, effect.std)):
                forecast = forecast_slate(
                    model,
                    X_val[members],
                    year_std=tau,
                    n_draws=n_draws,
                    seed=slate_seed,
                )
                scores = _slate_scores(
                    forecast.draws, float(y_val[members].sum()), alpha
                )
                rows.append(
                    {
                        "method": method,
                        FOLD_COLUMN: k,
                        RELEASE_YEAR: int(year),
                        "n_releases": int(members.sum()),
                        "year_std": tau,
                        **scores,
                    }
                )
    per_slate = pd.DataFrame(rows).loc[:, list(SLATE_COLUMNS)]
    year_effects = pd.DataFrame(effects).loc[:, list(YEAR_EFFECT_COLUMNS)]
    return SlateEvaluation(
        per_slate=per_slate,
        year_effects=year_effects,
        alpha=alpha,
        n_draws=n_draws,
        folds=describe_folds(folds),
    )
