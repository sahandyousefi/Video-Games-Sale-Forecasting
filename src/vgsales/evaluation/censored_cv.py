r"""Comparison of the treatments of incomplete sales on the folds.

The recorded sales of a release inside the censoring window of the snapshot are
a lower bound of its lifetime sales. In the development years every release has
final sales when the holdout covers the window, so the treatments of incomplete
sales cannot be compared on the folds as they stand. This module censors the
latest training years of each fold artificially. Fold :math:`k` with last
training year :math:`T_k` gets the snapshot :math:`s_k`, the first day of year
:math:`T_k + 1`, and a training release with release date :math:`r_i` is
censored when :math:`r_i > s_k - w`, with :math:`w` the window of
``data.censoring_window_years``, as in :func:`vgsales.data.temporal.flag_censored`.
Its recorded sales are the share

.. math::

    \pi(a_i) = 1 - 2^{-a_i / h}, \qquad a_i = s_k - r_i \text{ in years},

of its final sales :math:`y_i`, a sales rate that decays with half-life
:math:`h`. Releases outside the window keep their final sales, so the window is
taken to cover the period in which sales accumulate; the share at its edge,
:math:`\pi(w)`, shows how well it does. The validation releases keep their final
sales, so every treatment is scored against the outcome it tries to predict.

Each fold is fitted four times with the same censoring-aware estimator, which
reads the flags from the ``censored`` column of the feature frame
(:mod:`vgsales.models.censored`, :mod:`vgsales.models.aft`):

- ``complete``: final sales of every training release. This information is not
  available at a snapshot; it is the reference that the other treatments
  approach.
- ``final``: recorded sales taken as final, the treatment of the models that do
  not read the flags.
- ``dropped``: censored releases left out of the training rows.
- ``censored``: recorded sales as lower bounds of a censored likelihood.

Without censored training rows the estimator reduces to its uncensored
counterpart, so the four fits differ by the treatment only. The comparison adds
the mean error on the ``log1p`` scale, whose sign shows the direction of the
bias of each treatment, to the usual metrics, and compares the treatments with
``final`` fold by fold by signed-rank tests and over title groups by the model
confidence set (:mod:`vgsales.evaluation.model_set`).

The deterministic share is an assumption. Real sales accumulate at different
rates, and the censored likelihood further assumes that the recorded value
carries no information on the final one given the inputs, which a fixed share
violates: the bias of ``censored`` measured here is the one of
:mod:`vgsales.models.censored` under this mechanism.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, clone

from vgsales.data.splits import ExpandingWindowSplit, Fold, describe_folds
from vgsales.data.temporal import CENSORED, flag_censored
from vgsales.evaluation.cv import (
    FOLD_COLUMN,
    CVResult,
    check_target,
    comparison_table,
    resolve_folds,
)
from vgsales.evaluation.metrics import (
    METRIC_NAMES,
    PRIMARY_METRIC,
    ROW_LOSS_METRICS,
    regression_metrics,
)
from vgsales.evaluation.model_set import (
    ModelConfidenceSet,
    model_confidence_set,
    point_losses,
)
from vgsales.evaluation.significance import paired_comparison
from vgsales.models.aft import XGBoostAFTRegressor
from vgsales.models.censored import CensoredRegressor
from vgsales.models.target import with_target_transform

__all__ = [
    "REFERENCE_TREATMENT",
    "TREATMENTS",
    "ArtificialCensoring",
    "CensoringTreatmentComparison",
    "accumulated_share",
    "censor_fold",
    "compare_censoring_treatments",
]

TREATMENTS: Final = ("complete", "final", "dropped", "censored")
REFERENCE_TREATMENT: Final = "final"
_DAYS_PER_YEAR: Final = 365.25


def accumulated_share(age_years: ArrayLike, half_life: float) -> np.ndarray:
    r"""Share :math:`1 - 2^{-a / h}` of lifetime sales recorded after ``a`` years.

    Raises
    ------
    ValueError
        If ``half_life`` is not positive and finite or an age is negative or
        missing.
    """
    if not (math.isfinite(half_life) and half_life > 0):
        raise ValueError("half_life must be positive and finite")
    ages = np.asarray(age_years, dtype=np.float64)
    if not np.isfinite(ages).all() or (ages < 0).any():
        raise ValueError("ages must be finite and non-negative")
    return -np.expm1(-math.log(2.0) * ages / half_life)


@dataclass(frozen=True)
class ArtificialCensoring:
    """Censored training rows of one fold and their recorded sales.

    Attributes
    ----------
    snapshot : pandas.Timestamp
        First day of the year after the last training year.
    flags : numpy.ndarray
        Censoring flag of each training row, in the order of ``train_idx``.
    recorded : numpy.ndarray
        Recorded sales of each training row: the share of the final sales for
        censored rows, the final sales otherwise.
    shares : numpy.ndarray
        Recorded share of each censored row.
    """

    snapshot: pd.Timestamp
    flags: np.ndarray
    recorded: np.ndarray
    shares: np.ndarray


def censor_fold(
    fold: Fold,
    release_dates: pd.Series,
    target: np.ndarray,
    *,
    window_years: int,
    half_life: float,
) -> ArtificialCensoring:
    """Censor the training releases of a fold inside the window of its snapshot.

    Parameters
    ----------
    fold : Fold
        Fold whose training rows are censored.
    release_dates : pandas.Series
        Release date of every row, aligned by position with ``target``.
    target : numpy.ndarray
        Final sales on the original scale.
    window_years : int
        Censoring window :math:`w` in years.
    half_life : float
        Half-life :math:`h` of the sales rate in years.

    Returns
    -------
    ArtificialCensoring
        Snapshot, flags and recorded sales of the training rows.
    """
    snapshot = pd.Timestamp(year=int(fold.train_years[1]) + 1, month=1, day=1)
    dates = release_dates.iloc[fold.train_idx].reset_index(drop=True)
    flags = flag_censored(dates, snapshot, window_years).to_numpy(dtype=bool)
    ages = (snapshot - dates[flags]).dt.days.to_numpy() / _DAYS_PER_YEAR
    shares = accumulated_share(ages, half_life)
    recorded = target[fold.train_idx].copy()
    recorded[flags] *= shares
    return ArtificialCensoring(
        snapshot=snapshot, flags=flags, recorded=recorded, shares=shares
    )


def _training_data(
    treatment: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    censoring: ArtificialCensoring,
) -> tuple[pd.DataFrame, np.ndarray]:
    X_train = X_train.copy()
    flags = censoring.flags
    if treatment == "complete":
        X_train[CENSORED] = False
        return X_train, y_train
    if treatment == "dropped":
        kept = X_train.loc[~flags].copy()
        kept[CENSORED] = False
        return kept, y_train[~flags]
    X_train[CENSORED] = flags if treatment == "censored" else False
    return X_train, censoring.recorded


@dataclass(frozen=True)
class CensoringTreatmentComparison:
    """Cross-validated scores of the treatments of incomplete sales.

    Attributes
    ----------
    results : dict of str to CVResult
        Result of every treatment of :data:`TREATMENTS` on the same folds.
    censoring : pandas.DataFrame
        One row per fold with the snapshot, the number of training rows, of
        censored rows and of rows fitted when they are dropped, and the mean
        and smallest recorded share of the censored rows.
    model_set : ModelConfidenceSet
        Model confidence set of the treatments by the row losses of ``metric``.
    window_years : int
        Censoring window in years.
    half_life : float
        Half-life of the sales rate in years.
    metric : str
        Metric of the paired tests and of the model confidence set.
    """

    results: dict[str, CVResult]
    censoring: pd.DataFrame
    model_set: ModelConfidenceSet
    window_years: int
    half_life: float
    metric: str

    @property
    def edge_share(self) -> float:
        r"""Recorded share at the edge of the window, :math:`\pi(w)`."""
        return float(accumulated_share(self.window_years, self.half_life))

    def summary(self) -> pd.DataFrame:
        r"""Fold mean, fold standard deviation and pooled scores of each treatment.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``treatment`` in the order of :data:`TREATMENTS`, with
            the columns of :func:`vgsales.evaluation.cv.comparison_table`,
            ``mean_error_log``, the pooled mean of
            :math:`\log(1 + \hat y) - \log(1 + y)`, and ``in_set``.
        """
        table = comparison_table(self.results).reindex(list(self.results))
        table.index.name = "treatment"
        errors = {}
        for name, result in self.results.items():
            predictions = result.predictions
            pred = np.log1p(np.clip(predictions["y_pred"].to_numpy(), 0.0, None))
            errors[name] = float(np.mean(pred - np.log1p(predictions["y_true"])))
        table["mean_error_log"] = pd.Series(errors)
        table["in_set"] = [name in self.model_set.members for name in table.index]
        return table

    def paired_tests(self) -> pd.DataFrame:
        """Signed-rank tests of every treatment against ``final``.

        Returns
        -------
        pandas.DataFrame
            Output of :func:`vgsales.evaluation.significance.paired_comparison`
            with ``final`` as the reference, indexed by ``treatment``.
        """
        table = paired_comparison(self.results, self.metric, REFERENCE_TREATMENT)
        table.index.name = "treatment"
        return table


def _check_estimator(estimator: BaseEstimator) -> None:
    if not isinstance(estimator, CensoredRegressor | XGBoostAFTRegressor):
        raise TypeError(
            "the estimator must read the censoring flags, such as the models "
            "tobit and xgboost_aft"
        )


def _check_dates(release_dates: ArrayLike, n: int) -> pd.Series:
    dates = pd.Series(pd.to_datetime(np.asarray(release_dates)))
    if len(dates) != n:
        raise ValueError(f"release_dates must hold {n} values")
    if dates.isna().any():
        raise ValueError("release_dates must not contain missing values")
    return dates


def compare_censoring_treatments(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: ArrayLike,
    cv: ExpandingWindowSplit | Sequence[Fold],
    *,
    release_dates: ArrayLike,
    groups: ArrayLike,
    window_years: int,
    half_life: float,
    target_transform: str = "log1p",
    metrics: tuple[str, ...] = METRIC_NAMES,
    metric: str = PRIMARY_METRIC,
    set_alpha: float = 0.1,
    n_resamples: int = 2000,
    seed: int | None = 0,
) -> CensoringTreatmentComparison:
    """Cross-validate the treatments of artificially censored training years.

    Parameters
    ----------
    estimator : estimator
        Unfitted model that reads the ``censored`` column, built by
        :func:`vgsales.models.censored.make_censored`.
    X : pandas.DataFrame
        Feature frame of releases with final sales.
    y : array-like of float
        Final sales on the original scale, aligned by position with ``X``.
    cv : ExpandingWindowSplit or sequence of Fold
        Splitter or precomputed folds.
    release_dates : array-like of datetime
        Release date of every row, aligned by position with ``X``.
    groups : array-like
        Title group of every row, used for purging by the splitter and
        resampled together by the model confidence set.
    window_years : int
        Censoring window :math:`w` in years, at least one.
    half_life : float
        Half-life :math:`h` of the sales rate in years.
    target_transform : {"log1p", "identity"}, default "log1p"
        Scale on which the estimator is fitted.
    metrics : tuple of str, optional
        Metrics computed on every fold.
    metric : str, default "rmsle"
        Metric of :data:`vgsales.evaluation.metrics.ROW_LOSS_METRICS` for the
        paired tests and the model confidence set; it must be in ``metrics``.
    set_alpha : float, default 0.1
        One minus the confidence level of the model confidence set.
    n_resamples : int, default 2000
        Bootstrap replicates of the model confidence set.
    seed : int or None, default 0
        Seed of the bootstrap.

    Returns
    -------
    CensoringTreatmentComparison
        Results, censoring by fold, model confidence set and tests.

    Raises
    ------
    TypeError
        If ``X`` is not a DataFrame or the estimator does not read the flags.
    ValueError
        If a row of ``X`` is censored, the inputs are not aligned, the window
        is shorter than one year, ``metric`` is not a row loss computed in
        ``metrics``, or a fold has no censored or no uncensored training row.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")
    _check_estimator(estimator)
    if CENSORED in X.columns and X[CENSORED].astype(bool).any():
        raise ValueError("the comparison needs final sales; X has censored rows")
    if isinstance(window_years, bool) or not isinstance(window_years, int):
        raise TypeError("window_years must be an integer")
    if window_years < 1:
        raise ValueError("window_years must be at least 1")
    if metric not in ROW_LOSS_METRICS or metric not in metrics:
        raise ValueError(f"metric must be one of {ROW_LOSS_METRICS} and in metrics")
    accumulated_share(0.0, half_life)
    target = check_target(y, len(X))
    dates = _check_dates(release_dates, len(X))
    labels = pd.Series(np.asarray(groups, dtype=object), index=X.index)
    splitter = isinstance(cv, ExpandingWindowSplit)
    folds = resolve_folds(cv, X, labels.to_numpy() if splitter else None)

    rows: dict[str, list[dict[str, float]]] = {name: [] for name in TREATMENTS}
    predictions: dict[str, list[pd.DataFrame]] = {name: [] for name in TREATMENTS}
    censoring_rows = []
    for k, fold in enumerate(folds):
        censoring = censor_fold(
            fold, dates, target, window_years=window_years, half_life=half_life
        )
        n_censored = int(censoring.flags.sum())
        if n_censored == 0 or n_censored == fold.train_idx.size:
            raise ValueError(f"fold {k} needs censored and uncensored training rows")
        censoring_rows.append(
            {
                "fold": k,
                "snapshot": censoring.snapshot.date().isoformat(),
                "n_train": int(fold.train_idx.size),
                "n_censored": n_censored,
                "n_dropped_fit": int(fold.train_idx.size) - n_censored,
                "mean_share": float(censoring.shares.mean()),
                "min_share": float(censoring.shares.min()),
            }
        )
        X_train, y_train = X.iloc[fold.train_idx], target[fold.train_idx]
        X_val, y_val = X.iloc[fold.val_idx], target[fold.val_idx]
        for name in TREATMENTS:
            X_fit, y_fit = _training_data(name, X_train, y_train, censoring)
            model = with_target_transform(clone(estimator), target_transform)
            model.fit(X_fit, y_fit)
            y_pred = np.asarray(model.predict(X_val), dtype=np.float64)
            rows[name].append(regression_metrics(y_val, y_pred, metrics))
            predictions[name].append(
                pd.DataFrame(
                    {FOLD_COLUMN: k, "y_true": y_val, "y_pred": y_pred},
                    index=X_val.index,
                )
            )

    described = describe_folds(folds)
    results = {
        name: CVResult(
            per_fold=pd.concat([described, pd.DataFrame(rows[name])], axis=1),
            predictions=pd.concat(predictions[name]),
            metrics=tuple(metrics),
        )
        for name in TREATMENTS
    }
    losses = point_losses(results, metric)
    model_set = model_confidence_set(
        losses,
        labels.loc[losses.index],
        alpha=set_alpha,
        n_resamples=n_resamples,
        seed=seed,
        metric=metric,
    )
    return CensoringTreatmentComparison(
        results=results,
        censoring=pd.DataFrame(censoring_rows),
        model_set=model_set,
        window_years=window_years,
        half_life=float(half_life),
        metric=metric,
    )
