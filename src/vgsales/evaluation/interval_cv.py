r"""Cross-validation of prediction intervals over release-year folds.

The runner mirrors :func:`vgsales.evaluation.cv.cross_validate`. For each
fold :math:`k`, a clone of the interval model is wrapped with the target
transform, fitted on the training rows and asked for the point prediction
and the central :math:`(1 - \alpha)` interval :math:`[l_i, u_i]` of every
validation row, on the original scale. Calibration steps of conformal
methods therefore use the training rows of the fold only.

Each fold is scored with :func:`vgsales.evaluation.intervals.interval_metrics`
and with the point metrics of the prediction. As for point forecasts, the
fold mean and the sample standard deviation across folds weight every
validation block equally, and the pooled value, computed once on all
out-of-fold intervals, weights every row equally. Pooled coverage is the
quantity the nominal level :math:`1 - \alpha` refers to under
exchangeability; the per-fold values show how it varies from one block of
release years to the next.

Every method also defines three quantiles of the sales of a row: the
bounds :math:`l_i` and :math:`u_i` at the levels :math:`\alpha / 2` and
:math:`1 - \alpha / 2`, and the point prediction :math:`\hat y_i`, taken
as the median. For quantile regression it is the estimated median; for the
conformal methods it is the back-transformed prediction of a model fitted
with squared error on the modelling scale, which is the median when the
residuals are symmetric there. The three quantiles are scored by the
approximation :math:`\mathrm{CRPS}_3` of the continuous ranked probability
score of :mod:`vgsales.evaluation.probabilistic` (``crps3_log`` on the
``log1p`` scale, ``crps3`` in millions of units). It equals the weighted
interval score of Bracher et al. (2021) with one interval,

.. math::

    \mathrm{CRPS}_3 = \frac{2}{3} \left( \frac{1}{2} |y - \hat y|
        + \frac{\alpha}{2} S_\alpha(l, u; y) \right),

so it adds the absolute error of the median to the interval score. The
pooled out-of-fold rows also give the PIT histogram of the three quantiles
(:meth:`IntervalCVResult.pit_histogram`): the shares of observations below
:math:`l_i`, between :math:`l_i` and :math:`\hat y_i`, between
:math:`\hat y_i` and :math:`u_i`, and above :math:`u_i`, against the shares
:math:`\alpha / 2`, :math:`(1 - \alpha) / 2`, :math:`(1 - \alpha) / 2` and
:math:`\alpha / 2` expected under calibration, with a chi-square test.
The two middle bins separate a biased median from a miscalibrated width.

Models that also give a full predictive distribution of
:math:`z = \log(1 + y)`, through ``predict_distribution(X)`` returning the
mean and standard deviation of a Gaussian
(:class:`vgsales.models.gaussian.GaussianRegressor`), are scored by the
closed-form CRPS of that distribution on the ``log1p`` scale
(``crps_log``). Unlike :math:`\mathrm{CRPS}_3`, it is the score of the
whole distribution, so it is comparable between such methods but not with
the three-quantile values of the others. The pooled rows give its
continuous PIT :math:`u_i = \Phi((z_i - \hat\mu_i) / \hat\sigma_i)`,
summarized by a histogram on equal bins and tested for uniformity with the
one-sample Kolmogorov-Smirnov test
(:meth:`IntervalCVResult.distribution_pit_histogram`). The distribution is
only scored when the model is fitted on the ``log1p`` scale.

Interval models that expose ``interval_diagnostics(X)``, such as
:class:`vgsales.models.weighted_conformal.WeightedConformalRegressor`, are
asked for it with the validation rows of each fold as the forecast batch.
The returned values are added to the per-fold table as diagnostic columns;
they are not metrics and are not aggregated by
:meth:`IntervalCVResult.summary`.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor

from vgsales.data.splits import ExpandingWindowSplit, Fold, describe_folds
from vgsales.evaluation.cv import (
    AGGREGATE_ROWS,
    FOLD_COLUMN,
    check_same_folds,
    check_target,
    fit_fold_model,
    resolve_folds,
)
from vgsales.evaluation.intervals import INTERVAL_METRICS, interval_metrics
from vgsales.evaluation.metrics import regression_metrics
from vgsales.evaluation.probabilistic import (
    chi_square_uniformity,
    gaussian_crps,
    gaussian_pit,
    ks_uniformity,
    pit_histogram,
    quantile_crps_metrics,
    quantile_pit_histogram,
)
from vgsales.models.quantile import interval_levels, predict_sales_interval

POINT_METRICS: Final = ("rmsle", "mae_log")
CRPS_METRICS: Final = ("crps3_log", "crps3")
DISTRIBUTION_METRICS: Final = ("crps_log",)
DISTRIBUTION_COLUMNS: Final = ("mean_log", "std_log")
PIT_BINS: Final = 10
PRIMARY_INTERVAL_METRIC: Final = "interval_score_log"
PREDICTION_COLUMNS: Final = (FOLD_COLUMN, "y_true", "y_pred", "lower", "upper")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IntervalCVResult:
    """Per-fold interval scores and out-of-fold intervals of one model.

    Attributes
    ----------
    per_fold : pandas.DataFrame
        One row per fold: the columns of
        :func:`vgsales.data.splits.describe_folds`, ``fit_seconds``, the
        interval metrics and the point metrics.
    predictions : pandas.DataFrame
        Out-of-fold predictions indexed by the index labels of ``X``, with
        the columns of :data:`PREDICTION_COLUMNS` on the original scale and,
        for a model with a predictive distribution, its mean and standard
        deviation on the ``log1p`` scale (:data:`DISTRIBUTION_COLUMNS`).
    alpha : float
        Nominal miscoverage of the intervals.
    metrics : tuple of str
        Names of the metric columns, interval metrics first.
    diagnostics : tuple of str
        Names of the diagnostic columns of ``per_fold`` reported by the
        interval model, empty when it reports none.
    """

    per_fold: pd.DataFrame
    predictions: pd.DataFrame
    alpha: float
    metrics: tuple[str, ...]
    diagnostics: tuple[str, ...] = ()

    @property
    def point_metrics(self) -> tuple[str, ...]:
        """Names of the point metric columns."""
        distributional = (*INTERVAL_METRICS, *CRPS_METRICS, *DISTRIBUTION_METRICS)
        return tuple(m for m in self.metrics if m not in distributional)

    @property
    def has_distribution(self) -> bool:
        """Whether the predictions hold a Gaussian predictive distribution."""
        return set(DISTRIBUTION_COLUMNS) <= set(self.predictions.columns)

    def distribution_pit(self) -> np.ndarray:
        """Continuous PIT values of the pooled out-of-fold rows.

        Raises
        ------
        ValueError
            If the model gave no predictive distribution.
        """
        if not self.has_distribution:
            raise ValueError("the results hold no predictive distribution")
        frame = self.predictions
        return gaussian_pit(
            np.log1p(frame["y_true"].to_numpy(dtype=np.float64)),
            frame["mean_log"],
            frame["std_log"],
        )

    def distribution_pit_histogram(self, n_bins: int = PIT_BINS) -> pd.DataFrame:
        """Histogram of :meth:`distribution_pit` on ``n_bins`` equal bins."""
        return pit_histogram(self.distribution_pit(), n_bins)

    def distribution_pit_test(self) -> dict[str, float]:
        """Kolmogorov-Smirnov test of :meth:`distribution_pit` for uniformity."""
        return ks_uniformity(self.distribution_pit())

    def pooled(self) -> dict[str, float]:
        """Metrics of all out-of-fold intervals and predictions together."""
        frame = self.predictions
        scores = interval_metrics(
            frame["y_true"], frame["lower"], frame["upper"], self.alpha
        )
        if set(CRPS_METRICS) <= set(self.metrics):
            scores.update(
                crps3_metrics(
                    frame["y_true"],
                    frame["y_pred"],
                    frame["lower"],
                    frame["upper"],
                    self.alpha,
                )
            )
        if set(DISTRIBUTION_METRICS) <= set(self.metrics):
            z_true = np.log1p(frame["y_true"].to_numpy(dtype=np.float64))
            scores["crps_log"] = gaussian_crps(
                z_true, frame["mean_log"], frame["std_log"]
            )
        if self.point_metrics:
            scores.update(
                regression_metrics(frame["y_true"], frame["y_pred"], self.point_metrics)
            )
        return scores

    def summary(self) -> pd.DataFrame:
        """Aggregate the per-fold scores.

        Returns
        -------
        pandas.DataFrame
            Rows ``mean``, ``std`` (``NaN`` for a single fold), ``min``,
            ``max`` and ``pooled``; one column per metric.
        """
        scores = self.per_fold.loc[:, list(self.metrics)]
        table = pd.DataFrame(
            {
                "mean": scores.mean(),
                "std": scores.std(ddof=1),
                "min": scores.min(),
                "max": scores.max(),
                "pooled": pd.Series(self.pooled()),
            }
        ).T
        return table.loc[list(AGGREGATE_ROWS), list(self.metrics)]

    def pit_histogram(self) -> pd.DataFrame:
        """PIT histogram of the pooled out-of-fold quantiles.

        Returns
        -------
        pandas.DataFrame
            Four bins bounded by the levels :math:`\\alpha / 2`, 1/2 and
            :math:`1 - \\alpha / 2`, with the columns of
            :data:`vgsales.evaluation.probabilistic.HISTOGRAM_COLUMNS`.
        """
        frame = self.predictions
        quantiles = np.column_stack([frame["lower"], frame["y_pred"], frame["upper"]])
        return quantile_pit_histogram(
            frame["y_true"], quantiles, interval_levels(self.alpha)
        )

    def pit_test(self) -> dict[str, float]:
        """Chi-square test of the PIT histogram against its expected shares."""
        return chi_square_uniformity(self.pit_histogram())


def crps3_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    alpha: float,
) -> dict[str, float]:
    """Three-quantile CRPS of a median and a central interval on both scales.

    Parameters
    ----------
    y_true : array-like of float
        Observed sales on the original scale.
    y_pred : array-like of float
        Point predictions, taken as the median, on the original scale.
    lower, upper : array-like of float
        Bounds of the central ``1 - alpha`` intervals on the original scale.
    alpha : float
        Nominal miscoverage in (0, 1).

    Returns
    -------
    dict of str to float
        Values of :data:`CRPS_METRICS`, in that order.
    """
    quantiles = np.column_stack(
        [np.asarray(v, dtype=np.float64) for v in (lower, y_pred, upper)]
    )
    scores = quantile_crps_metrics(y_true, quantiles, interval_levels(alpha))
    return dict(zip(CRPS_METRICS, scores.values(), strict=True))


def check_alpha(alpha: float) -> float:
    """Return ``alpha`` as a float in (0, 1).

    Raises
    ------
    ValueError
        If ``alpha`` lies outside (0, 1).
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha}")
    return float(alpha)


def check_interval_model(estimator: BaseEstimator, alpha: float) -> None:
    """Check that ``estimator`` predicts intervals at the nominal level ``alpha``.

    Raises
    ------
    TypeError
        If the estimator has no ``predict_interval`` method.
    ValueError
        If the estimator's own ``alpha`` differs from ``alpha``.
    """
    if not hasattr(estimator, "predict_interval"):
        raise TypeError(f"{type(estimator).__name__} does not predict intervals")
    own = estimator.get_params(deep=False).get("alpha")
    if own is not None and not math.isclose(float(own), alpha):
        raise ValueError(
            f"{type(estimator).__name__} has alpha={own}, but the intervals are "
            f"scored at alpha={alpha}"
        )


def fold_diagnostics(model: BaseEstimator, X: pd.DataFrame) -> dict[str, float]:
    """Return the interval diagnostics of a fitted model for the batch ``X``.

    Parameters
    ----------
    model : estimator
        Fitted interval model, bare or wrapped by
        :func:`vgsales.models.target.with_target_transform`.
    X : pandas.DataFrame
        Forecast batch.

    Returns
    -------
    dict of str to float
        The output of the inner model's ``interval_diagnostics``, or an
        empty dict when it has no such method.
    """
    inner = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    method = getattr(inner, "interval_diagnostics", None)
    if method is None:
        return {}
    return {name: float(value) for name, value in method(X).items()}


def predict_log_distribution(
    model: BaseEstimator, X: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the predictive distribution of a fitted model for ``X``, if any.

    Parameters
    ----------
    model : estimator
        Fitted interval model, bare or wrapped by
        :func:`vgsales.models.target.with_target_transform`.
    X : pandas.DataFrame
        Forecast rows.

    Returns
    -------
    tuple of numpy.ndarray or None
        Mean and standard deviation of the Gaussian predictive distribution
        on the modelling scale, or None when the inner model has no
        ``predict_distribution`` method.
    """
    inner = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    method = getattr(inner, "predict_distribution", None)
    if method is None:
        return None
    mean, std = method(X)
    return np.asarray(mean, dtype=np.float64), np.asarray(std, dtype=np.float64)


def _score_fold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
    point_metrics: tuple[str, ...],
) -> dict[str, float]:
    scores = interval_metrics(y_true, lower, upper, alpha)
    scores.update(crps3_metrics(y_true, y_pred, lower, upper, alpha))
    if point_metrics:
        scores.update(regression_metrics(y_true, y_pred, point_metrics))
    return scores


def cross_validate_intervals(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: ArrayLike,
    cv: ExpandingWindowSplit | Sequence[Fold],
    *,
    alpha: float,
    groups: ArrayLike | None = None,
    target_transform: str = "log1p",
    point_metrics: tuple[str, ...] = POINT_METRICS,
) -> IntervalCVResult:
    """Evaluate the prediction intervals of a model on release-year folds.

    Parameters
    ----------
    estimator : estimator
        Unfitted interval model with ``predict_interval``, for example
        :class:`vgsales.models.quantile.QuantileIntervalRegressor`. It is
        cloned for every fold.
    X : pandas.DataFrame
        Pre-release feature frame.
    y : array-like of float
        Observed sales on the original scale, aligned by position with ``X``.
    cv : ExpandingWindowSplit or sequence of Fold
        Splitter, or precomputed folds with positional indices into ``X``.
    alpha : float
        Nominal miscoverage of the intervals, used by the interval score. It
        must match the estimator's ``alpha`` parameter when it has one.
    groups : array-like, optional
        Group labels passed to the splitter for purging.
    target_transform : {"log1p", "identity"}, default "log1p"
        Scale on which the estimator is fitted.
    point_metrics : tuple of str, optional
        Point metrics of the prediction, from
        :data:`vgsales.evaluation.metrics.METRIC_NAMES`.

    Returns
    -------
    IntervalCVResult
        Per-fold scores and out-of-fold intervals.

    Raises
    ------
    TypeError
        If ``X`` is not a DataFrame, ``cv`` has the wrong type or the
        estimator does not predict intervals.
    ValueError
        If ``alpha`` is invalid or differs from the estimator's, ``y`` is
        not aligned with ``X`` or the validation blocks overlap.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")
    alpha = check_alpha(alpha)
    check_interval_model(estimator, alpha)
    target = check_target(y, len(X))
    folds = resolve_folds(cv, X, groups)
    point_metrics = tuple(point_metrics)

    rows, predictions, diagnostics = [], [], {}
    distributional = False
    for k, fold in enumerate(folds):
        model, elapsed = fit_fold_model(estimator, X, target, fold, target_transform)
        X_val = X.iloc[fold.val_idx]
        y_true = target[fold.val_idx]
        y_pred = np.asarray(model.predict(X_val), dtype=np.float64)
        lower, upper = predict_sales_interval(model, X_val)
        scores = _score_fold(y_true, y_pred, lower, upper, alpha, point_metrics)
        columns = {"y_true": y_true, "y_pred": y_pred, "lower": lower, "upper": upper}
        distribution = None
        if target_transform == "log1p":
            distribution = predict_log_distribution(model, X_val)
        if distribution is not None:
            distributional = True
            mean, std = distribution
            scores["crps_log"] = gaussian_crps(np.log1p(y_true), mean, std)
            columns.update(zip(DISTRIBUTION_COLUMNS, distribution, strict=True))
        extra = fold_diagnostics(model, X_val)
        diagnostics.update(dict.fromkeys(extra))
        rows.append({"fit_seconds": elapsed, **scores, **extra})
        predictions.append(
            pd.DataFrame({FOLD_COLUMN: k, **columns}, index=X.index[fold.val_idx])
        )

    per_fold = pd.concat([describe_folds(folds), pd.DataFrame(rows)], axis=1)
    extra_metrics = DISTRIBUTION_METRICS if distributional else ()
    return IntervalCVResult(
        per_fold=per_fold,
        predictions=pd.concat(predictions),
        alpha=alpha,
        metrics=(*INTERVAL_METRICS, *CRPS_METRICS, *extra_metrics, *point_metrics),
        diagnostics=tuple(diagnostics),
    )


def compare_intervals(
    estimators: Mapping[str, BaseEstimator],
    X: pd.DataFrame,
    y: ArrayLike,
    cv: ExpandingWindowSplit | Sequence[Fold],
    *,
    alpha: float,
    groups: ArrayLike | None = None,
    target_transform: str = "log1p",
    point_metrics: tuple[str, ...] = POINT_METRICS,
) -> dict[str, IntervalCVResult]:
    """Cross-validate several interval models on one set of folds.

    Parameters
    ----------
    estimators : mapping of str to estimator
        Unfitted interval models keyed by method name.
    X, y, cv, alpha, groups, target_transform, point_metrics
        As in :func:`cross_validate_intervals`.

    Returns
    -------
    dict of str to IntervalCVResult
        Results in the order of ``estimators``.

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
        logger.info("cross-validating the intervals of %s", name)
        results[name] = cross_validate_intervals(
            estimator,
            X,
            y,
            folds,
            alpha=alpha,
            target_transform=target_transform,
            point_metrics=point_metrics,
        )
    return results


def interval_comparison_table(results: Mapping[str, IntervalCVResult]) -> pd.DataFrame:
    """Tabulate fold mean, fold standard deviation and pooled interval scores.

    Parameters
    ----------
    results : mapping of str to IntervalCVResult
        Results keyed by method name, computed on the same folds at the same
        nominal level.

    Returns
    -------
    pandas.DataFrame
        One row per method with columns ``<metric>_mean``, ``<metric>_std``
        and ``<metric>_pooled``, sorted by the pooled interval score on the
        ``log1p`` scale.

    Raises
    ------
    ValueError
        If the results differ in their folds or nominal level.
    """
    check_same_folds(results)
    levels = {result.alpha for result in results.values()}
    if len(levels) > 1:
        raise ValueError(f"results were scored at different levels: {sorted(levels)}")
    rows = {}
    for name, result in results.items():
        summary = result.summary()
        rows[name] = {
            f"{metric}_{stat}": summary.loc[stat, metric]
            for metric in result.metrics
            for stat in ("mean", "std", "pooled")
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "method"
    return table.sort_values(f"{PRIMARY_INTERVAL_METRIC}_pooled")


def pit_table(results: Mapping[str, IntervalCVResult]) -> pd.DataFrame:
    """Stack the PIT histograms of several methods.

    Parameters
    ----------
    results : mapping of str to IntervalCVResult
        Results keyed by method name.

    Returns
    -------
    pandas.DataFrame
        Columns ``method`` and those of
        :data:`vgsales.evaluation.probabilistic.HISTOGRAM_COLUMNS`, four rows
        per method, followed by the ``statistic``, ``dof`` and ``p_value`` of
        the method's chi-square test.
    """
    frames = []
    for name, result in results.items():
        histogram = result.pit_histogram()
        test = chi_square_uniformity(histogram)
        frame = histogram.assign(**test)
        frame.insert(0, "method", name)
        frames.append(frame)
    if not frames:
        raise ValueError("results must not be empty")
    return pd.concat(frames, ignore_index=True)


def distribution_pit_table(
    results: Mapping[str, IntervalCVResult], n_bins: int = PIT_BINS
) -> pd.DataFrame | None:
    """Stack the continuous PIT histograms of the methods with a distribution.

    Parameters
    ----------
    results : mapping of str to IntervalCVResult
        Results keyed by method name.
    n_bins : int, default 10
        Number of equal-width bins.

    Returns
    -------
    pandas.DataFrame or None
        As for :func:`pit_table`, with ``n_bins`` rows per method and the
        Kolmogorov-Smirnov test in place of the chi-square test, or None
        when no method gives a predictive distribution.
    """
    frames = []
    for name, result in results.items():
        if not result.has_distribution:
            continue
        histogram = result.distribution_pit_histogram(n_bins)
        frame = histogram.assign(**result.distribution_pit_test())
        frame.insert(0, "method", name)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else None
