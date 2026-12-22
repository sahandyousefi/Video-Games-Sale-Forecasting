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
location :math:`\hat\mu_i` and scale :math:`\hat\sigma_i` of a Gaussian
(:class:`vgsales.models.gaussian.GaussianRegressor`) or of a Student-t with
the degrees of freedom :math:`\hat\nu` in ``df_``
(:class:`vgsales.models.student_t.StudentTRegressor`), are scored by the
closed-form CRPS of that distribution on the ``log1p`` scale
(``crps_log``). Unlike :math:`\mathrm{CRPS}_3`, it is the score of the
whole distribution, so it is comparable between such methods but not with
the three-quantile values of the others. The degrees of freedom are
estimated in every fold, so pooled scores use the value of each row's fold.
The pooled rows give its continuous PIT
:math:`u_i = F_{\hat\nu}((z_i - \hat\mu_i) / \hat\sigma_i)`, with
:math:`F_\infty = \Phi` for the Gaussian,
summarized by a histogram on equal bins and tested for uniformity with the
one-sample Kolmogorov-Smirnov test
(:meth:`IntervalCVResult.distribution_pit_histogram`). The distribution is
only scored when the model is fitted on the ``log1p`` scale. Models without
a parametric distribution whose PIT is nevertheless continuous, such as the
conformal predictive distribution
(:class:`vgsales.models.conformal_distribution.ConformalDistributionRegressor`)
with its randomized PIT, return it through ``predict_pit(X, z)``; it is
stored in the ``pit`` column of the predictions and summarized and tested in
the same way.

Quantile grid models (:class:`vgsales.models.quantile.QuantileGridRegressor`)
give the quantiles :math:`q_{ik}` at the levels :math:`\tau_k = k / (K + 1)`
and are scored by :math:`\mathrm{CRPS}_K` on that grid, on the ``log1p``
scale and in millions of units (``crps_grid_log``, ``crps_grid``). Gaussian
and Student-t distributions are scored on the same grid through their
quantiles :math:`\hat\mu_i + \hat\sigma_i F_{\hat\nu}^{-1}(\tau_k)`, so
that parametric and quantile distributions are compared on equal terms.
Quantiles below zero sales are raised to zero, as the interval bounds are.
The grid quantiles also give the binned PIT of
:mod:`vgsales.evaluation.probabilistic`, with :math:`K + 1` bins of expected
share :math:`1 / (K + 1)` and the chi-square test
(:meth:`IntervalCVResult.grid_pit_histogram`). The pooled
:math:`\mathrm{CRPS}_K` is the mean of the fold values weighted by the
number of validation rows, which equals the mean over all rows. The same
quantiles give the quantile-weighted scores that emphasize the lower tail, the
centre and the upper tail of the distribution, on both scales
(:data:`WEIGHTED_GRID_METRICS`, tabulated by :func:`weighted_grid_table`).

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
    QUANTILE_EMPHASES,
    chi_square_uniformity,
    ks_uniformity,
    pit_bin_histogram,
    pit_histogram,
    quantile_crps_metrics,
    quantile_grid,
    quantile_pit_bins,
    quantile_pit_histogram,
    quantile_weights,
    standard_quantiles,
    student_t_crps,
    student_t_pit,
)
from vgsales.models.quantile import interval_levels, predict_sales_interval

POINT_METRICS: Final = ("rmsle", "mae_log")
CRPS_METRICS: Final = ("crps3_log", "crps3")
DISTRIBUTION_METRICS: Final = ("crps_log",)
DISTRIBUTION_COLUMNS: Final = ("mean_log", "scale_log", "df")
PIT_COLUMN: Final = "pit"
GRID_METRICS: Final = ("crps_grid_log", "crps_grid")
WEIGHTED_GRID_METRICS: Final = tuple(
    f"crps_grid_{emphasis}{scale}"
    for emphasis in QUANTILE_EMPHASES
    for scale in ("_log", "")
)
GRID_BIN_COLUMN: Final = "pit_bin"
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
        for a model with a predictive distribution, its location and scale on
        the ``log1p`` scale and its degrees of freedom, infinite for a
        Gaussian (:data:`DISTRIBUTION_COLUMNS`), or, for a model that gives
        its PIT directly, the PIT values (:data:`PIT_COLUMN`).
    alpha : float
        Nominal miscoverage of the intervals.
    metrics : tuple of str
        Names of the metric columns, interval metrics first.
    diagnostics : tuple of str
        Names of the diagnostic columns of ``per_fold`` reported by the
        interval model, empty when it reports none.
    grid_levels : tuple of float
        Levels of the quantile grid on which the predictive distribution is
        scored, empty when it is not. The predictions then hold the PIT bin
        of every row (:data:`GRID_BIN_COLUMN`).
    """

    per_fold: pd.DataFrame
    predictions: pd.DataFrame
    alpha: float
    metrics: tuple[str, ...]
    diagnostics: tuple[str, ...] = ()
    grid_levels: tuple[float, ...] = ()

    @property
    def point_metrics(self) -> tuple[str, ...]:
        """Names of the point metric columns."""
        distributional = (
            *INTERVAL_METRICS,
            *CRPS_METRICS,
            *DISTRIBUTION_METRICS,
            *GRID_METRICS,
            *WEIGHTED_GRID_METRICS,
        )
        return tuple(m for m in self.metrics if m not in distributional)

    @property
    def has_grid(self) -> bool:
        """Whether the distribution is scored on a quantile grid."""
        return bool(self.grid_levels) and GRID_BIN_COLUMN in self.predictions

    def grid_pit_histogram(self) -> pd.DataFrame:
        """Binned PIT of the pooled out-of-fold rows on the quantile grid.

        Raises
        ------
        ValueError
            If the distribution was not scored on a grid.
        """
        if not self.has_grid:
            raise ValueError("the results hold no quantile grid")
        bins = self.predictions[GRID_BIN_COLUMN].to_numpy(dtype=np.int64)
        return pit_bin_histogram(bins, self.grid_levels)

    def grid_pit_test(self) -> dict[str, float]:
        """Chi-square test of :meth:`grid_pit_histogram` against equal shares."""
        return chi_square_uniformity(self.grid_pit_histogram())

    @property
    def has_distribution(self) -> bool:
        """Whether the predictions hold a parametric predictive distribution."""
        return set(DISTRIBUTION_COLUMNS) <= set(self.predictions.columns)

    @property
    def has_continuous_pit(self) -> bool:
        """Whether continuous PIT values are available for the pooled rows."""
        return self.has_distribution or PIT_COLUMN in self.predictions.columns

    def distribution_pit(self) -> np.ndarray:
        """Continuous PIT values of the pooled out-of-fold rows.

        Returns
        -------
        numpy.ndarray
            The PIT values the model returned, or those of its parametric
            distribution.

        Raises
        ------
        ValueError
            If the model gave neither PIT values nor a predictive
            distribution.
        """
        frame = self.predictions
        if PIT_COLUMN in frame.columns:
            return frame[PIT_COLUMN].to_numpy(dtype=np.float64)
        if not self.has_distribution:
            raise ValueError("the results hold no predictive distribution")
        return student_t_pit(
            np.log1p(frame["y_true"].to_numpy(dtype=np.float64)),
            frame["mean_log"],
            frame["scale_log"],
            frame["df"],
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
            scores["crps_log"] = student_t_crps(
                z_true, frame["mean_log"], frame["scale_log"], frame["df"]
            )
        # Fold values are row means, so the row-weighted mean pools them.
        weights = self.per_fold["n_val"].to_numpy(dtype=np.float64)
        for metric in (*GRID_METRICS, *WEIGHTED_GRID_METRICS):
            if metric in self.metrics:
                values = self.per_fold[metric].to_numpy(dtype=np.float64)
                scores[metric] = float(np.average(values, weights=weights))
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
        Location and scale of the predictive distribution on the modelling
        scale, the mean and standard deviation for a Gaussian, or None when
        the inner model has no ``predict_distribution`` method. The degrees
        of freedom are given by :func:`distribution_df`.
    """
    inner = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    method = getattr(inner, "predict_distribution", None)
    if method is None:
        return None
    mean, std = method(X)
    return np.asarray(mean, dtype=np.float64), np.asarray(std, dtype=np.float64)


def distribution_df(model: BaseEstimator) -> float:
    """Degrees of freedom of a fitted model's predictive distribution.

    Returns
    -------
    float
        ``df_`` of a Student-t distribution, and ``inf`` for a Gaussian or a
        model without a parametric distribution.
    """
    inner = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    return float(getattr(inner, "df_", math.inf))


def predict_log_grid(
    model: BaseEstimator, X: pd.DataFrame, levels: ArrayLike | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return quantiles of the predictive distribution on a grid, if any.

    Parameters
    ----------
    model : estimator
        Fitted interval model, bare or wrapped by
        :func:`vgsales.models.target.with_target_transform`.
    X : pandas.DataFrame
        Forecast rows.
    levels : array-like of float, optional
        Grid levels. A quantile grid model must predict at these levels;
        a Gaussian or Student-t distribution is evaluated at them. When
        None, the grid of a quantile grid model is used and a parametric
        distribution is not evaluated.

    Returns
    -------
    tuple of numpy.ndarray or None
        The levels and the quantiles of every row on the modelling scale,
        or None when the model gives no distribution on the grid.

    Raises
    ------
    ValueError
        If a quantile grid model predicts at levels other than ``levels``.
    """
    inner = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    method = getattr(inner, "predict_quantile_grid", None)
    if method is not None:
        own, quantiles = method(X)
        own = np.asarray(own, dtype=np.float64)
        if levels is not None and not (
            own.shape == np.shape(levels) and np.allclose(own, levels)
        ):
            raise ValueError(
                f"the model predicts {own.size} quantile levels, which differ "
                f"from the {np.size(levels)} levels of the scoring grid"
            )
        return own, np.asarray(quantiles, dtype=np.float64)
    if levels is None:
        return None
    distribution = predict_log_distribution(model, X)
    if distribution is None:
        return None
    tau = np.asarray(levels, dtype=np.float64)
    loc, scale = distribution
    standard = standard_quantiles(tau, distribution_df(model))
    return tau, loc[:, None] + scale[:, None] * standard[None, :]


def predict_log_pit(
    model: BaseEstimator, X: pd.DataFrame, y_true: ArrayLike
) -> np.ndarray | None:
    """Return the PIT values a fitted model gives for observed sales, if any.

    Parameters
    ----------
    model : estimator
        Fitted interval model, bare or wrapped by
        :func:`vgsales.models.target.with_target_transform`, fitted on the
        ``log1p`` scale.
    X : pandas.DataFrame
        Forecast rows.
    y_true : array-like of float
        Observed sales in millions of units.

    Returns
    -------
    numpy.ndarray or None
        The output of the inner model's ``predict_pit`` for
        :math:`\\log(1 + y)`, or None when it has no such method.
    """
    inner = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    method = getattr(inner, "predict_pit", None)
    if method is None:
        return None
    z_true = np.log1p(np.asarray(y_true, dtype=np.float64))
    return np.asarray(method(X, z_true), dtype=np.float64)


def _distribution_scores(
    model: BaseEstimator,
    X: pd.DataFrame,
    y_true: np.ndarray,
    levels: np.ndarray | None,
) -> tuple[dict[str, float], dict[str, np.ndarray], tuple[float, ...]]:
    """Scores and prediction columns of the predictive distribution of a fold."""
    scores: dict[str, float] = {}
    columns: dict[str, np.ndarray] = {}
    distribution = predict_log_distribution(model, X)
    if distribution is not None:
        loc, scale = distribution
        df = distribution_df(model)
        scores["crps_log"] = student_t_crps(np.log1p(y_true), loc, scale, df)
        values = (loc, scale, np.full(loc.shape, df))
        columns.update(zip(DISTRIBUTION_COLUMNS, values, strict=True))
    pit = predict_log_pit(model, X, y_true)
    if pit is not None:
        columns[PIT_COLUMN] = pit
    grid = predict_log_grid(model, X, levels)
    if grid is None:
        return scores, columns, ()
    tau, quantiles = grid
    # Quantiles below zero sales are raised to zero, as the interval bounds are.
    quantiles = np.maximum(quantiles, 0.0)
    sales = np.expm1(quantiles)
    crps = quantile_crps_metrics(y_true, sales, tau)
    scores.update(zip(GRID_METRICS, crps.values(), strict=True))
    for emphasis in QUANTILE_EMPHASES:
        weights = quantile_weights(tau, emphasis)
        crps = quantile_crps_metrics(y_true, sales, tau, weights)
        scores[f"crps_grid_{emphasis}_log"] = crps["crps_log"]
        scores[f"crps_grid_{emphasis}"] = crps["crps"]
    columns[GRID_BIN_COLUMN] = quantile_pit_bins(np.log1p(y_true), quantiles, tau)
    return scores, columns, tuple(float(t) for t in tau)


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
    n_levels: int | None = None,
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
    n_levels : int, optional
        Number :math:`K` of levels :math:`k / (K + 1)` of the grid on which
        predictive distributions are scored. When None, only quantile grid
        models are scored on their own grid.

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
        not aligned with ``X``, the validation blocks overlap or a quantile
        grid model predicts at other levels than the scoring grid.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")
    alpha = check_alpha(alpha)
    check_interval_model(estimator, alpha)
    target = check_target(y, len(X))
    folds = resolve_folds(cv, X, groups)
    point_metrics = tuple(point_metrics)
    levels = None if n_levels is None else quantile_grid(n_levels)
    scored = target_transform == "log1p"

    rows, predictions, diagnostics = [], [], {}
    distributional = False
    grid_levels: tuple[float, ...] = ()
    for k, fold in enumerate(folds):
        model, elapsed = fit_fold_model(estimator, X, target, fold, target_transform)
        X_val = X.iloc[fold.val_idx]
        y_true = target[fold.val_idx]
        y_pred = np.asarray(model.predict(X_val), dtype=np.float64)
        lower, upper = predict_sales_interval(model, X_val)
        scores = _score_fold(y_true, y_pred, lower, upper, alpha, point_metrics)
        columns = {"y_true": y_true, "y_pred": y_pred, "lower": lower, "upper": upper}
        if scored:
            extra_scores, extra_columns, grid_levels = _distribution_scores(
                model, X_val, y_true, levels
            )
            distributional = distributional or "crps_log" in extra_scores
            scores.update(extra_scores)
            columns.update(extra_columns)
        extra = fold_diagnostics(model, X_val)
        diagnostics.update(dict.fromkeys(extra))
        rows.append({"fit_seconds": elapsed, **scores, **extra})
        predictions.append(
            pd.DataFrame({FOLD_COLUMN: k, **columns}, index=X.index[fold.val_idx])
        )

    per_fold = pd.concat([describe_folds(folds), pd.DataFrame(rows)], axis=1)
    extra_metrics = (
        *(DISTRIBUTION_METRICS if distributional else ()),
        *((*GRID_METRICS, *WEIGHTED_GRID_METRICS) if grid_levels else ()),
    )
    return IntervalCVResult(
        per_fold=per_fold,
        predictions=pd.concat(predictions),
        alpha=alpha,
        metrics=(*INTERVAL_METRICS, *CRPS_METRICS, *extra_metrics, *point_metrics),
        diagnostics=tuple(diagnostics),
        grid_levels=grid_levels,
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
    n_levels: int | None = None,
) -> dict[str, IntervalCVResult]:
    """Cross-validate several interval models on one set of folds.

    Parameters
    ----------
    estimators : mapping of str to estimator
        Unfitted interval models keyed by method name.
    X, y, cv, alpha, groups, target_transform, point_metrics, n_levels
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
            n_levels=n_levels,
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
    """Stack the continuous PIT histograms of the methods that give one.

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
        when no method gives continuous PIT values.
    """
    frames = []
    for name, result in results.items():
        if not result.has_continuous_pit:
            continue
        histogram = result.distribution_pit_histogram(n_bins)
        frame = histogram.assign(**result.distribution_pit_test())
        frame.insert(0, "method", name)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else None


def grid_pit_table(results: Mapping[str, IntervalCVResult]) -> pd.DataFrame | None:
    """Stack the binned PIT histograms of the methods scored on a grid.

    Parameters
    ----------
    results : mapping of str to IntervalCVResult
        Results keyed by method name.

    Returns
    -------
    pandas.DataFrame or None
        As for :func:`pit_table`, with one row per grid bin, or None when no
        method is scored on a grid.

    Raises
    ------
    ValueError
        If the methods are scored on different grids.
    """
    grids = {r.grid_levels for r in results.values() if r.has_grid}
    if len(grids) > 1:
        raise ValueError("the methods are scored on different quantile grids")
    frames = []
    for name, result in results.items():
        if not result.has_grid:
            continue
        histogram = result.grid_pit_histogram()
        frame = histogram.assign(**chi_square_uniformity(histogram))
        frame.insert(0, "method", name)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else None


def weighted_grid_table(
    results: Mapping[str, IntervalCVResult],
) -> pd.DataFrame | None:
    """Pooled quantile-weighted scores of the methods scored on a grid.

    Parameters
    ----------
    results : mapping of str to IntervalCVResult
        Results keyed by method name.

    Returns
    -------
    pandas.DataFrame or None
        Indexed by method in the order of ``results``, with the pooled values
        of :data:`WEIGHTED_GRID_METRICS` and the shares ``lower_share``,
        ``center_share`` and ``upper_share`` of each part in
        ``crps_grid_log``, which sum to one with the centre counted twice.
        None when no method is scored on a grid.
    """
    rows = {}
    for name, result in results.items():
        if not result.has_grid:
            continue
        pooled = result.pooled()
        row = {metric: pooled[metric] for metric in WEIGHTED_GRID_METRICS}
        total = pooled["crps_grid_log"]
        for emphasis in QUANTILE_EMPHASES:
            part = pooled[f"crps_grid_{emphasis}_log"]
            factor = 2.0 if emphasis == "center" else 1.0
            row[f"{emphasis}_share"] = factor * part / total if total else np.nan
        rows[name] = row
    if not rows:
        return None
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "method"
    return table
