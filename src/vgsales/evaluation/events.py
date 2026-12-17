r"""Event forecasts: the probability that a release exceeds a sales volume.

Planning questions are often about an event, such as whether a release will
sell more than one million units, rather than about a quantile. A predictive
distribution with distribution function :math:`F_i` of :math:`z_i = \log(1 +
y_i)` answers them for any volume :math:`t \ge 0`, since

.. math::

    p_i(t) = P(y_i > t \mid x_i) = 1 - F_i(\log(1 + t)).

Distribution functions
----------------------

:func:`exceedance_probabilities` evaluates :math:`F_i` as each interval method
defines it (:func:`predict_log_cdf`):

- in closed form for the Gaussian, Student-t and mixture distributions;
- for the recalibrated distribution, as the recalibration map applied to the
  base distribution function;
- for the conformal predictive distribution, from the rank of the threshold
  among the calibration scores and, beyond the largest score, from the tail
  model fitted to them (:mod:`vgsales.models.tail`);
- for quantiles on a grid, by linear interpolation of the levels between
  consecutive quantiles on the modelling scale.

The outermost levels of the grid, :math:`\tau_1` and :math:`\tau_K`, leave the
tails open, and the events of interest are rare. Beyond them the distribution
is completed with exponential tails that are continuous at the outermost
quantile and pass through the second outermost one,

.. math::

    1 - F(z) = (1 - \tau_K)\, e^{-(z - q_K) / \beta}, \quad z > q_K, \qquad
    \beta = \frac{q_K - q_{K-1}}
        {\log\big((1 - \tau_{K-1}) / (1 - \tau_K)\big)},

and the mirror image below :math:`q_1`. An exponential tail of :math:`z` is a
Pareto tail of :math:`1 + y` with index :math:`1 / \beta`, in line with the
heavy right tail of sales. A probability below :math:`1 - \tau_K` (0.05 for 19
levels) therefore rests on this assumption and not on an estimated quantile.

Brier score and its decomposition
---------------------------------

With :math:`o_i = \mathbf{1}\{y_i > t\}`, the Brier score is the mean of
:math:`(p_i - o_i)^2`. It is proper, and its integral over the threshold on the
modelling scale is the CRPS of :mod:`vgsales.evaluation.probabilistic`, so the
Brier scores at the chosen volumes show the CRPS at the points that matter for
the decision.

The score is decomposed by the CORP approach (Dimitriadis et al., 2021). The
conditional event probability given the forecast is estimated by isotonic
regression of the :math:`o_i` on the :math:`p_i`, computed by the
pool-adjacent-violators algorithm, which needs no choice of bins. With
:math:`\hat p_i` the fitted values, :math:`r` the event rate and :math:`S(q)`
the Brier score of the forecasts :math:`q`,

.. math::

    S(p) = \underbrace{S(p) - S(\hat p)}_{\text{miscalibration}}
        - \underbrace{\big(S(r) - S(\hat p)\big)}_{\text{discrimination}}
        + \underbrace{S(r)}_{\text{uncertainty}}, \qquad S(r) = r(1 - r).

Both the miscalibration and the discrimination are non-negative. The first is
zero when the forecasts equal their recalibrated values and the second when the
forecast does not separate events from non-events. The plot of :math:`\hat
p_i` against :math:`p_i` is the reliability diagram
(:func:`reliability_curve`). The isotonic fit is in-sample, so miscalibration
and discrimination are both biased upwards when events are few. The bias is
visible in the consistency band (:func:`consistency_band`): the pointwise range
of the diagram when outcomes are drawn from the forecasts themselves, that is
under calibration. Rows are drawn independently, while releases of one year
share shocks, so the band is too narrow for dependent outcomes.

References
----------
Brier, G. W. (1950). Verification of forecasts expressed in terms of
probability. Monthly Weather Review, 78(1), 1-3.

Dimitriadis, T., Gneiting, T. and Jordan, A. I. (2021). Stable reliability
diagrams for probabilistic classifiers. Proceedings of the National Academy of
Sciences, 118(8), e2016191118.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.isotonic import IsotonicRegression

from vgsales.evaluation.interval_cv import (
    distribution_df,
    predict_log_distribution,
    predict_log_grid,
)
from vgsales.evaluation.probabilistic import standard_cdf

DECOMPOSITION: Final = ("brier", "miscalibration", "discrimination", "uncertainty")
CURVE_COLUMNS: Final = ("forecast_low", "forecast_high", "n", "events", "recalibrated")


def check_thresholds(thresholds: Sequence[float]) -> tuple[float, ...]:
    """Return sales volumes as increasing floats in millions of units.

    Raises
    ------
    ValueError
        If there is no volume, or the volumes are not finite, non-negative and
        strictly increasing.
    """
    values = np.asarray(tuple(thresholds), dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("at least one threshold is required")
    if not np.isfinite(values).all() or (values < 0.0).any():
        raise ValueError("thresholds must be finite and non-negative")
    if (np.diff(values) <= 0.0).any():
        raise ValueError("thresholds must be strictly increasing")
    return tuple(float(v) for v in values)


def grid_cdf(points: ArrayLike, quantiles: ArrayLike, levels: ArrayLike) -> np.ndarray:
    """Distribution function of every row from its quantiles on a grid.

    Parameters
    ----------
    points : array-like of shape (n_points,)
        Points on the scale of the quantiles.
    quantiles : array-like of shape (n_rows, n_levels)
        Non-decreasing quantiles of every row.
    levels : array-like of shape (n_levels,)
        At least two strictly increasing levels in (0, 1).

    Returns
    -------
    numpy.ndarray of shape (n_rows, n_points)
        Levels interpolated linearly between the quantiles, with exponential
        tails outside them. When the two outermost quantiles of a row coincide,
        the distribution has no mass beyond them.

    Raises
    ------
    ValueError
        If the shapes disagree, there are fewer than two levels or the
        quantiles decrease.
    """
    x = np.asarray(points, dtype=np.float64)
    q = np.asarray(quantiles, dtype=np.float64)
    tau = np.asarray(levels, dtype=np.float64)
    if x.ndim != 1 or tau.ndim != 1 or q.ndim != 2 or q.shape[1] != tau.size:
        raise ValueError("quantiles must have shape (n_rows, n_levels)")
    if tau.size < 2:
        raise ValueError("at least two quantile levels are needed")
    if (np.diff(q, axis=1) < 0.0).any():
        raise ValueError("quantiles must not decrease within a row")
    inner = np.vstack([np.interp(x, row, tau) for row in q])
    beta_low = (q[:, 1] - q[:, 0]) / np.log(tau[1] / tau[0])
    beta_high = (q[:, -1] - q[:, -2]) / np.log((1.0 - tau[-2]) / (1.0 - tau[-1]))
    below = np.maximum(q[:, [0]] - x, 0.0)
    above = np.maximum(x - q[:, [-1]], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        low = tau[0] * np.exp(-below / beta_low[:, None])
        high = 1.0 - (1.0 - tau[-1]) * np.exp(-above / beta_high[:, None])
    return np.where(below > 0.0, low, np.where(above > 0.0, high, inner))


def predict_log_cdf(
    model: BaseEstimator, X: pd.DataFrame, points: ArrayLike
) -> np.ndarray:
    """Predictive distribution function of every row on the modelling scale.

    Parameters
    ----------
    model : estimator
        Fitted interval model, bare or wrapped by
        :func:`vgsales.models.target.with_target_transform`, with
        ``predict_cdf``, a parametric distribution or a quantile grid.
    X : pandas.DataFrame
        Forecast rows.
    points : array-like of shape (n_points,)
        Points on the modelling scale.

    Returns
    -------
    numpy.ndarray of shape (n_rows, n_points)
        :math:`F_i` at every point.

    Raises
    ------
    TypeError
        If the model gives no predictive distribution.
    """
    x = np.asarray(points, dtype=np.float64)
    inner = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    method = getattr(inner, "predict_cdf", None)
    if method is not None:
        return np.asarray(method(X, np.tile(x, (len(X), 1))), dtype=np.float64)
    distribution = predict_log_distribution(model, X)
    if distribution is not None:
        loc, scale = distribution
        standard = (x[None, :] - loc[:, None]) / scale[:, None]
        return standard_cdf(standard, distribution_df(model))
    grid = predict_log_grid(model, X)
    if grid is None:
        raise TypeError(f"{type(inner).__name__} gives no predictive distribution")
    levels, quantiles = grid
    return grid_cdf(x, quantiles, levels)


def exceedance_probabilities(
    model: BaseEstimator, X: pd.DataFrame, thresholds: Sequence[float]
) -> np.ndarray:
    """Probability that the sales of every row exceed each volume.

    Parameters
    ----------
    model : estimator
        Fitted interval model on the ``log1p`` scale, as for
        :func:`predict_log_cdf`.
    X : pandas.DataFrame
        Forecast rows.
    thresholds : sequence of float
        Strictly increasing volumes in millions of units.

    Returns
    -------
    numpy.ndarray of shape (n_rows, n_thresholds)
        Probabilities in [0, 1], non-increasing in the volume.
    """
    volumes = check_thresholds(thresholds)
    cdf = predict_log_cdf(model, X, np.log1p(volumes))
    return np.clip(1.0 - cdf, 0.0, 1.0)


def _check_event_forecast(
    probability: ArrayLike, event: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probability, dtype=np.float64)
    o = np.asarray(event, dtype=np.float64)
    if p.ndim != 1 or p.size == 0 or p.shape != o.shape:
        raise ValueError("probability and event must be aligned non-empty vectors")
    if not ((p >= 0.0) & (p <= 1.0)).all():
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.isin(o, (0.0, 1.0)).all():
        raise ValueError("events must be 0 or 1")
    return p, o


def brier_score(probability: ArrayLike, event: ArrayLike) -> float:
    """Mean squared difference between event probabilities and outcomes."""
    p, o = _check_event_forecast(probability, event)
    return float(np.mean((p - o) ** 2))


def recalibrated_probabilities(probability: ArrayLike, event: ArrayLike) -> np.ndarray:
    """Isotonic regression of the events on the forecast probabilities.

    Returns
    -------
    numpy.ndarray
        Estimated conditional event probability of every row, non-decreasing in
        its forecast and equal for equal forecasts.
    """
    p, o = _check_event_forecast(probability, event)
    # Distinct forecasts are ranked first, since the regression itself merges
    # forecasts that differ by less than the machine resolution.
    _, rank = np.unique(p, return_inverse=True)
    ranks = rank.astype(np.float64)
    return IsotonicRegression(y_min=0.0, y_max=1.0).fit(ranks, o).predict(ranks)


def brier_decomposition(probability: ArrayLike, event: ArrayLike) -> dict[str, float]:
    """CORP decomposition of the Brier score.

    Parameters
    ----------
    probability : array-like of float
        Forecast probabilities in [0, 1].
    event : array-like of {0, 1}
        Outcomes, aligned with ``probability``.

    Returns
    -------
    dict of str to float
        Values of :data:`DECOMPOSITION`, with ``brier`` equal to
        ``miscalibration - discrimination + uncertainty``.
    """
    p, o = _check_event_forecast(probability, event)
    score = float(np.mean((p - o) ** 2))
    recalibrated = float(np.mean((recalibrated_probabilities(p, o) - o) ** 2))
    rate = float(o.mean())
    uncertainty = rate * (1.0 - rate)
    values = (
        score,
        max(score - recalibrated, 0.0),
        max(uncertainty - recalibrated, 0.0),
        uncertainty,
    )
    return dict(zip(DECOMPOSITION, values, strict=True))


def reliability_curve(probability: ArrayLike, event: ArrayLike) -> pd.DataFrame:
    """Blocks of the CORP reliability diagram.

    Parameters
    ----------
    probability, event : array-like
        As for :func:`brier_decomposition`.

    Returns
    -------
    pandas.DataFrame
        One row per block of forecasts pooled by the isotonic regression, from
        the lowest, with the columns of :data:`CURVE_COLUMNS`: the range of the
        forecasts, the number of rows and events and the recalibrated
        probability, which is the event rate of the block.
    """
    p, o = _check_event_forecast(probability, event)
    fitted = recalibrated_probabilities(p, o)
    order = np.argsort(p, kind="stable")
    # Blocks of the isotonic fit are separated by increases of the fitted value.
    starts = np.diff(fitted[order], prepend=-np.inf) > 1e-12
    frame = pd.DataFrame(
        {"block": np.cumsum(starts), "p": p[order], "o": o[order], "f": fitted[order]}
    )
    curve = frame.groupby("block").agg(
        forecast_low=("p", "min"),
        forecast_high=("p", "max"),
        n=("o", "size"),
        events=("o", "sum"),
        recalibrated=("f", "first"),
    )
    curve["events"] = curve["events"].astype(np.int64)
    return curve.reset_index(drop=True).loc[:, list(CURVE_COLUMNS)]


def consistency_band(
    probability: ArrayLike,
    *,
    level: float = 0.9,
    n_resamples: int = 200,
    n_points: int = 100,
    seed: int | None = None,
) -> pd.DataFrame:
    """Range of the reliability diagram of calibrated forecasts.

    Parameters
    ----------
    probability : array-like of float
        Forecast probabilities in [0, 1].
    level : float, default 0.9
        Pointwise coverage of the band.
    n_resamples : int, default 200
        Number of samples of outcomes drawn from the forecasts.
    n_points : int, default 100
        Largest number of forecast values at which the band is given; they are
        quantiles of the distinct forecasts.
    seed : int, optional
        Seed of the draws.

    Returns
    -------
    pandas.DataFrame
        Columns ``probability``, ``lower`` and ``upper``, sorted by
        probability.

    Raises
    ------
    ValueError
        If ``level`` lies outside (0, 1) or a count is too small.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must lie strictly between 0 and 1, got {level}")
    if n_resamples < 2 or n_points < 2:
        raise ValueError("n_resamples and n_points must be at least 2")
    p = np.asarray(probability, dtype=np.float64)
    _check_event_forecast(p, np.zeros_like(p))
    distinct, first = np.unique(p, return_index=True)
    keep = np.unique(
        np.linspace(0, distinct.size - 1, min(n_points, distinct.size)).astype(int)
    )
    rows = first[keep]
    rng = np.random.default_rng(seed)
    curves = np.empty((n_resamples, rows.size))
    for b in range(n_resamples):
        outcome = (rng.uniform(size=p.size) < p).astype(np.float64)
        curves[b] = recalibrated_probabilities(p, outcome)[rows]
    tail = (1.0 - level) / 2.0
    lower, upper = np.quantile(curves, [tail, 1.0 - tail], axis=0)
    return pd.DataFrame({"probability": distinct[keep], "lower": lower, "upper": upper})
