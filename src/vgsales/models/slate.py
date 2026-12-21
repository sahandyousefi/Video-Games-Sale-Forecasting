r"""Predictive distribution of the total sales of a slate of releases.

Budgets and production plans are set for a slate of releases rather than
for one title. For release :math:`i` of a slate, released in year
:math:`t(i)`, the Gaussian predictive distribution of
:mod:`vgsales.models.gaussian` gives :math:`z_i = \log(1 + y_i) \sim
N(\hat\mu_i, \hat\sigma_i^2)`. Releases of one year share market conditions
that the pre-release features do not describe, such as the installed base
of the platforms or the strength of the competing releases, so their
forecast errors are correlated, and the uncertainty of a total is larger
than the sum of independent uncertainties suggests.

Year effect
-----------

The error of release :math:`i` is decomposed into a component shared by
the releases of its year and an idiosyncratic one,

.. math::

    z_i - \hat\mu_i = \tau_i \, \eta_{t(i)}
        + \left(\hat\sigma_i^2 - \tau_i^2\right)^{1/2} \varepsilon_i,
    \qquad \tau_i = \min\{\tau, \hat\sigma_i\},

with :math:`\eta_t` and :math:`\varepsilon_i` independent standard normal
variables. Every release keeps its predictive distribution
:math:`N(\hat\mu_i, \hat\sigma_i^2)`, which is calibrated on its own; the
year effect only adds the covariance :math:`\tau_i \tau_j` between releases
of the same year. Releases of different years are independent, and
:math:`\tau = 0` gives independent releases.

The variance :math:`\tau^2` is estimated from out-of-sample residuals
:math:`r_i = z_i - \hat\mu(x_i)` of the latest training years, each year
predicted by a point model fitted on strictly earlier years. If
:math:`r_i = \delta_t + e_i` with :math:`E[\delta_t^2] = \tau^2`,
:math:`E[e_i \mid t] = 0` and :math:`\operatorname{Var}(e_i \mid t) =
\omega_t^2`, the mean residual :math:`\bar r_t` of the :math:`n_t` rows of
year :math:`t` satisfies :math:`E[\bar r_t^2] = \tau^2 + \omega_t^2 / n_t`.
With :math:`s_t^2` the sample variance of the residuals of year :math:`t`,
the moment estimator

.. math::

    \hat\tau^2 = \max\left\{0, \; \frac{1}{T} \sum_{t=1}^{T}
        \left(\bar r_t^2 - \frac{s_t^2}{n_t}\right)\right\}

over the :math:`T` years with at least two residuals is unbiased before
truncation; it is the moment estimator of the between-group variance of a
one-way random effects model (Searle et al., 1992) with the group mean held
at zero. The second moment is taken around zero rather than around the mean
of the :math:`\bar r_t`: the slate forecast is not corrected for a bias of
the point model that persists across years, so such a bias is shared error
of the total.

Slate total
-----------

The total :math:`S = \sum_i \max\{e^{z_i} - 1, 0\}` in millions of units
has no closed-form distribution. It is drawn by Monte Carlo from joint
draws of the :math:`z_i`; draws below zero sales are raised to zero, as the
interval bounds are. Quantiles of the draws give the central interval of
the total.

Assumptions and limitations: the errors are Gaussian on the log scale, the
year effect has the same variance in every year, and the year effect is the
only source of dependence. Ports of one title share the quality of the
title, so their errors are also correlated within a year; this dependence
is not modelled and the variance of a slate that holds several ports of a
title is understated. With few training years, :math:`\hat\tau^2` is
imprecise.

References
----------
Searle, S. R., Casella, G., and McCulloch, C. E. (1992). Variance
Components. Wiley.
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
from sklearn.compose import TransformedTargetRegressor

from vgsales.data.splits import ExpandingWindowSplit, Fold
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.evaluation.cv import (
    FOLD_COLUMN,
    check_target,
    fit_fold_model,
    resolve_folds,
)
from vgsales.evaluation.interval_cv import distribution_df, predict_log_distribution

YEAR_COLUMNS: Final = ("n", "mean_residual", "within_variance", "excess")
RESIDUAL_COLUMNS: Final = (FOLD_COLUMN, RELEASE_YEAR, "residual")
SUMMARY_KEYS: Final = (
    "n_releases",
    "year_std",
    "mean",
    "std",
    "median",
    "lower",
    "upper",
)
# Bound on the number of normal draws held in memory at once.
_MAX_CELLS: Final = 2_000_000


@dataclass(frozen=True)
class YearEffect:
    """Estimated variance of the year effect shared by releases of one year.

    Attributes
    ----------
    variance : float
        Estimate :math:`\\hat\\tau^2` on the ``log1p`` scale, at least zero.
    per_year : pandas.DataFrame
        Indexed by release year, with the columns of :data:`YEAR_COLUMNS`:
        the number of residuals, their mean :math:`\\bar r_t`, their sample
        variance :math:`s_t^2` and the excess :math:`\\bar r_t^2 - s_t^2 /
        n_t`, whose mean is the untruncated estimate.
    """

    variance: float
    per_year: pd.DataFrame

    @property
    def std(self) -> float:
        """Standard deviation :math:`\\hat\\tau` of the year effect."""
        return float(np.sqrt(self.variance))

    @property
    def n_years(self) -> int:
        """Number of years the estimate is based on."""
        return len(self.per_year)


def year_effect(residuals: ArrayLike, years: ArrayLike) -> YearEffect:
    """Estimate the variance of a shared year effect from residuals.

    Parameters
    ----------
    residuals : array-like of float
        Out-of-sample residuals :math:`z_i - \\hat\\mu(x_i)` on the ``log1p``
        scale.
    years : array-like
        Release year of each residual.

    Returns
    -------
    YearEffect
        The moment estimate and the per-year table. Years with fewer than
        two residuals are left out.

    Raises
    ------
    ValueError
        If the inputs differ in length, hold non-finite residuals or leave
        no year with two residuals.
    """
    values = np.asarray(residuals, dtype=np.float64).ravel()
    labels = np.asarray(years).ravel()
    if values.shape != labels.shape:
        raise ValueError("residuals and years must have the same length")
    if not np.isfinite(values).all():
        raise ValueError("residuals must be finite")
    grouped = pd.Series(values).groupby(labels, sort=True)
    table = pd.DataFrame(
        {
            "n": grouped.size(),
            "mean_residual": grouped.mean(),
            "within_variance": grouped.var(ddof=1),
        }
    )
    table = table[table["n"] >= 2].copy()
    if table.empty:
        raise ValueError("the year effect needs a year with at least two residuals")
    table["excess"] = table["mean_residual"] ** 2 - table["within_variance"] / table[
        "n"
    ].astype(np.float64)
    table.index.name = RELEASE_YEAR
    variance = max(0.0, float(table["excess"].mean()))
    return YearEffect(variance=variance, per_year=table.loc[:, list(YEAR_COLUMNS)])


def _log_predictions(model: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
    inner = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    return np.asarray(inner.predict(X), dtype=np.float64).ravel()


def yearly_residuals(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: ArrayLike,
    cv: ExpandingWindowSplit | Sequence[Fold],
    *,
    groups: ArrayLike | None = None,
) -> pd.DataFrame:
    """Out-of-sample residuals of a point model on the ``log1p`` scale.

    Parameters
    ----------
    estimator : estimator
        Unfitted point regressor; a clone is fitted on the ``log1p`` scale
        for every fold.
    X : pandas.DataFrame
        Feature frame with the ``release_year`` column.
    y : array-like of float
        Observed sales on the original scale, aligned with ``X``.
    cv : ExpandingWindowSplit or sequence of Fold
        Folds whose validation rows receive a residual, typically one
        release year each.
    groups : array-like, optional
        Group labels passed to the splitter for purging.

    Returns
    -------
    pandas.DataFrame
        Indexed by the index labels of the validation rows, with the
        columns of :data:`RESIDUAL_COLUMNS`.
    """
    if not isinstance(X, pd.DataFrame) or RELEASE_YEAR not in X.columns:
        raise ValueError(f"X must be a DataFrame with a '{RELEASE_YEAR}' column")
    target = check_target(y, len(X))
    folds = resolve_folds(cv, X, groups)
    frames = []
    for k, fold in enumerate(folds):
        model, _ = fit_fold_model(estimator, X, target, fold, "log1p")
        X_val = X.iloc[fold.val_idx]
        residual = np.log1p(target[fold.val_idx]) - _log_predictions(model, X_val)
        frames.append(
            pd.DataFrame(
                {
                    FOLD_COLUMN: k,
                    RELEASE_YEAR: X_val[RELEASE_YEAR].to_numpy(),
                    "residual": residual,
                },
                index=X_val.index,
            )
        )
    return pd.concat(frames)


def fit_year_effect(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: ArrayLike,
    *,
    n_years: int,
    min_train_years: int,
    gap_years: int = 0,
    group_column: str | None = None,
) -> YearEffect:
    """Estimate the year effect from the latest ``n_years`` years of ``X``.

    Each of the latest ``n_years`` release years is predicted by a clone of
    ``estimator`` fitted on strictly earlier years, with titles purged
    across the boundary when ``group_column`` is given, and the residuals
    are passed to :func:`year_effect`.

    Parameters
    ----------
    estimator : estimator
        Unfitted point regressor.
    X, y
        Training rows and their sales on the original scale.
    n_years : int
        Number of latest years with out-of-sample residuals, at least 2.
    min_train_years : int
        Minimum number of distinct years before the first of them.
    gap_years : int, default 0
        Calendar years left out between training and prediction.
    group_column : str, optional
        Column of ``X`` holding the title groups.

    Returns
    -------
    YearEffect
        The estimated year effect.

    Raises
    ------
    ValueError
        If ``n_years`` is below 2 or ``X`` spans too few years.
    """
    if isinstance(n_years, bool) or not isinstance(n_years, int) or n_years < 2:
        raise ValueError(f"n_years must be an integer of at least 2, got {n_years!r}")
    cv = ExpandingWindowSplit(
        n_splits=n_years,
        min_train_years=min_train_years,
        gap_years=gap_years,
        group_column=group_column,
    )
    residuals = yearly_residuals(estimator, X, y, cv)
    return year_effect(residuals["residual"], residuals[RELEASE_YEAR])


def _check_distribution(
    mean_log: ArrayLike, std_log: ArrayLike, years: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.asarray(mean_log, dtype=np.float64).ravel()
    std = np.asarray(std_log, dtype=np.float64).ravel()
    labels = np.asarray(years).ravel()
    if not mean.shape == std.shape == labels.shape:
        raise ValueError("mean_log, std_log and years must have the same length")
    if mean.size == 0:
        raise ValueError("the slate must hold at least one release")
    if not (np.isfinite(mean).all() and np.isfinite(std).all()):
        raise ValueError("the predictive distributions must be finite")
    if (std < 0).any():
        raise ValueError("std_log must not be negative")
    return mean, std, labels


def simulate_slate(
    mean_log: ArrayLike,
    std_log: ArrayLike,
    years: ArrayLike,
    *,
    year_std: float = 0.0,
    n_draws: int = 10_000,
    seed: int | None = None,
) -> np.ndarray:
    """Draw the total sales of a slate from its joint predictive distribution.

    Parameters
    ----------
    mean_log, std_log : array-like of float
        Mean and standard deviation of the Gaussian predictive distribution
        of :math:`\\log(1 + y)` of every release.
    years : array-like
        Release year of every release; releases of one year share the year
        effect.
    year_std : float, default 0.0
        Standard deviation :math:`\\tau` of the year effect; zero draws the
        releases independently.
    n_draws : int, default 10000
        Number of Monte Carlo draws.
    seed : int, optional
        Seed of the random number generator.

    Returns
    -------
    numpy.ndarray
        ``n_draws`` draws of the total in millions of units.

    Raises
    ------
    ValueError
        If the inputs are invalid.
    """
    mean, std, labels = _check_distribution(mean_log, std_log, years)
    if not (np.isfinite(year_std) and year_std >= 0.0):
        raise ValueError(f"year_std must be finite and >= 0, got {year_std}")
    if isinstance(n_draws, bool) or not isinstance(n_draws, int) or n_draws < 1:
        raise ValueError(f"n_draws must be a positive integer, got {n_draws!r}")
    codes, uniques = pd.factorize(labels)
    shared = np.minimum(float(year_std), std)
    own = np.sqrt(std**2 - shared**2)
    rng = np.random.default_rng(seed)
    chunk = max(1, _MAX_CELLS // mean.size)
    totals = np.empty(n_draws, dtype=np.float64)
    for start in range(0, n_draws, chunk):
        size = min(chunk, n_draws - start)
        effect = rng.standard_normal((size, len(uniques)))[:, codes]
        noise = rng.standard_normal((size, mean.size))
        z = mean + shared * effect + own * noise
        totals[start : start + size] = np.maximum(np.expm1(z), 0.0).sum(axis=1)
    return totals


@dataclass(frozen=True)
class SlateForecast:
    """Monte Carlo predictive distribution of the total sales of a slate.

    Attributes
    ----------
    draws : numpy.ndarray
        Draws of the total in millions of units.
    n_releases : int
        Number of releases in the slate.
    year_std : float
        Standard deviation of the year effect used for the draws.
    """

    draws: np.ndarray
    n_releases: int
    year_std: float

    def quantile(self, levels: ArrayLike) -> np.ndarray:
        """Quantiles of the total at ``levels`` in [0, 1]."""
        return np.quantile(self.draws, np.asarray(levels, dtype=np.float64))

    def interval(self, alpha: float) -> tuple[float, float]:
        """Central ``1 - alpha`` interval of the total.

        Raises
        ------
        ValueError
            If ``alpha`` lies outside (0, 1).
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        lower, upper = self.quantile([alpha / 2.0, 1.0 - alpha / 2.0])
        return float(lower), float(upper)

    def summary(self, alpha: float) -> dict[str, float]:
        """Mean, standard deviation, median and central interval of the total.

        Returns
        -------
        dict of str to float
            Values of :data:`SUMMARY_KEYS`, in that order.
        """
        lower, upper = self.interval(alpha)
        return {
            "n_releases": float(self.n_releases),
            "year_std": self.year_std,
            "mean": float(np.mean(self.draws)),
            "std": float(np.std(self.draws, ddof=1)) if self.draws.size > 1 else 0.0,
            "median": float(np.median(self.draws)),
            "lower": lower,
            "upper": upper,
        }


def forecast_slate(
    model: BaseEstimator,
    X: pd.DataFrame,
    *,
    year_std: float = 0.0,
    n_draws: int = 10_000,
    seed: int | None = None,
) -> SlateForecast:
    """Forecast the total sales of the releases in ``X``.

    Parameters
    ----------
    model : estimator
        Fitted model with a Gaussian predictive distribution of
        :math:`\\log(1 + y)`, bare or wrapped by
        :func:`vgsales.models.target.with_target_transform`, such as
        :class:`vgsales.models.gaussian.GaussianRegressor`.
    X : pandas.DataFrame
        Pre-release features of the slate, with the ``release_year`` column.
    year_std, n_draws, seed
        As in :func:`simulate_slate`.

    Returns
    -------
    SlateForecast
        Draws of the total.

    Raises
    ------
    TypeError
        If the model gives no predictive distribution.
    """
    if not isinstance(X, pd.DataFrame) or RELEASE_YEAR not in X.columns:
        raise ValueError(f"X must be a DataFrame with a '{RELEASE_YEAR}' column")
    distribution = predict_log_distribution(model, X)
    if distribution is None:
        raise TypeError(f"{type(model).__name__} gives no predictive distribution")
    if math.isfinite(distribution_df(model)):
        raise TypeError(
            f"{type(model).__name__} gives a Student-t distribution; slate "
            "forecasts need a Gaussian one"
        )
    mean, std = distribution
    draws = simulate_slate(
        mean,
        std,
        X[RELEASE_YEAR].to_numpy(),
        year_std=year_std,
        n_draws=n_draws,
        seed=seed,
    )
    return SlateForecast(draws=draws, n_releases=len(X), year_std=float(year_std))
