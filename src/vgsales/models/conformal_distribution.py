r"""Split conformal predictive distributions of log sales.

The conformal intervals of :mod:`vgsales.models.conformal` guarantee the
coverage of one central interval. A conformal predictive system (Vovk et
al., 2019) gives a whole predictive distribution whose probability integral
transform is uniform in finite samples when the calibration and forecast
releases are exchangeable, so that each of its quantiles is valid at its
own level. This module implements the split version (Vovk et al.,
2020).

As for split conformal intervals, the point model :math:`\hat\mu` and,
optionally, a scale model :math:`\hat\sigma > 0` are fitted on the proper
training set :math:`\mathcal{D}_1`, and the latest ``calibration_years``
release years form the calibration set :math:`\mathcal{D}_2`. The scores are
the signed, standardized residuals

.. math::

    e_i = \frac{z_i - \hat\mu(x_i)}{\hat\sigma(x_i)}, \qquad
    i \in \mathcal{D}_2,

with :math:`\hat\sigma \equiv 1` without a scale model and the floored scale
of :class:`vgsales.models.normalized.NormalizedConformalRegressor` with one.
With :math:`e_{(1)} \le \dots \le e_{(n)}` the sorted scores,
:math:`e_{(0)} = -\infty` and :math:`e_{(n + 1)} = \infty`, the predictive
distribution function of a release with features :math:`x` lies between
:math:`i / (n + 1)` and :math:`(i + 1) / (n + 1)` on the gap
:math:`(\hat\mu(x) + \hat\sigma(x) e_{(i)},\, \hat\mu(x) + \hat\sigma(x)
e_{(i + 1)})`, :math:`i = 0, \dots, n`. For a new exchangeable release with
continuous scores, the number :math:`j` of calibration scores below its own
score is uniform on :math:`\{0, \dots, n\}`, so
:math:`P(z \le \hat\mu(x) + \hat\sigma(x) e_{(k)}) = P(j < k) = k / (n + 1)`.
The quantile at level :math:`\tau` is

.. math::

    q_\tau(x) = \hat\mu(x) + \hat\sigma(x)\, e_{(k_\tau)}, \qquad
    k_\tau = \begin{cases}
        \lfloor (n + 1)\tau \rfloor, & \tau < 1/2, \\
        \lceil (n + 1)\tau \rceil, & \tau \ge 1/2,
    \end{cases}

rounded away from the median, so that every quantile is conservative in its
own tail: :math:`P(z < q_\tau(x)) \le \tau` below the median and
:math:`P(z > q_\tau(x)) \le 1 - \tau` above it. The central interval
:math:`[q_{\alpha/2}, q_{1 - \alpha/2}]` therefore misses with probability
at most :math:`\alpha`; its coverage is :math:`(k_u - k_l) / (n + 1)` with
:math:`k_l = k_{\alpha/2}` and :math:`k_u = k_{1 - \alpha/2}`, the
counterpart of :math:`k / (n + 1)` for a split conformal interval. The
quantiles are finite when :math:`1 \le k_\tau \le n`. The randomized PIT

.. math::

    u = \frac{\#\{i : e_i < e\} + U \left(\#\{i : e_i = e\} + 1\right)}{n + 1},
    \qquad U \sim \mathrm{Uniform}(0, 1),

of a release with score :math:`e` is exactly uniform on :math:`[0, 1]`,
which is the validity property of a conformal predictive system. Ties among
the scores do not affect it.

Unlike the Gaussian and Student-t distributions, the shape of the
distribution is the empirical shape of the calibration residuals, so it can
be skewed, and unlike recalibration (:mod:`vgsales.models.recalibration`) its
calibration has a finite-sample guarantee. The guarantee is marginal over
releases and requires exchangeability of the calibration and forecast
years; the scale model only changes how the spread varies between releases.
The median :math:`q_{1/2}(x)` is the point forecast shifted by the median
score, which removes a median bias of :math:`\hat\mu` on the calibration
years. The distribution is known through its quantiles on the grid
:math:`k / (K + 1)` (:func:`vgsales.evaluation.probabilistic.quantile_grid`),
which requires :math:`n \ge K` calibration rows and must contain the levels
of the central interval.

Beyond the largest score the distribution only states that the exceedance
probability lies between 0 and :math:`1 / (n + 1)`. By default
:meth:`ConformalDistributionRegressor.predict_cdf` takes the midpoint of this
range however far the point lies, so the probability of a very large volume does
not decrease with the volume. With ``tail`` the range is filled by a tail model
fitted to the largest scores (:mod:`vgsales.models.tail`): the generalized
Pareto distribution, or its exponential special case. The quantiles on the grid
do not depend on it, since they are calibration scores. The lower tail keeps the
midpoint.

With a scale model the largest scores can come from releases whose predicted
scale lies at its floor, where an ordinary residual is divided by a small number.
The tail then describes the floor rather than the sales.
:attr:`ConformalDistributionRegressor.tail_floored_share_` is the share of such
releases among the scores that the tail is fitted to. With ``scale_link="log"``
the scale model is fitted on log residuals and few releases reach the floor
(:mod:`vgsales.models.normalized`).

References
----------
Vovk, V., Shen, J., Manokhin, V. and Xie, M. (2019). Nonparametric predictive
distributions based on conformal prediction. Machine Learning, 108(3),
445-474.

Vovk, V., Petej, I., Nouretdinov, I., Manokhin, V. and Gammerman, A. (2020).
Computationally efficient versions of conformal predictive distributions.
Neurocomputing, 397, 292-308.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from vgsales.config import IDENTITY_LINK
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.evaluation.probabilistic import quantile_grid
from vgsales.models.conformal import SplitConformalRegressor, calibration_split
from vgsales.models.normalized import NormalizedConformalRegressor
from vgsales.models.quantile import grid_interval_index
from vgsales.models.tail import PARETO, TAIL_MODELS, ParetoTail, fit_tail

QUARTILES: Final = (0.25, 0.5, 0.75)
CONFORMAL_DISTRIBUTION_DIAGNOSTICS: Final = (
    "n_calibration",
    "median_offset",
    "quartile_skewness",
)


def conformal_ranks(n: int, levels: ArrayLike) -> np.ndarray:
    """Ranks of the conformal quantiles at ``levels`` in the sorted scores.

    Parameters
    ----------
    n : int
        Number of calibration scores.
    levels : array-like of float
        Levels in (0, 1).

    Returns
    -------
    numpy.ndarray of int
        One-based ranks :math:`\\lfloor (n + 1)\\tau \\rfloor` for levels
        below 1/2 and :math:`\\lceil (n + 1)\\tau \\rceil` from 1/2 on.

    Raises
    ------
    ValueError
        If a level lies outside (0, 1) or a rank falls outside
        :math:`[1, n]`, that is a quantile is unbounded.
    """
    if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    tau = np.asarray(levels, dtype=np.float64)
    if tau.size == 0 or not ((tau > 0.0) & (tau < 1.0)).all():
        raise ValueError("levels must lie strictly between 0 and 1")
    # Rounding guards against products such as 20 * 0.95 landing above 19.
    scaled = np.round((n + 1) * tau, 9)
    ranks = np.where(tau < 0.5, np.floor(scaled), np.ceil(scaled)).astype(np.int64)
    if ranks.min() < 1 or ranks.max() > n:
        low, high = float(tau.min()), float(tau.max())
        needed = max(
            math.ceil(round(1.0 / low - 1.0, 9)) if low < 0.5 else 1,
            math.ceil(round(high / (1.0 - high), 9)) if high >= 0.5 else 1,
        )
        raise ValueError(
            f"{n} calibration rows leave a quantile at the levels {low:.4g} to "
            f"{high:.4g} unbounded; at least {needed} are needed"
        )
    return ranks


def conformal_pit(
    scores: ArrayLike, new_scores: ArrayLike, random_state: int | None = None
) -> np.ndarray:
    """Randomized PIT of new scores against the calibration scores.

    Parameters
    ----------
    scores : array-like of float
        Calibration scores, in any order.
    new_scores : array-like of float
        Scores of the forecast rows.
    random_state : int, optional
        Seed of the uniform draws that break ties.

    Returns
    -------
    numpy.ndarray
        :math:`(\\#\\{e_i < e\\} + U (\\#\\{e_i = e\\} + 1)) / (n + 1)` for
        every new score :math:`e`, in (0, 1).
    """
    calibration = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    values = np.asarray(new_scores, dtype=np.float64)
    if calibration.size == 0 or not np.isfinite(calibration).all():
        raise ValueError("scores must be non-empty and finite")
    if not np.isfinite(values).all():
        raise ValueError("new_scores must be finite")
    below = np.searchsorted(calibration, values, side="left")
    equal = np.searchsorted(calibration, values, side="right") - below
    draws = np.random.default_rng(random_state).uniform(size=values.shape)
    return (below + draws * (equal + 1)) / (calibration.size + 1)


class ConformalDistributionRegressor(RegressorMixin, BaseEstimator):
    """Split conformal predictive distribution around a point model.

    Parameters
    ----------
    estimator : estimator
        Unfitted point regressor that takes the pre-release feature frame
        and the modelling-scale target.
    scale_estimator : estimator, optional
        Unfitted regressor of the absolute residual, as for
        :class:`vgsales.models.normalized.NormalizedConformalRegressor`.
        When None the scores are the signed residuals.
    n_levels : int, default 19
        Number :math:`K` of levels :math:`k / (K + 1)` of the returned grid,
        which must contain :math:`\\alpha / 2`, 1/2 and
        :math:`1 - \\alpha / 2`.
    alpha : float, default 0.1
        Nominal miscoverage of the central interval read from the grid.
    calibration_years : int, default 2
        Number of latest release years of the training rows that form the
        calibration set.
    scale_folds : int or None, default 3
        Title folds of the cross-fitted residuals of the scale target.
    scale_floor : float, default 0.05
        Lower bound of the scale as a fraction of the mean absolute
        residual of the proper training set.
    random_state : int, optional
        Seed of the uniform draws of the randomized PIT.
    tail : {"pareto", "exponential"}, optional
        Tail model of the exceedance probabilities beyond the largest score.
        When None they are constant.
    tail_share : float, default 0.1
        Share of the scores to which the tail model is fitted.
    scale_link : {"identity", "log"}, default "identity"
        Link of the scale model, as for
        :class:`vgsales.models.normalized.NormalizedConformalRegressor`.

    Attributes
    ----------
    conformal_ : SplitConformalRegressor
        Fitted split or normalized conformal model that holds the point
        model and, with a scale model, the scale.
    estimator_ : estimator
        Point model fitted on the proper training set.
    scores_ : numpy.ndarray
        Sorted signed scores :math:`e_{(1)} \\le \\dots \\le e_{(n)}` of the
        calibration rows.
    levels_ : tuple of float
        Grid levels.
    ranks_ : numpy.ndarray of int
        Rank in ``scores_`` of the score of each grid quantile.
    interval_index_ : tuple of int
        Positions in ``levels_`` of the lower bound, the median and the
        upper bound.
    n_calibration_ : int
        Number of calibration rows :math:`n`.
    tail_ : ParetoTail or None
        Generalized Pareto tail of the scores, with the mean excess of the
        exponential one; None without a tail model.
    tail_floored_share_ : float
        Share of the scores above the threshold of the tail whose predicted
        scale lies at its floor; NaN without a tail or a scale model.
    """

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        scale_estimator: BaseEstimator | None = None,
        n_levels: int = 19,
        alpha: float = 0.1,
        calibration_years: int = 2,
        scale_folds: int | None = 3,
        scale_floor: float = 0.05,
        random_state: int | None = None,
        tail: str | None = None,
        tail_share: float = 0.1,
        scale_link: str = IDENTITY_LINK,
    ) -> None:
        self.estimator = estimator
        self.scale_estimator = scale_estimator
        self.n_levels = n_levels
        self.alpha = alpha
        self.calibration_years = calibration_years
        self.scale_folds = scale_folds
        self.scale_floor = scale_floor
        self.random_state = random_state
        self.tail = tail
        self.tail_share = tail_share
        self.scale_link = scale_link

    def _make_conformal(self) -> SplitConformalRegressor:
        if self.scale_estimator is None:
            return SplitConformalRegressor(
                self.estimator,
                alpha=self.alpha,
                calibration_years=self.calibration_years,
            )
        return NormalizedConformalRegressor(
            self.estimator,
            self.scale_estimator,
            alpha=self.alpha,
            calibration_years=self.calibration_years,
            scale_folds=self.scale_folds,
            scale_floor=self.scale_floor,
            scale_link=self.scale_link,
        )

    def fit(self, X: pd.DataFrame, y: ArrayLike) -> ConformalDistributionRegressor:
        """Fit the point model on the earlier years and score the latest ones.

        Parameters
        ----------
        X : pandas.DataFrame
            Pre-release feature frame with the ``release_year`` column.
        y : array-like of float
            Target on the modelling scale.

        Returns
        -------
        ConformalDistributionRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If the grid lacks the interval levels, the calibration set has
            fewer rows than the grid has levels, or the tail model is unknown
            or cannot be fitted.
        """
        if self.tail is not None and self.tail not in TAIL_MODELS:
            raise ValueError(
                f"tail must be None or one of {TAIL_MODELS}, got {self.tail!r}"
            )
        if not isinstance(X, pd.DataFrame) or RELEASE_YEAR not in X.columns:
            raise ValueError(f"X must be a DataFrame with a '{RELEASE_YEAR}' column")
        self.interval_index_ = grid_interval_index(self.n_levels, self.alpha)
        levels = quantile_grid(self.n_levels)
        z = np.asarray(y, dtype=np.float64)
        conformal = self._make_conformal().fit(X, z)
        # The same deterministic split as inside the conformal model's fit.
        _, cal_idx = calibration_split(X, self.calibration_years)
        unsorted = self._standardize(conformal, X.iloc[cal_idx], z[cal_idx])
        scores = np.sort(unsorted)
        self.ranks_ = conformal_ranks(scores.size, levels)
        self.tail_ = None if self.tail is None else fit_tail(scores, self.tail_share)
        self.tail_floored_share_ = float("nan")
        if self.tail_ is not None and isinstance(
            conformal, NormalizedConformalRegressor
        ):
            largest = X.iloc[cal_idx].loc[unsorted > self.tail_.threshold]
            at_floor = conformal.predict_scale(largest) <= conformal.scale_floor_
            self.tail_floored_share_ = float(at_floor.mean())
        self.conformal_ = conformal
        self.estimator_ = conformal.estimator_
        self.scores_ = scores
        self.levels_ = tuple(float(t) for t in levels)
        self.n_calibration_ = int(scores.size)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def standardize(self, X: pd.DataFrame, z: ArrayLike) -> np.ndarray:
        """Scores :math:`(z - \\hat\\mu(x)) / \\hat\\sigma(x)` of points ``z``.

        Parameters
        ----------
        X : pandas.DataFrame
            Forecast rows.
        z : array-like of shape (n_rows,) or (n_rows, n_points)
            Points on the modelling scale.

        Returns
        -------
        numpy.ndarray
            Scores with the shape of ``z``.
        """
        check_is_fitted(self, "scores_")
        points = np.asarray(z, dtype=np.float64)
        if points.ndim not in (1, 2) or points.shape[0] != len(X):
            raise ValueError("z must have one row per row of X")
        shape = (-1,) + (1,) * (points.ndim - 1)
        center = self.conformal_.predict(X).reshape(shape)
        return (points - center) / self.predict_scale(X).reshape(shape)

    @property
    def served_tail(self) -> ParetoTail | None:
        """Tail used by :meth:`predict_cdf`, with zero shape if exponential."""
        check_is_fitted(self, "scores_")
        if self.tail_ is None or self.tail == PARETO:
            return self.tail_
        return self.tail_.exponential()

    @staticmethod
    def _scale(conformal: SplitConformalRegressor, X: pd.DataFrame) -> np.ndarray:
        if isinstance(conformal, NormalizedConformalRegressor):
            return conformal.predict_scale(X)
        return np.ones(len(X))

    def _standardize(
        self, conformal: SplitConformalRegressor, X: pd.DataFrame, z: np.ndarray
    ) -> np.ndarray:
        return (z - conformal.predict(X)) / self._scale(conformal, X)

    def predict_scale(self, X: pd.DataFrame) -> np.ndarray:
        """Scale :math:`\\hat\\sigma(x)` of each row, one without a scale model."""
        check_is_fitted(self, "conformal_")
        return self._scale(self.conformal_, X)

    def predict_quantile_grid(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Grid levels and the conformal quantiles of each row.

        Returns
        -------
        levels : numpy.ndarray of shape (n_levels,)
            The grid levels.
        quantiles : numpy.ndarray of shape (n_rows, n_levels)
            Quantiles on the modelling scale, non-decreasing within each row.
        """
        check_is_fitted(self, "scores_")
        center = self.conformal_.predict(X)
        scale = self.predict_scale(X)
        offsets = self.scores_[self.ranks_ - 1]
        quantiles = center[:, None] + scale[:, None] * offsets[None, :]
        return np.asarray(self.levels_, dtype=np.float64), quantiles

    def predict_cdf(self, X: pd.DataFrame, z: ArrayLike) -> np.ndarray:
        """Predictive distribution function of each row at ``z``.

        Parameters
        ----------
        X : pandas.DataFrame
            Forecast rows.
        z : array-like of shape (n_rows,) or (n_rows, n_points)
            Points on the modelling scale.

        Returns
        -------
        numpy.ndarray
            With the shape of ``z``: :math:`(i + 1/2) / (n + 1)` for a score
            with :math:`i` calibration scores below it, the midpoint of the
            range :math:`[i / (n + 1), (i + 1) / (n + 1)]` of the conformal
            distribution, and the midpoint of the jump at a calibration score.
            Beyond the largest score the tail model replaces the midpoint.
        """
        scores = self.standardize(X, z)
        below = np.searchsorted(self.scores_, scores, side="left")
        up_to = np.searchsorted(self.scores_, scores, side="right")
        cdf = (below + up_to + 1.0) / (2.0 * (self.n_calibration_ + 1.0))
        tail = self.served_tail
        if tail is not None:
            beyond = scores > self.scores_[-1]
            cdf[beyond] = 1.0 - tail.sf_beyond_maximum(scores[beyond])
        return cdf

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict the conformal median on the modelling scale."""
        _, quantiles = self.predict_quantile_grid(X)
        return quantiles[:, self.interval_index_[1]]

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper bounds of the central interval on the modelling scale."""
        _, quantiles = self.predict_quantile_grid(X)
        lower, _, upper = self.interval_index_
        return quantiles[:, lower], quantiles[:, upper]

    def predict_pit(self, X: pd.DataFrame, y: ArrayLike) -> np.ndarray:
        """Randomized PIT of observed modelling-scale targets.

        Parameters
        ----------
        X : pandas.DataFrame
            Forecast rows.
        y : array-like of float
            Observed targets on the modelling scale.

        Returns
        -------
        numpy.ndarray
            PIT values in (0, 1), uniform under exchangeability of the
            calibration and forecast rows.
        """
        check_is_fitted(self, "scores_")
        z = np.asarray(y, dtype=np.float64)
        if z.shape != (len(X),):
            raise ValueError(f"y must hold {len(X)} values")
        new_scores = self.standardize(X, z)
        return conformal_pit(self.scores_, new_scores, self.random_state)

    def interval_diagnostics(self, X: pd.DataFrame) -> dict[str, float]:
        """Diagnostics of the calibration scores and of the scale.

        Returns
        -------
        dict of str to float
            ``n_calibration``; ``median_offset``, the median score by which
            the median is shifted from the point forecast, in units of the
            scale; ``quartile_skewness``,
            :math:`(e_{3/4} + e_{1/4} - 2 e_{1/2}) / (e_{3/4} - e_{1/4})` of
            the conformal quartiles of the scores, zero for a symmetric
            distribution and NaN when the quartiles coincide; and, with a
            scale model, the diagnostics of the normalized model for the
            batch ``X``.
        """
        check_is_fitted(self, "scores_")
        q1, q2, q3 = self.scores_[conformal_ranks(self.n_calibration_, QUARTILES) - 1]
        spread = q3 - q1
        skewness = (q3 + q1 - 2.0 * q2) / spread if spread > 0 else float("nan")
        method = getattr(self.conformal_, "interval_diagnostics", None)
        base = {} if method is None else dict(method(X))
        return {
            "n_calibration": float(self.n_calibration_),
            "median_offset": float(q2),
            "quartile_skewness": float(skewness),
            **base,
        }
