r"""Weighted split conformal intervals under covariate shift.

Split conformal intervals (:mod:`vgsales.models.conformal`) assume that the
calibration rows and the rows to forecast are exchangeable. Releases of the
forecast years differ in their attributes from those of the calibration
years: the platform mix moves to a new console generation, the platforms
get younger and the share of ports changes. Under covariate shift the
distribution of the attributes :math:`x` changes from :math:`P_{cal}` to
:math:`P_{new}` while the distribution of :math:`z` given :math:`x` stays the
same. Tibshirani et al. (2019) show that weighting the calibration scores by
the likelihood ratio :math:`w(x) = dP_{new} / dP_{cal}(x)` restores the
guarantee. With calibration scores :math:`s_1, \dots, s_n` and

.. math::

    p_i(x) = \frac{w(x_i)}{\sum_{j=1}^{n} w(x_j) + w(x)}, \qquad
    p_{n+1}(x) = \frac{w(x)}{\sum_{j=1}^{n} w(x_j) + w(x)},

let :math:`\hat q(x)` be the :math:`1 - \alpha` quantile of the distribution
:math:`\sum_{i} p_i(x)\, \delta_{s_i} + p_{n+1}(x)\, \delta_{+\infty}`. The
interval :math:`[\hat\mu(x) - \hat q(x), \hat\mu(x) + \hat q(x)]` covers
:math:`z` with probability at least :math:`1 - \alpha` when :math:`w` is the
true likelihood ratio. Equal weights give the split conformal quantile.

The likelihood ratio is estimated with a probabilistic classifier that
separates calibration rows (:math:`C = 0`) from forecast rows
(:math:`C = 1`). By Bayes' rule,

.. math::

    \hat w(x) = \frac{\hat P(C = 1 \mid x)}{\hat P(C = 0 \mid x)}
        \cdot \frac{n_{cal}}{n_{new}}.

The default classifier is an L2-penalised logistic regression on one-hot
console and genre and on standardised numeric attributes with missingness
indicators. The release year is left out: it separates the two sets by
construction, which would give degenerate weights, and the shift of interest
lies in the attributes of the releases rather than in the calendar.
Probabilities are clipped to :math:`[c, 1 - c]` so that no row receives an
unbounded weight.

The rows passed to :meth:`WeightedConformalRegressor.predict_interval` form
the forecast batch, and the classifier is refitted on every batch, so the
interval of a row depends on the batch it is forecast with. Batches smaller
than ``min_batch`` rows receive equal weights, that is the split conformal
interval. When :math:`p_{n+1}(x) > \alpha` the quantile is infinite; such
rows receive the largest calibration score instead, which keeps the bounds
finite but voids the guarantee for them, and
:meth:`WeightedConformalRegressor.unbounded` reports them. The Kish
effective size of the calibration weights measures how many calibration rows
the weighted quantile rests on.
:meth:`WeightedConformalRegressor.interval_diagnostics` returns both for one
batch, and the cross-validation runner of
:mod:`vgsales.evaluation.interval_cv` records them for every fold.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from vgsales.models.conformal import SplitConformalRegressor, _check_alpha
from vgsales.models.weighting import effective_sample_size

SHIFT_CATEGORICAL: Final = ("console", "genre")
SHIFT_NUMERIC: Final = (
    "release_month",
    "platform_age_years",
    "n_platforms",
    "is_port",
    "critic_score",
    "critic_missing",
)
DIAGNOSTICS: Final = ("n_calibration", "calibration_ess", "unbounded_share")
_MISSING: Final = "missing"


def _as_labels(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame.astype(object)
    return values.where(values.notna(), _MISSING).astype(str)


def l2_logistic_regression(C: float = 1.0) -> LogisticRegression:
    """Build an L2-penalised logistic regression from its inverse penalty.

    The fit minimises :math:`\\sum_i \\ell_i(\\beta) + \\lVert \\beta
    \\rVert^2 / (2C)`, with :math:`\\ell_i` the negative log-likelihood of row
    :math:`i`. scikit-learn 1.10 renames the argument of the penalty from ``C``
    to ``alpha`` :math:`= 1 / C` and drops ``C`` in 1.14, so the argument is
    chosen by the signature of the installed version.

    Parameters
    ----------
    C : float, default 1.0
        Inverse L2 penalty, positive.

    Returns
    -------
    sklearn.linear_model.LogisticRegression
        Unfitted classifier.

    Raises
    ------
    ValueError
        If ``C`` is not positive and finite.
    """
    if not 0.0 < C < float("inf"):
        raise ValueError(f"C must be positive and finite, got {C}")
    has_alpha = "alpha" in inspect.signature(LogisticRegression).parameters
    penalty = {"alpha": 1.0 / C} if has_alpha else {"C": C}
    # The default solver differs between versions.
    return LogisticRegression(**penalty, solver="lbfgs", max_iter=1000)


def make_domain_classifier(
    categorical: Sequence[str] = SHIFT_CATEGORICAL,
    numeric: Sequence[str] = SHIFT_NUMERIC,
    C: float = 1.0,
) -> Pipeline:
    """Build the classifier that separates calibration rows from forecast rows.

    Parameters
    ----------
    categorical : sequence of str
        One-hot encoded columns; categories unseen in a fit are ignored.
    numeric : sequence of str
        Columns imputed by their median, with missingness indicators, and
        standardised.
    C : float, default 1.0
        Inverse L2 penalty of the logistic regression.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Unfitted classifier with ``predict_proba``.
    """
    transformers = []
    if categorical:
        encode = make_pipeline(
            FunctionTransformer(_as_labels, feature_names_out="one-to-one"),
            OneHotEncoder(handle_unknown="ignore"),
        )
        transformers.append(("categorical", encode, list(categorical)))
    if numeric:
        scale = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
        )
        transformers.append(("numeric", scale, list(numeric)))
    if not transformers:
        raise ValueError("the classifier needs at least one column")
    return make_pipeline(ColumnTransformer(transformers), l2_logistic_regression(C))


def likelihood_ratios(
    classifier: BaseEstimator,
    X_cal: pd.DataFrame,
    X_new: pd.DataFrame,
    clip: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate :math:`dP_{new} / dP_{cal}` at the calibration and forecast rows.

    Parameters
    ----------
    classifier : estimator
        Unfitted probabilistic classifier; it is cloned and fitted on the
        rows of both sets with labels 0 (calibration) and 1 (forecast).
    X_cal, X_new : pandas.DataFrame
        Calibration and forecast rows.
    clip : float, default 0.01
        Probabilities are clipped to ``[clip, 1 - clip]``.

    Returns
    -------
    w_cal, w_new : numpy.ndarray
        Estimated likelihood ratios of the calibration and forecast rows.

    Raises
    ------
    ValueError
        If a set is empty or ``clip`` lies outside (0, 0.5).
    """
    if not 0.0 < clip < 0.5:
        raise ValueError(f"clip must lie in (0, 0.5), got {clip}")
    n_cal, n_new = len(X_cal), len(X_new)
    if n_cal == 0 or n_new == 0:
        raise ValueError("both the calibration and the forecast rows are needed")
    frame = pd.concat([X_cal, X_new], ignore_index=True)
    labels = np.r_[np.zeros(n_cal, dtype=int), np.ones(n_new, dtype=int)]
    model = clone(classifier).fit(frame, labels)
    proba = np.clip(model.predict_proba(frame)[:, 1], clip, 1.0 - clip)
    ratios = proba / (1.0 - proba) * (n_cal / n_new)
    return ratios[:n_cal], ratios[n_cal:]


def weighted_conformal_quantiles(
    scores: ArrayLike,
    cal_weights: ArrayLike,
    new_weights: ArrayLike,
    alpha: float,
) -> np.ndarray:
    """Return the weighted conformal quantile of every forecast row.

    Parameters
    ----------
    scores : array-like of float
        Nonconformity scores of the calibration rows.
    cal_weights : array-like of float
        Non-negative likelihood ratios of the calibration rows.
    new_weights : array-like of float
        Non-negative likelihood ratios of the forecast rows.
    alpha : float
        Nominal miscoverage in (0, 1).

    Returns
    -------
    numpy.ndarray
        Quantile of each forecast row; ``inf`` where the mass at infinity
        exceeds ``alpha``.

    Raises
    ------
    ValueError
        If the inputs are empty, misaligned, negative or not finite.
    """
    alpha = _check_alpha(alpha)
    s = np.asarray(scores, dtype=np.float64).ravel()
    w = np.asarray(cal_weights, dtype=np.float64).ravel()
    w_new = np.asarray(new_weights, dtype=np.float64).ravel()
    if s.size == 0 or s.shape != w.shape:
        raise ValueError("scores and cal_weights must be non-empty and aligned")
    for values in (s, w, w_new):
        if not np.isfinite(values).all():
            raise ValueError("scores and weights must be finite")
    if (w < 0).any() or (w_new < 0).any():
        raise ValueError("weights must be non-negative")
    order = np.argsort(s, kind="stable")
    sorted_scores, cumulative = s[order], np.cumsum(w[order])
    target = (1.0 - alpha) * (cumulative[-1] + w_new)
    # The tolerance matches the rounding of the unweighted conformal rank.
    rank = np.searchsorted(cumulative, target * (1.0 - 1e-12), side="left")
    out = np.full(w_new.size, np.inf)
    bounded = rank < s.size
    out[bounded] = sorted_scores[rank[bounded]]
    return out


class WeightedConformalRegressor(SplitConformalRegressor):
    """Split conformal intervals reweighted towards the forecast batch.

    Parameters
    ----------
    estimator : estimator
        Unfitted point regressor that takes the pre-release feature frame
        and the modelling-scale target.
    alpha : float, default 0.1
        Nominal miscoverage of the interval.
    calibration_years : int, default 2
        Number of latest release years of the training rows that form the
        calibration set.
    classifier : estimator, optional
        Unfitted probabilistic classifier of calibration against forecast
        rows; by default :func:`make_domain_classifier`.
    clip : float, default 0.01
        Clipping of the classifier probabilities.
    min_batch : int, default 10
        Smallest forecast batch whose likelihood ratios are estimated;
        smaller batches receive equal weights.

    Attributes
    ----------
    estimator_, scores_, quantile_, calibration_years_, n_train_,
    n_calibration_
        As for :class:`vgsales.models.conformal.SplitConformalRegressor`;
        ``quantile_`` is the unweighted quantile.
    calibration_X_ : pandas.DataFrame
        Attributes of the calibration rows.
    """

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        alpha: float = 0.1,
        calibration_years: int = 2,
        classifier: BaseEstimator | None = None,
        clip: float = 0.01,
        min_batch: int = 10,
    ) -> None:
        super().__init__(
            estimator=estimator, alpha=alpha, calibration_years=calibration_years
        )
        self.classifier = classifier
        self.clip = clip
        self.min_batch = min_batch

    def _calibrate(self, X: pd.DataFrame) -> None:
        if not 0.0 < self.clip < 0.5:
            raise ValueError(f"clip must lie in (0, 0.5), got {self.clip}")
        size = self.min_batch
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("min_batch must be a positive integer")
        self.calibration_X_ = X.reset_index(drop=True)

    def _classifier(self) -> BaseEstimator:
        if self.classifier is None:
            return make_domain_classifier()
        return self.classifier

    def weights(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return the likelihood ratios of the calibration rows and of ``X``.

        Batches smaller than ``min_batch`` rows receive equal weights.
        """
        check_is_fitted(self, "calibration_X_")
        n_cal = len(self.calibration_X_)
        if len(X) < self.min_batch:
            return np.ones(n_cal), np.ones(len(X))
        return likelihood_ratios(
            self._classifier(), self.calibration_X_, X, clip=self.clip
        )

    def _half_widths(self, X: pd.DataFrame) -> np.ndarray:
        w_cal, w_new = self.weights(X)
        return weighted_conformal_quantiles(self.scores_, w_cal, w_new, self.alpha)

    def unbounded(self, X: pd.DataFrame) -> np.ndarray:
        """Return whether the weighted quantile of each row of ``X`` is infinite."""
        return np.isinf(self._half_widths(X))

    def calibration_effective_size(self, X: pd.DataFrame) -> float:
        """Kish effective size of the calibration weights for the batch ``X``."""
        w_cal, _ = self.weights(X)
        return effective_sample_size(w_cal)

    def interval_diagnostics(self, X: pd.DataFrame) -> dict[str, float]:
        """Summarise the weighting of the forecast batch ``X``.

        Parameters
        ----------
        X : pandas.DataFrame
            Forecast batch, as passed to :meth:`predict_interval`.

        Returns
        -------
        dict of str to float
            The keys of :data:`DIAGNOSTICS`: the number of calibration rows,
            the Kish effective size of their weights for this batch, and the
            share of rows of ``X`` whose weighted quantile is infinite.
        """
        w_cal, w_new = self.weights(X)
        quantiles = weighted_conformal_quantiles(self.scores_, w_cal, w_new, self.alpha)
        share = float(np.isinf(quantiles).mean()) if len(X) else 0.0
        return {
            "n_calibration": float(self.n_calibration_),
            "calibration_ess": effective_sample_size(w_cal),
            "unbounded_share": share,
        }

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Weighted conformal interval of the batch ``X`` on the modelling scale.

        Rows whose weighted quantile is infinite receive the largest
        calibration score.
        """
        center = self.predict(X)
        half_width = self._half_widths(X)
        half_width = np.where(np.isinf(half_width), self.scores_.max(), half_width)
        return center - half_width, center + half_width
