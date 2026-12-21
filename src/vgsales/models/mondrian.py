r"""Mondrian split conformal intervals calibrated within groups.

The split conformal interval of :mod:`vgsales.models.conformal` has the same
width :math:`2 \hat q` on the modelling scale for every release, and its
guarantee is marginal: it holds on average over the releases, not within a
genre or a console generation. When the residual spread differs between
groups, the interval over-covers the stable groups and under-covers the
volatile ones.

Mondrian conformal prediction (Vovk et al., 2005) fixes a taxonomy
:math:`\kappa`, here the combination of the columns ``by`` (for example
genre, or the console generation of :mod:`vgsales.data.platforms`), and
computes the conformal quantile within each category. With
:math:`\mathcal{D}_2^g` the calibration rows of category :math:`g`,
:math:`n_g = |\mathcal{D}_2^g|` and the absolute residuals
:math:`s_i = |z_i - \hat\mu(x_i)|`,

.. math::

    \hat q_g = s^{g}_{(k_g)}, \qquad
    k_g = \lceil (n_g + 1)(1 - \alpha) \rceil,

and a new row :math:`x` with :math:`\kappa(x) = g` receives
:math:`[\hat\mu(x) - \hat q_g, \hat\mu(x) + \hat q_g]`. If the calibration
rows and the new row of each category are exchangeable, the coverage holds
conditionally on the category:
:math:`P(z \in C(x) \mid \kappa(x) = g) \ge 1 - \alpha`.

Given its calibration rows, the coverage of a category's interval follows a
:math:`\mathrm{Beta}(k_g, n_g + 1 - k_g)` distribution when the scores have
no ties, with standard deviation close to
:math:`\sqrt{\alpha (1 - \alpha) / n_g}`. Small categories therefore give
unstable intervals. A category receives its own quantile only when
:math:`n_g` reaches ``min_group_size`` and the size
:math:`\lceil 1 / \alpha - 1 \rceil` that the rank :math:`k_g \le n_g`
requires. Rows of smaller categories, and of categories absent from the
calibration set, receive the pooled quantile :math:`\hat q` of all
calibration rows; for them only the marginal guarantee of the pooled
interval applies.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from vgsales.data.platforms import with_platform_columns
from vgsales.models.adaptive import served_quantile
from vgsales.models.conformal import (
    SplitConformalRegressor,
    conformal_quantile,
    min_calibration_size,
)

MISSING: Final = "missing"
SEPARATOR: Final = " / "


def category_keys(X: pd.DataFrame, by: Sequence[str]) -> np.ndarray:
    """Return the Mondrian category of each row as a string.

    Parameters
    ----------
    X : pandas.DataFrame
        Rows with the columns of ``by``; ``platform_family`` and
        ``platform_generation`` are derived from ``console`` when absent.
    by : sequence of str
        Columns whose values define the category.

    Returns
    -------
    numpy.ndarray of str
        Values of ``by`` joined by :data:`SEPARATOR`, with missing values
        written as :data:`MISSING`.

    Raises
    ------
    ValueError
        If ``by`` is empty or a column is missing.
    """
    columns = list(by)
    if not columns:
        raise ValueError("by must name at least one column")
    frame = with_platform_columns(X, columns)
    absent = sorted(set(columns) - set(frame.columns))
    if absent:
        raise ValueError(f"X is missing the grouping columns {absent}")
    parts = frame.loc[:, columns].astype(object)
    parts = parts.where(parts.notna(), MISSING).astype(str)
    keys = parts[columns[0]]
    for column in columns[1:]:
        keys = keys + SEPARATOR + parts[column]
    return keys.to_numpy(dtype=object)


class MondrianConformalRegressor(SplitConformalRegressor):
    """Split conformal intervals with a conformal quantile per category.

    Parameters
    ----------
    estimator : estimator
        Unfitted point regressor that takes the pre-release feature frame
        and the modelling-scale target.
    alpha : float, default 0.1
        Nominal miscoverage of the interval in every category.
    calibration_years : int, default 2
        Number of latest release years of the training rows that form the
        calibration set.
    by : sequence of str, default ("genre",)
        Columns that define the categories.
    min_group_size : int, default 50
        Minimum number of calibration rows for a category to receive its own
        quantile.

    Attributes
    ----------
    estimator_, scores_, calibration_years_, n_train_, n_calibration_
        As for :class:`vgsales.models.conformal.SplitConformalRegressor`.
    quantile_ : float
        Pooled conformal quantile of all calibration scores, the fallback.
    group_sizes_ : pandas.Series
        Calibration rows of every category present in the calibration set.
    group_quantiles_ : pandas.Series
        Conformal quantile of every category with enough calibration rows.
    calibration_keys_ : numpy.ndarray
        Category of every calibration row, in the order of ``scores_``.
    """

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        alpha: float = 0.1,
        calibration_years: int = 2,
        by: Sequence[str] = ("genre",),
        min_group_size: int = 50,
    ) -> None:
        super().__init__(
            estimator=estimator, alpha=alpha, calibration_years=calibration_years
        )
        self.by = by
        self.min_group_size = min_group_size

    def _check_group_params(self) -> None:
        if isinstance(self.by, str) or not list(self.by):
            raise ValueError("by must be a non-empty sequence of column names")
        size = self.min_group_size
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("min_group_size must be a positive integer")

    def categories(self, X: pd.DataFrame) -> np.ndarray:
        """Return the category of each row of ``X``."""
        return category_keys(X, self.by)

    def _calibrate(self, X: pd.DataFrame) -> None:
        keys = self.categories(X)
        sizes = pd.Series(keys).value_counts().sort_index()
        minimum = max(self.min_group_size, min_calibration_size(self.alpha))
        quantiles = {
            key: conformal_quantile(self.scores_[keys == key], self.alpha)
            for key, n in sizes.items()
            if n >= minimum
        }
        self.group_sizes_ = sizes.rename("n_calibration")
        self.group_quantiles_ = pd.Series(quantiles, dtype=np.float64, name="quantile")
        self.calibration_keys_ = keys

    def fit(self, X: pd.DataFrame, y: ArrayLike) -> MondrianConformalRegressor:
        """Fit the point model and calibrate the pooled and category quantiles.

        Parameters
        ----------
        X : pandas.DataFrame
            Pre-release feature frame with ``release_year`` and the columns
            of ``by`` (or ``console`` for the derived platform columns).
        y : array-like of float
            Target on the modelling scale.

        Returns
        -------
        MondrianConformalRegressor
            The fitted estimator.
        """
        self._check_group_params()
        # Fails on missing grouping columns before the point model is fitted.
        category_keys(X.head(1), self.by)
        super().fit(X, y)
        return self

    def interval_quantiles(self, X: pd.DataFrame) -> np.ndarray:
        """Return the conformal quantile applied to each row of ``X``."""
        check_is_fitted(self, "group_quantiles_")
        keys = pd.Series(self.categories(X))
        own = keys.map(self.group_quantiles_).to_numpy(dtype=np.float64)
        return np.where(np.isnan(own), self.quantile_, own)

    def calibrated(self, X: pd.DataFrame) -> np.ndarray:
        """Return whether each row of ``X`` has its category's own quantile."""
        check_is_fitted(self, "group_quantiles_")
        return (
            pd.Series(self.categories(X)).isin(self.group_quantiles_.index).to_numpy()
        )

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper bounds on the modelling scale."""
        center = self.predict(X)
        half_width = self.interval_quantiles(X)
        return center - half_width, center + half_width

    def at_level(self, level: float) -> MondrianConformalRegressor:
        """Copy of the fitted model whose intervals use a working level.

        The pooled quantile and the quantile of every category that has its
        own are recomputed at ``level``; the categories with their own
        quantile stay those of the fit. One working level is shared by all
        categories, so it corrects the marginal coverage, not the coverage
        within a category.

        Raises
        ------
        ValueError
            If the model was fitted without recording the categories of its
            calibration rows.
        """
        keys = getattr(self, "calibration_keys_", None)
        if keys is None:
            raise ValueError(
                "the categories of the calibration rows were not recorded; refit "
                "the model to change its level"
            )
        model = super().at_level(level)
        quantiles = {}
        for key in self.group_quantiles_.index:
            quantiles[key], capped = served_quantile(self.scores_[keys == key], level)
            model.capped_ = model.capped_ or capped
        model.group_quantiles_ = pd.Series(quantiles, dtype=np.float64, name="quantile")
        return model

    def calibration_table(self) -> pd.DataFrame:
        """Tabulate the calibration of every category.

        Returns
        -------
        pandas.DataFrame
            One row per category of the calibration set, indexed by
            ``category``, with ``n_calibration``, ``quantile`` (the category
            quantile, or the pooled one for a fallback) and ``pooled`` (True
            for a fallback).
        """
        check_is_fitted(self, "group_quantiles_")
        own = self.group_quantiles_.reindex(self.group_sizes_.index)
        table = pd.DataFrame(
            {
                "n_calibration": self.group_sizes_.to_numpy(),
                "quantile": own.fillna(self.quantile_).to_numpy(),
                "pooled": own.isna().to_numpy(),
            },
            index=pd.Index(self.group_sizes_.index, name="category"),
        )
        return table
