r"""Production decisions from predictive distributions, scored by their cost.

Proper scores such as the CRPS rank predictive distributions over all
quantile levels at once. A production run, an initial shipment or a
marketing budget is set at one quantity, and what matters is the cost of
that quantity once the sales are known. With demand :math:`y` (lifetime
units, millions), a quantity :math:`q`, a cost :math:`c_u` per unit of
unmet demand and a cost :math:`c_o` per unit produced and not sold, the
realized newsvendor cost is

.. math::

    C(q, y) = c_u (y - q)^+ + c_o (q - y)^+ .

Its expectation under a predictive distribution :math:`F` of :math:`y` is
minimized by the quantile of :math:`F` at the critical fractile

.. math::

    \tau = \frac{c_u}{c_u + c_o},

and :math:`C(q, y) = (c_u + c_o) \, \rho_\tau(y - q)` with the pinball
loss :math:`\rho_\tau`, so the mean cost of a quantity rule is a scaled
quantile score at level :math:`\tau` (Gneiting, 2011). Since
:math:`z = \log(1 + y)` is an increasing function of :math:`y`, the
:math:`\tau`-quantile of :math:`y` is :math:`e^{Q_z(\tau)} - 1`, with
:math:`Q_z` the quantile function of the predictive distribution on the
modelling scale.

Quantity rules
--------------
On every expanding-window fold, each rule sets one quantity per validation
release and fractile:

- a predictive distribution (``gaussian``, ``student_t``, ``recalibrated``,
  ``conformal_distribution``, ``quantile_grid``, ``mlp_quantile_grid``,
  ``mlp_mixture``, ``quantile_average``) orders
  :math:`e^{Q_z(\tau \mid x)} - 1`. Between the levels of a quantile grid
  the quantile is interpolated linearly on the modelling scale, and outside
  them it is held at the outermost level;
- ``point`` orders the point forecast :math:`e^{\hat\mu(x)} - 1` of the
  point model fitted on all training years, whatever the costs. It is the
  decision a single forecast supports;
- ``point_markup`` orders :math:`e^{\hat\mu(x) + m_\tau} - 1`, where
  :math:`m_\tau` is the
  :math:`\lceil (n + 1) \tau \rceil`-th smallest signed residual
  :math:`z_i - \hat\mu_1(x_i)` of the :math:`n` calibration rows of the
  latest training years, with :math:`\hat\mu_1` the same model fitted on the
  earlier years. It is a one-sided split conformal quantile around the point
  forecast: a margin of constant log width that depends on the costs but
  not on the release.

Quantities below zero are raised to zero. The comparison of
``point_markup`` with the distributions isolates the value of a
release-specific spread; the comparison of ``point`` with the rest isolates
the value of using the costs at all.

Scores
------
For each fractile and rule the evaluation reports the mean cost per release
on each fold and pooled over all validation releases, the cost relative to
``point``, the in-stock rate (the share of releases with
:math:`q \ge y`, which equals :math:`\tau` in expectation for a calibrated
distribution) and the ratio of the total quantity to the total demand. The
per-fold mean costs of every rule are compared with those of ``point`` by
the Wilcoxon signed-rank test of :mod:`vgsales.evaluation.significance`.
The costs are heavy tailed because unit sales are: a few large releases
account for much of the pooled cost of every rule.

Murphy diagrams
---------------
The mean cost ranks the rules under one scoring function, the pinball loss
in units. Every consistent scoring function for the :math:`\tau`-quantile
is a mixture of elementary scores indexed by a threshold :math:`\theta`,
and the mean elementary score of a rule integrates over :math:`\theta` to
its mean pinball loss, which is its mean cost divided by :math:`c_u + c_o`
(Ehm et al., 2016; :mod:`vgsales.evaluation.murphy`). At every fractile,
:meth:`DecisionEvaluation.murphy_curves` gives these curves on
``n_thresholds`` thresholds spaced evenly in :math:`\log(1 + \theta)`
between the smallest and the largest quantity or demand, and
:meth:`DecisionEvaluation.murphy_summary` compares every rule with
``point``: the shares of the thresholds at which it scores below and above
``point``, and whether either dominates the other at every threshold, which
is checked exactly at the jumps of the curves. A rule that dominates
``point`` scores no worse than ``point`` under every scoring function that
is consistent for the :math:`\tau`-quantile, not only under the linear
cost, on these releases.

References
----------
Arrow, K. J., Harris, T. and Marschak, J. (1951). Optimal inventory policy.
Econometrica, 19(3), 250-272.

Ehm, W., Gneiting, T., Jordan, A. and Krüger, F. (2016). Of quantiles and
expectiles: consistent scoring functions, Choquet representations and
forecast rankings. Journal of the Royal Statistical Society: Series B,
78(3), 505-562.

Gneiting, T. (2011). Quantiles as optimal point forecasts. International
Journal of Forecasting, 27(2), 197-207.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, clone

from vgsales.data.splits import ExpandingWindowSplit, Fold, describe_folds
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.evaluation.cv import (
    FOLD_COLUMN,
    check_target,
    fit_fold_model,
    resolve_folds,
)
from vgsales.evaluation.interval_cv import predict_log_grid
from vgsales.evaluation.murphy import (
    DOMINANCE_TOL,
    FRACTILE,
    murphy_dominance,
    murphy_table,
    murphy_thresholds,
)
from vgsales.evaluation.significance import signed_rank_test
from vgsales.models.adaptive import served_quantile
from vgsales.models.conformal import calibration_split
from vgsales.models.target import with_target_transform

POINT: Final = "point"
MARKUP: Final = "point_markup"
POINT_RULES: Final = (POINT, MARKUP)
FOLD_COLUMNS: Final = (
    "rule",
    "fractile",
    FOLD_COLUMN,
    "n",
    "cost",
    "in_stock",
    "quantity",
    "demand",
)
SUMMARY_COLUMNS: Final = (
    "underage_cost",
    "n",
    "cost",
    "fold_cost",
    "relative_cost",
    "in_stock",
    "quantity_ratio",
)
TEST_COLUMNS: Final = (
    "n_folds",
    "n_better",
    "mean_diff",
    "statistic",
    "p_value",
    "p_min",
)
MURPHY_COLUMNS: Final = (
    "share_below",
    "share_above",
    "dominates_point",
    "dominated_by_point",
    "max_excess",
    "point_max_excess",
)
N_THRESHOLDS: Final = 200


def _check_cost(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if not 0.0 < float(value) < math.inf:
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return float(value)


def critical_fractile(underage_cost: float, overage_cost: float) -> float:
    """Critical fractile :math:`c_u / (c_u + c_o)` of the newsvendor problem."""
    cu = _check_cost("underage_cost", underage_cost)
    co = _check_cost("overage_cost", overage_cost)
    return cu / (cu + co)


def newsvendor_cost(
    y_true: ArrayLike,
    quantity: ArrayLike,
    underage_cost: float,
    overage_cost: float,
) -> np.ndarray:
    """Realized cost :math:`c_u (y - q)^+ + c_o (q - y)^+` of each quantity.

    Parameters
    ----------
    y_true : array-like of float
        Observed demand.
    quantity : array-like of float
        Quantities, aligned with ``y_true``.
    underage_cost, overage_cost : float
        Positive costs per unit of unmet demand and of unsold quantity.

    Returns
    -------
    numpy.ndarray
        Cost of every quantity.
    """
    cu = _check_cost("underage_cost", underage_cost)
    co = _check_cost("overage_cost", overage_cost)
    y = np.asarray(y_true, dtype=np.float64)
    q = np.asarray(quantity, dtype=np.float64)
    if y.shape != q.shape:
        raise ValueError("y_true and quantity must have the same shape")
    return cu * np.maximum(y - q, 0.0) + co * np.maximum(q - y, 0.0)


def _interpolate(levels: np.ndarray, quantiles: np.ndarray, tau: float) -> np.ndarray:
    """Quantile at ``tau`` interpolated between grid levels, clamped at the ends."""
    if tau <= levels[0]:
        return quantiles[:, 0]
    if tau >= levels[-1]:
        return quantiles[:, -1]
    upper = int(np.searchsorted(levels, tau))
    lower = upper - 1
    weight = (tau - levels[lower]) / (levels[upper] - levels[lower])
    return (1.0 - weight) * quantiles[:, lower] + weight * quantiles[:, upper]


def log_quantiles(
    model: BaseEstimator, X: pd.DataFrame, fractiles: Sequence[float]
) -> np.ndarray:
    """Quantiles of the predictive distribution of :math:`\\log(1 + y)`.

    Parameters
    ----------
    model : estimator
        Fitted model with a quantile grid or a parametric predictive
        distribution, bare or wrapped by the target transform.
    X : pandas.DataFrame
        Forecast rows.
    fractiles : sequence of float
        Levels in (0, 1).

    Returns
    -------
    numpy.ndarray
        Array of shape ``(len(X), len(fractiles))`` on the modelling scale.

    Raises
    ------
    TypeError
        If the model gives no predictive distribution.
    """
    tau = np.asarray(fractiles, dtype=np.float64)
    grid = predict_log_grid(model, X)
    if grid is not None:
        levels, quantiles = grid
        return np.column_stack([_interpolate(levels, quantiles, t) for t in tau])
    grid = predict_log_grid(model, X, tau)
    if grid is None:
        raise TypeError(f"{type(model).__name__} gives no predictive distribution")
    return grid[1]


def markup(residuals: ArrayLike, fractile: float) -> float:
    """One-sided conformal quantile of signed log residuals at ``fractile``.

    Returns
    -------
    float
        The :math:`\\lceil (n + 1) \\tau \\rceil`-th smallest residual, with
        the rank kept within the residuals.
    """
    value, _ = served_quantile(residuals, 1.0 - fractile)
    return value


@dataclass(frozen=True)
class DecisionEvaluation:
    """Newsvendor costs of the quantity rules on the expanding-window folds.

    Attributes
    ----------
    per_fold : pandas.DataFrame
        One row per rule, fractile and fold, with the columns of
        :data:`FOLD_COLUMNS`: the number of releases, their mean cost, the
        in-stock rate and the total quantity and demand.
    quantities : pandas.DataFrame
        One row per rule, fractile and validation release, indexed by the
        labels of ``X``, with ``rule``, ``fractile``, ``fold``,
        ``release_year``, ``y_true``, ``quantity`` and ``cost``.
    markups : pandas.DataFrame
        Markup :math:`m_\\tau` of ``point_markup`` by fold and fractile, with
        the number of calibration residuals behind it.
    folds : pandas.DataFrame
        Year ranges and sizes of the folds.
    rules : tuple of str
        Quantity rules, the point rules first.
    underage_costs : tuple of float
        Costs :math:`c_u`, one per fractile.
    overage_cost : float
        Cost :math:`c_o`.
    n_thresholds : int
        Number of thresholds of the Murphy curves.
    """

    per_fold: pd.DataFrame
    quantities: pd.DataFrame
    markups: pd.DataFrame
    folds: pd.DataFrame
    rules: tuple[str, ...]
    underage_costs: tuple[float, ...]
    overage_cost: float
    n_thresholds: int = N_THRESHOLDS

    @property
    def fractiles(self) -> tuple[float, ...]:
        """Critical fractiles, in the order of :attr:`underage_costs`."""
        return tuple(
            critical_fractile(c, self.overage_cost) for c in self.underage_costs
        )

    def summary(self) -> pd.DataFrame:
        """Pooled cost, relative cost and service of every rule and fractile.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``fractile`` and ``rule``, with the columns of
            :data:`SUMMARY_COLUMNS`: the underage cost, the number of
            releases, the pooled mean cost, the mean over folds of the fold
            mean cost, the pooled cost relative to ``point``, the pooled
            in-stock rate and the total quantity over the total demand.
        """
        rows = self.quantities
        costs = dict(zip(self.fractiles, self.underage_costs, strict=True))
        records = []
        for (fractile, rule), frame in rows.groupby(["fractile", "rule"], sort=False):
            folds = self.per_fold.loc[
                (self.per_fold["fractile"] == fractile)
                & (self.per_fold["rule"] == rule)
            ]
            records.append(
                {
                    "fractile": fractile,
                    "rule": rule,
                    "underage_cost": costs[fractile],
                    "n": len(frame),
                    "cost": float(frame["cost"].mean()),
                    "fold_cost": float(folds["cost"].mean()),
                    "in_stock": float((frame["quantity"] >= frame["y_true"]).mean()),
                    "quantity_ratio": float(
                        frame["quantity"].sum() / frame["y_true"].sum()
                    ),
                }
            )
        rank = {rule: position for position, rule in enumerate(self.rules)}
        table = (
            pd.DataFrame.from_records(records)
            .sort_values(
                ["fractile", "rule"],
                key=lambda column: (
                    column.map(rank) if column.name == "rule" else column
                ),
            )
            .set_index(["fractile", "rule"])
        )
        reference = table.xs(POINT, level="rule")["cost"]
        fractile_level = table.index.get_level_values("fractile")
        table["relative_cost"] = (
            table["cost"].to_numpy() / reference.loc[fractile_level].to_numpy()
        )
        return table.loc[:, list(SUMMARY_COLUMNS)]

    def fractile_forecasts(self, fractile: float) -> tuple[np.ndarray, dict]:
        """Demand and the quantity of every rule at one fractile, row-aligned.

        Returns
        -------
        y_true : numpy.ndarray
            Demand of every validation release.
        quantities : dict of str to numpy.ndarray
            Quantity of every rule for the same releases, in the order of
            :attr:`rules`.
        """
        rows = self.quantities[self.quantities["fractile"] == fractile]
        if rows.empty:
            raise ValueError(f"no quantities at fractile {fractile}")
        reference = rows[rows["rule"] == POINT]
        quantities = {
            rule: rows.loc[rows["rule"] == rule, "quantity"]
            .reindex(reference.index)
            .to_numpy()
            for rule in self.rules
        }
        return reference["y_true"].to_numpy(), quantities

    def murphy_curves(self) -> pd.DataFrame:
        """Murphy curves of every rule at every fractile, in units.

        Returns
        -------
        pandas.DataFrame
            Long table with the columns ``fractile`` and ``threshold`` and one
            column of mean elementary scores per rule. The thresholds of a
            fractile are :attr:`n_thresholds` values spaced evenly in
            :math:`\\log(1 + \\theta)` over the range of its quantities and
            demand.
        """
        frames = []
        for fractile in self.fractiles:
            y, quantities = self.fractile_forecasts(fractile)
            thresholds = murphy_thresholds(
                np.concatenate([y, *quantities.values()]), self.n_thresholds
            )
            table = murphy_table(quantities, y, fractile, thresholds).reset_index()
            table.insert(0, FRACTILE, fractile)
            frames.append(table)
        return pd.concat(frames, ignore_index=True)

    def murphy_summary(self) -> pd.DataFrame:
        """Comparison of every rule with ``point`` over the elementary scores.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``fractile`` and ``rule`` (all rules but ``point``),
            with the columns of :data:`MURPHY_COLUMNS`: the shares of the
            thresholds of :meth:`murphy_curves` at which the rule scores
            below and above ``point``, whether the rule dominates ``point``
            and whether ``point`` dominates it at every threshold, and the
            largest excess of the rule's curve over that of ``point`` and of
            ``point`` over the rule's.
        """
        curves = self.murphy_curves()
        records = []
        for fractile in self.fractiles:
            block = curves[curves[FRACTILE] == fractile]
            y, quantities = self.fractile_forecasts(fractile)
            for rule in self.rules:
                if rule == POINT:
                    continue
                diff = (block[rule] - block[POINT]).to_numpy()
                result = murphy_dominance(
                    quantities[rule], quantities[POINT], y, fractile
                )
                records.append(
                    {
                        "fractile": fractile,
                        "rule": rule,
                        "share_below": float(np.mean(diff < -DOMINANCE_TOL)),
                        "share_above": float(np.mean(diff > DOMINANCE_TOL)),
                        "dominates_point": result.a_dominates,
                        "dominated_by_point": result.b_dominates,
                        "max_excess": result.max_excess_a,
                        "point_max_excess": result.max_excess_b,
                    }
                )
        return pd.DataFrame.from_records(records).set_index(["fractile", "rule"])

    def paired_tests(self) -> pd.DataFrame:
        """Signed-rank tests of the fold mean costs of every rule against ``point``.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``fractile`` and ``rule`` (all rules but ``point``),
            with the number of folds, the folds on which the rule costs less
            than ``point``, the mean difference of the fold mean costs (rule
            minus ``point``), :math:`W^+`, the two-sided p-value and the
            smallest attainable p-value.
        """
        table = self.per_fold.pivot_table(
            index=["fractile", FOLD_COLUMN], columns="rule", values="cost"
        )
        records = []
        for fractile in self.fractiles:
            block = table.xs(fractile, level="fractile")
            for rule in self.rules:
                if rule == POINT:
                    continue
                diff = (block[rule] - block[POINT]).to_numpy()
                test = signed_rank_test(diff)
                records.append(
                    {
                        "fractile": fractile,
                        "rule": rule,
                        "n_folds": int(diff.size),
                        "n_better": int((diff < 0).sum()),
                        "mean_diff": float(diff.mean()),
                        "statistic": test.statistic,
                        "p_value": test.p_value,
                        "p_min": test.p_min,
                    }
                )
        return pd.DataFrame.from_records(records).set_index(["fractile", "rule"])


def _check_rules(distributions: Mapping[str, BaseEstimator]) -> tuple[str, ...]:
    names = tuple(distributions)
    if not names:
        raise ValueError("at least one predictive distribution is required")
    clash = sorted(set(names) & set(POINT_RULES))
    if clash:
        raise ValueError(f"distribution names {clash} are reserved for the point rules")
    return (*POINT_RULES, *names)


def _fold_markups(
    point_estimator: BaseEstimator,
    X: pd.DataFrame,
    target: np.ndarray,
    fold: Fold,
    fractiles: Sequence[float],
    calibration_years: int,
) -> tuple[np.ndarray, int]:
    """Markups of the fractiles from out-of-sample residuals of the latest years."""
    X_train = X.iloc[fold.train_idx]
    z_train = np.log1p(target[fold.train_idx])
    early, late = calibration_split(X_train, calibration_years)
    model = with_target_transform(clone(point_estimator), "log1p")
    model.fit(X_train.iloc[early], target[fold.train_idx][early])
    residuals = z_train[late] - np.log1p(model.predict(X_train.iloc[late]))
    return np.array([markup(residuals, t) for t in fractiles]), int(late.size)


def _rule_rows(
    rule: str,
    fractiles: Sequence[float],
    log_quantity: np.ndarray,
    fold: int,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    costs: Sequence[float],
    overage_cost: float,
) -> list[pd.DataFrame]:
    frames = []
    quantity = np.maximum(np.expm1(log_quantity), 0.0)
    for j, (fractile, cu) in enumerate(zip(fractiles, costs, strict=True)):
        q = quantity[:, j]
        frames.append(
            pd.DataFrame(
                {
                    "rule": rule,
                    "fractile": fractile,
                    FOLD_COLUMN: fold,
                    RELEASE_YEAR: X_val[RELEASE_YEAR].to_numpy(),
                    "y_true": y_val,
                    "quantity": q,
                    "cost": newsvendor_cost(y_val, q, cu, overage_cost),
                },
                index=X_val.index,
            )
        )
    return frames


def evaluate_decisions(
    distributions: Mapping[str, BaseEstimator],
    point_estimator: BaseEstimator,
    X: pd.DataFrame,
    y: ArrayLike,
    cv: ExpandingWindowSplit | Sequence[Fold],
    *,
    underage_costs: Sequence[float] = (1.0, 3.0, 9.0),
    overage_cost: float = 1.0,
    calibration_years: int = 2,
    n_thresholds: int = N_THRESHOLDS,
) -> DecisionEvaluation:
    """Score the quantity rules by their newsvendor cost on the folds.

    Parameters
    ----------
    distributions : mapping of str to estimator
        Unfitted models with a predictive distribution of ``log1p`` sales,
        for example the ``gaussian``, ``student_t`` and ``quantile_grid``
        interval methods, keyed by rule name.
    point_estimator : estimator
        Unfitted point model of the ``point`` and ``point_markup`` rules,
        fitted on the ``log1p`` scale.
    X : pandas.DataFrame
        Feature frame with the ``release_year`` column.
    y : array-like of float
        Observed sales on the original scale.
    cv : ExpandingWindowSplit or sequence of Fold
        Expanding-window folds.
    underage_costs : sequence of float, default (1.0, 3.0, 9.0)
        Costs :math:`c_u`, one critical fractile each.
    overage_cost : float, default 1.0
        Cost :math:`c_o`.
    calibration_years : int, default 2
        Latest training years whose residuals set the markup of
        ``point_markup``.
    n_thresholds : int, default 200
        Number of thresholds of the Murphy curves, at least 2.

    Returns
    -------
    DecisionEvaluation
        Costs by fold and by release.

    Raises
    ------
    ValueError
        If a cost is invalid, two underage costs give the same fractile, a
        rule name is reserved or a training window is too short for the
        calibration years.
    TypeError
        If a model gives no predictive distribution.
    """
    if not isinstance(X, pd.DataFrame) or RELEASE_YEAR not in X.columns:
        raise ValueError(f"X must be a DataFrame with a '{RELEASE_YEAR}' column")
    rules = _check_rules(distributions)
    costs = tuple(_check_cost("underage_cost", c) for c in underage_costs)
    co = _check_cost("overage_cost", overage_cost)
    if not costs:
        raise ValueError("at least one underage cost is required")
    if len(set(costs)) != len(costs):
        raise ValueError(f"underage_costs has duplicates: {costs}")
    fractiles = [critical_fractile(c, co) for c in costs]
    if isinstance(n_thresholds, bool) or not isinstance(n_thresholds, int):
        raise TypeError(f"n_thresholds must be an integer, got {n_thresholds!r}")
    if n_thresholds < 2:
        raise ValueError(f"n_thresholds must be >= 2, got {n_thresholds}")
    target = check_target(y, len(X))
    folds = resolve_folds(cv, X)
    frames: list[pd.DataFrame] = []
    markups = []
    for k, fold in enumerate(folds):
        X_val, y_val = X.iloc[fold.val_idx], target[fold.val_idx]
        point, _ = fit_fold_model(point_estimator, X, target, fold, "log1p")
        center = np.log1p(point.predict(X_val))
        margins, n_calibration = _fold_markups(
            point_estimator, X, target, fold, fractiles, calibration_years
        )
        markups += [
            {FOLD_COLUMN: k, "fractile": t, "markup": m, "n_calibration": n_calibration}
            for t, m in zip(fractiles, margins, strict=True)
        ]
        logs = {
            POINT: np.repeat(center[:, None], len(fractiles), axis=1),
            MARKUP: center[:, None] + margins[None, :],
        }
        for name, estimator in distributions.items():
            model, _ = fit_fold_model(estimator, X, target, fold, "log1p")
            logs[name] = log_quantiles(model, X_val, fractiles)
        for rule in rules:
            frames += _rule_rows(
                rule, fractiles, logs[rule], k, X_val, y_val, costs, co
            )
    quantities = pd.concat(frames)
    per_fold = (
        quantities.assign(in_stock=quantities["quantity"] >= quantities["y_true"])
        .groupby(["rule", "fractile", FOLD_COLUMN], sort=False)
        .agg(
            n=("cost", "size"),
            cost=("cost", "mean"),
            in_stock=("in_stock", "mean"),
            quantity=("quantity", "sum"),
            demand=("y_true", "sum"),
        )
        .reset_index()
        .loc[:, list(FOLD_COLUMNS)]
    )
    return DecisionEvaluation(
        per_fold=per_fold,
        quantities=quantities,
        markups=pd.DataFrame(markups),
        folds=describe_folds(folds),
        rules=rules,
        underage_costs=costs,
        overage_cost=co,
        n_thresholds=n_thresholds,
    )
