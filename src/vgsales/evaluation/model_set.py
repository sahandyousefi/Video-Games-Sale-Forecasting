r"""Model confidence set over title groups.

Picking the model with the lowest out-of-fold score ignores that several
models can be equally good within sampling error. The model confidence set
(Hansen et al., 2011) is the set of models that contains the best one with
probability at least :math:`1 - \alpha` asymptotically: a wide set says that
the data do not separate the models, and a single model that they do.

Let :math:`L_{im}` be the loss of model :math:`m` on out-of-fold row
:math:`i`, with mean :math:`\bar L_m`. For a set of models :math:`\mathcal{M}`
the loss of each model relative to the set is

.. math::

    \bar d_m = \bar L_m - \frac{1}{|\mathcal{M}|}
        \sum_{l \in \mathcal{M}} \bar L_l, \qquad
    t_m = \frac{\bar d_m}{\sqrt{\widehat{\operatorname{Var}}(\bar d_m)}},

and the hypothesis that all models of the set have the same expected loss is
tested with :math:`T_{\max} = \max_{m \in \mathcal{M}} t_m`. If it is rejected
at level :math:`\alpha`, the model with the largest :math:`t_m` is removed and
the test is repeated on the remaining models; the set at which the test no
longer rejects is the model confidence set.

The variances and the distribution of :math:`T_{\max}` under the hypothesis
come from a bootstrap. The rows of one title are its releases on several
platforms and share its appeal, so whole title groups are resampled, as in
:mod:`vgsales.evaluation.bootstrap`. With multiplicities :math:`c_g` of the
groups in replicate :math:`b`, the mean losses are :math:`\bar L^*_{bm} =
\sum_g c_g S_{gm} / \sum_g c_g n_g`, with :math:`S_{gm}` the summed losses and
:math:`n_g` the number of rows of group :math:`g`, and

.. math::

    \widehat{\operatorname{Var}}(\bar d_m) = \frac{1}{B} \sum_{b=1}^{B}
        (\bar d^*_{bm} - \bar d_m)^2, \qquad
    T^*_b = \max_{m \in \mathcal{M}} \frac{\bar d^*_{bm} - \bar d_m}
        {\sqrt{\widehat{\operatorname{Var}}(\bar d_m)}} .

The p-value of a step is the share of replicates with :math:`T^*_b \ge
T_{\max}`. All models are scored on the same replicates and the same
replicates serve every step. The elimination runs to the last model, and the
p-value :math:`\hat p_m` of a model is the largest p-value of the steps up to
its removal, 1 for the last one. Model :math:`m` belongs to the set at level
:math:`1 - \alpha` if and only if :math:`\hat p_m \ge \alpha`, so one run gives
the set at every level.

The losses are the squared or absolute errors of the out-of-fold forecasts
(:func:`point_losses`), whose mean is the pooled metric or its square, or the
interval scores of the out-of-fold intervals (:func:`interval_losses`). The
order of the models is therefore that of the pooled metric.

The bootstrap describes the sampling of titles given the fitted fold models
and the release years of the folds. It leaves out the variation of the fits
and the shocks shared by the releases of one year, so the set is too small
when the ranking of the models changes from year to year. The per-fold tests
of :mod:`vgsales.evaluation.significance` look at that variation, with the
power that a few folds allow. The distribution of the maximum over models that
are nearly equal is approximated only in large samples.

References
----------
Hansen, P. R., Lunde, A. and Nason, J. M. (2011). The model confidence set.
Econometrica, 79(2), 453-497.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from vgsales.evaluation.bootstrap import group_codes
from vgsales.evaluation.cv import CVResult, check_same_folds
from vgsales.evaluation.intervals import log_interval_scores
from vgsales.evaluation.metrics import PRIMARY_METRIC, row_losses

if TYPE_CHECKING:
    from vgsales.evaluation.interval_cv import IntervalCVResult

MODEL_SET_COLUMNS: Final = (
    "mean_loss",
    "relative_loss",
    "statistic",
    "step",
    "step_p_value",
    "p_value",
    "in_set",
)


@dataclass(frozen=True)
class ModelConfidenceSet:
    """Outcome of the sequential elimination.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per model, indexed by ``model`` in increasing order of the
        mean loss, with the columns of :data:`MODEL_SET_COLUMNS`: the mean
        loss, its ratio to the lowest mean loss, the statistic :math:`t_m` and
        the p-value of the step at which the model was removed, the number of
        that step, the p-value of the model and whether it belongs to the set.
        A statistic is infinite when a model is worse than the average of its
        set by the same amount on every row. The last model has no statistic
        and no p-value of its step.
    alpha : float
        One minus the confidence level of the set.
    n_rows, n_groups, n_resamples : int
        Out-of-fold rows, title groups and bootstrap replicates.
    metric : str
        Name of the metric the losses belong to.
    """

    table: pd.DataFrame
    alpha: float
    n_rows: int
    n_groups: int
    n_resamples: int
    metric: str = "loss"

    @property
    def members(self) -> tuple[str, ...]:
        """Models of the set, from the lowest mean loss."""
        return tuple(self.table.index[self.table["in_set"]])


def _check_losses(losses: pd.DataFrame | Mapping[str, ArrayLike]) -> pd.DataFrame:
    frame = pd.DataFrame(losses)
    if frame.shape[1] < 2:
        raise ValueError("a model confidence set needs at least two models")
    if not frame.columns.is_unique:
        raise ValueError("model names must be distinct")
    if frame.empty or not np.isfinite(frame.to_numpy(dtype=np.float64)).all():
        raise ValueError("losses must be non-empty and finite")
    return frame.astype(np.float64)


def _bootstrap_means(
    losses: np.ndarray,
    codes: np.ndarray,
    n_groups: int,
    n_resamples: int,
    seed: int | None,
) -> np.ndarray:
    """Mean loss of every model in every replicate, by resampling groups."""
    sizes = np.bincount(codes, minlength=n_groups).astype(np.float64)
    sums = np.zeros((n_groups, losses.shape[1]))
    np.add.at(sums, codes, losses)
    uniform = np.full(n_groups, 1.0 / n_groups)
    rng = np.random.default_rng(seed)
    means = np.empty((n_resamples, losses.shape[1]))
    for b in range(n_resamples):
        counts = rng.multinomial(n_groups, uniform)
        means[b] = counts @ sums / (counts @ sizes)
    return means


def _elimination_step(
    means: np.ndarray, replicates: np.ndarray
) -> tuple[int, float, float]:
    """Position, statistic and p-value of the worst model of one set."""
    relative = means - means.mean()
    deviations = replicates - replicates.mean(axis=1, keepdims=True) - relative
    scale = np.sqrt(np.mean(deviations**2, axis=0))
    # Values below rounding error are zero: models with equal forecasts, or
    # losses that differ by the same amount on every row.
    rounding = 1e-12 * float(np.abs(means).max())
    relative[np.abs(relative) <= rounding] = 0.0
    varies = scale > rounding
    statistics = np.where(relative == 0.0, 0.0, np.copysign(np.inf, relative))
    statistics[varies] = relative[varies] / scale[varies]
    standardized = np.zeros_like(deviations)
    standardized[:, varies] = deviations[:, varies] / scale[varies]
    worst = int(np.argmax(statistics))
    observed = float(statistics[worst])
    return worst, observed, float(np.mean(standardized.max(axis=1) >= observed))


def model_confidence_set(
    losses: pd.DataFrame | Mapping[str, ArrayLike],
    groups: ArrayLike,
    *,
    alpha: float = 0.1,
    n_resamples: int = 2000,
    seed: int | None = 0,
    metric: str = "loss",
) -> ModelConfidenceSet:
    """Model confidence set from the losses of several models on the same rows.

    Parameters
    ----------
    losses : pandas.DataFrame or mapping of str to array-like
        One column of row losses per model, lower is better.
    groups : array-like
        Title group of every row; rows of a group are resampled together.
    alpha : float, default 0.1
        One minus the confidence level of the set.
    n_resamples : int, default 2000
        Number of bootstrap replicates.
    seed : int or None, default 0
        Seed of the resampling.
    metric : str, default "loss"
        Name of the metric the losses belong to, kept in the result.

    Returns
    -------
    ModelConfidenceSet
        Order of elimination, p-values and members of the set.

    Raises
    ------
    ValueError
        If there are fewer than two models or groups, a loss is not finite,
        the groups are misaligned or a setting is out of range.
    """
    frame = _check_losses(losses)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha}")
    if n_resamples < 2:
        raise ValueError(f"n_resamples must be at least 2, got {n_resamples}")
    values = frame.to_numpy()
    codes, n_groups = group_codes(groups, len(frame))
    means = values.mean(axis=0)
    lowest = float(means.min())
    replicates = _bootstrap_means(values, codes, n_groups, n_resamples, seed)

    names = [str(name) for name in frame.columns]
    remaining = list(range(len(names)))
    records: dict[str, dict[str, float | int | bool]] = {}
    p_value = 0.0
    for step in range(1, len(names) + 1):
        if len(remaining) == 1:
            position, statistic, step_p, p_value = 0, np.nan, np.nan, 1.0
        else:
            position, statistic, step_p = _elimination_step(
                means[remaining], replicates[:, remaining]
            )
            p_value = max(p_value, step_p)
        model = remaining.pop(position)
        records[names[model]] = {
            "mean_loss": float(means[model]),
            "relative_loss": float(means[model]) / lowest if lowest > 0.0 else np.nan,
            "statistic": statistic,
            "step": step,
            "step_p_value": step_p,
            "p_value": p_value,
            "in_set": bool(p_value >= alpha),
        }
    table = pd.DataFrame.from_dict(records, orient="index")
    table.index.name = "model"
    table = table.loc[names, list(MODEL_SET_COLUMNS)]
    return ModelConfidenceSet(
        table=table.sort_values("mean_loss", kind="stable"),
        alpha=float(alpha),
        n_rows=len(frame),
        n_groups=n_groups,
        n_resamples=int(n_resamples),
        metric=metric,
    )


def point_losses(
    results: Mapping[str, CVResult], metric: str = PRIMARY_METRIC
) -> pd.DataFrame:
    """Out-of-fold losses of several models on the same rows.

    Parameters
    ----------
    results : mapping of str to CVResult
        Cross-validation results computed on the same folds.
    metric : str, default "rmsle"
        Name from :data:`vgsales.evaluation.metrics.ROW_LOSS_METRICS`.

    Returns
    -------
    pandas.DataFrame
        One column per model, indexed by the labels of the validation rows.
    """
    check_same_folds(results)
    return pd.DataFrame(
        {
            name: pd.Series(
                row_losses(
                    result.predictions["y_true"], result.predictions["y_pred"], metric
                ),
                index=result.predictions.index,
            )
            for name, result in results.items()
        }
    )


def interval_losses(results: Mapping[str, IntervalCVResult]) -> pd.DataFrame:
    """Out-of-fold interval scores of several methods on the ``log1p`` scale.

    Parameters
    ----------
    results : mapping of str to IntervalCVResult
        Interval results computed on the same folds at the same level.

    Returns
    -------
    pandas.DataFrame
        One column per method, indexed by the labels of the validation rows.
    """
    check_same_folds(results)
    columns = {}
    for name, result in results.items():
        rows = result.predictions
        scores = log_interval_scores(
            rows["y_true"], rows["lower"], rows["upper"], result.alpha
        )
        columns[name] = pd.Series(scores, index=rows.index)
    return pd.DataFrame(columns)
