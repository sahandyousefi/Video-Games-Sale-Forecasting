r"""Cross-validation of event forecasts over release-year folds.

For each expanding-window fold, every predictive distribution is fitted on
the training rows and gives the probability :math:`p_i(t) = P(y_i > t \mid
x_i)` of every validation release at each volume :math:`t`
(:mod:`vgsales.evaluation.events`). The forecasts are scored by the Brier
score and its CORP decomposition on the pooled out-of-fold rows.

The reference is ``climatology``, the share of the training rows of the fold
whose sales exceed :math:`t`. It is a forecast that could have been made at the
time, unlike the event rate of the validation rows, and gives the skill

.. math::

    \mathrm{BSS} = 1 - \frac{\mathrm{BS}}{\mathrm{BS}_{\text{climatology}}},

which is positive when the distribution improves on the past frequency. The
share of releases above a fixed volume changes between years, so climatology is
itself miscalibrated in general. Brier scores at different volumes are not
comparable, because the uncertainty term depends on the event rate, whereas the
skill is relative to climatology at the same volume.

The fold Brier scores of each distribution and of climatology are compared by
the signed-rank test of :mod:`vgsales.evaluation.significance`, which is
descriptive with few folds.

For the conformal predictive distribution with a tail model, the tail of every
fold is kept with the scores of its validation releases, from which the
generalized Pareto and the exponential tail are compared
(:mod:`vgsales.evaluation.tails`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator

from vgsales.data.splits import ExpandingWindowSplit, Fold, describe_folds
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.evaluation.cv import (
    FOLD_COLUMN,
    check_target,
    fit_fold_model,
    resolve_folds,
)
from vgsales.evaluation.events import (
    DECOMPOSITION,
    brier_decomposition,
    check_thresholds,
    consistency_band,
    exceedance_probabilities,
    reliability_curve,
)
from vgsales.evaluation.significance import signed_rank_test
from vgsales.evaluation.tails import FoldTail, TailEvaluation, fold_tail

if TYPE_CHECKING:
    from matplotlib.figure import Figure

CLIMATOLOGY: Final = "climatology"
METHOD: Final = "method"
THRESHOLD: Final = "threshold"
FORECAST_COLUMNS: Final = (
    METHOD,
    THRESHOLD,
    FOLD_COLUMN,
    RELEASE_YEAR,
    "y_true",
    "event",
    "probability",
)
SUMMARY_COLUMNS: Final = (
    "n",
    "events",
    "event_rate",
    "mean_probability",
    "brier",
    "fold_brier",
    "skill",
    *DECOMPOSITION[1:],
)
MAX_RELIABILITY_METHODS: Final = 4

_CURVE: Final = "#257de0"
_BAND: Final = "#d9d9d9"
_MUTED: Final = "#666666"
_TEXT: Final = "#191919"
_GRID: Final = "#e6e6e6"


@dataclass(frozen=True)
class EventEvaluation:
    """Out-of-fold event forecasts and their scores.

    Attributes
    ----------
    forecasts : pandas.DataFrame
        One row per method, volume and validation release, indexed by the
        labels of ``X``, with the columns of :data:`FORECAST_COLUMNS`.
    folds : pandas.DataFrame
        Year ranges and sizes of the folds.
    methods : tuple of str
        Predictive distributions, followed by :data:`CLIMATOLOGY`.
    thresholds : tuple of float
        Volumes in millions of units.
    tails : mapping of str to TailEvaluation
        Tail models by fold of the methods that have one.
    """

    forecasts: pd.DataFrame
    folds: pd.DataFrame
    methods: tuple[str, ...]
    thresholds: tuple[float, ...]
    tails: Mapping[str, TailEvaluation] = field(default_factory=dict)

    def _cell(self, method: str, threshold: float) -> pd.DataFrame:
        frame = self.forecasts
        rows = frame[(frame[METHOD] == method) & (frame[THRESHOLD] == threshold)]
        if rows.empty:
            raise ValueError(f"no forecasts of {method!r} at {threshold}")
        return rows

    def per_fold(self) -> pd.DataFrame:
        """Events, mean probability and Brier score of every fold.

        Returns
        -------
        pandas.DataFrame
            Columns ``threshold``, ``method``, ``fold``, ``n``, ``events``,
            ``mean_probability`` and ``brier``.
        """
        frame = self.forecasts
        squared = (frame["probability"] - frame["event"]) ** 2
        return (
            frame.assign(squared=squared)
            .groupby([THRESHOLD, METHOD, FOLD_COLUMN], sort=False)
            .agg(
                n=("event", "size"),
                events=("event", "sum"),
                mean_probability=("probability", "mean"),
                brier=("squared", "mean"),
            )
            .reset_index()
        )

    def summary(self) -> pd.DataFrame:
        """Pooled Brier scores with skill and decomposition.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``threshold`` and ``method``, with the columns of
            :data:`SUMMARY_COLUMNS`: the number of releases and events, the
            event rate, the mean forecast probability, the pooled Brier score,
            the mean over folds of the fold scores, the skill against
            climatology (NaN when the score of climatology is zero) and the
            CORP terms of the pooled score.
        """
        fold_means = self.per_fold().groupby([THRESHOLD, METHOD])["brier"].mean()
        records = []
        for threshold in self.thresholds:
            cells = {m: self._cell(m, threshold) for m in self.methods}
            parts = {
                m: brier_decomposition(c["probability"], c["event"])
                for m, c in cells.items()
            }
            reference = parts[CLIMATOLOGY]["brier"]
            for method, cell in cells.items():
                score = parts[method]["brier"]
                records.append(
                    {
                        THRESHOLD: threshold,
                        METHOD: method,
                        "n": len(cell),
                        "events": int(cell["event"].sum()),
                        "event_rate": float(cell["event"].mean()),
                        "mean_probability": float(cell["probability"].mean()),
                        "fold_brier": float(fold_means.loc[(threshold, method)]),
                        "skill": 1.0 - score / reference if reference else np.nan,
                        **parts[method],
                    }
                )
        table = pd.DataFrame.from_records(records).set_index([THRESHOLD, METHOD])
        return table.loc[:, list(SUMMARY_COLUMNS)]

    def paired_tests(self) -> pd.DataFrame:
        """Signed-rank tests of the fold Brier scores against climatology.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``threshold`` and ``method`` (all but climatology),
            with the number of folds, the folds on which the method scores
            better, the mean difference (method minus climatology),
            :math:`W^+`, the two-sided p-value and the smallest attainable
            p-value.
        """
        table = self.per_fold().pivot(
            index=[THRESHOLD, FOLD_COLUMN], columns=METHOD, values="brier"
        )
        records = []
        for threshold in self.thresholds:
            block = table.xs(threshold, level=THRESHOLD)
            for method in self.methods:
                if method == CLIMATOLOGY:
                    continue
                diff = (block[method] - block[CLIMATOLOGY]).to_numpy()
                test = signed_rank_test(diff)
                records.append(
                    {
                        THRESHOLD: threshold,
                        METHOD: method,
                        "n_folds": int(diff.size),
                        "n_better": int((diff < 0).sum()),
                        "mean_diff": float(diff.mean()),
                        "statistic": test.statistic,
                        "p_value": test.p_value,
                        "p_min": test.p_min,
                    }
                )
        return pd.DataFrame.from_records(records).set_index([THRESHOLD, METHOD])

    def reliability(self) -> pd.DataFrame:
        """CORP reliability curves of the distributions at every volume.

        Returns
        -------
        pandas.DataFrame
            Columns ``threshold`` and ``method`` and those of
            :data:`vgsales.evaluation.events.CURVE_COLUMNS`, one row per block.
        """
        frames = []
        for threshold in self.thresholds:
            for method in self.methods:
                if method == CLIMATOLOGY:
                    continue
                cell = self._cell(method, threshold)
                curve = reliability_curve(cell["probability"], cell["event"])
                curve.insert(0, METHOD, method)
                curve.insert(0, THRESHOLD, threshold)
                frames.append(curve)
        return pd.concat(frames, ignore_index=True)


def evaluate_events(
    distributions: Mapping[str, BaseEstimator],
    X: pd.DataFrame,
    y: ArrayLike,
    cv: ExpandingWindowSplit | Sequence[Fold],
    *,
    thresholds: Sequence[float],
) -> EventEvaluation:
    """Forecast the events :math:`y > t` on the validation rows of every fold.

    Parameters
    ----------
    distributions : mapping of str to estimator
        Unfitted interval models with a predictive distribution of ``log1p``
        sales, keyed by method name.
    X : pandas.DataFrame
        Feature frame with the ``release_year`` column.
    y : array-like of float
        Observed sales in millions of units.
    cv : ExpandingWindowSplit or sequence of Fold
        Expanding-window folds.
    thresholds : sequence of float
        Strictly increasing volumes in millions of units.

    Returns
    -------
    EventEvaluation
        Out-of-fold forecasts and their scores.

    Raises
    ------
    ValueError
        If no distribution is given, a name is reserved or a volume is
        invalid.
    TypeError
        If a model gives no predictive distribution.
    """
    if not isinstance(X, pd.DataFrame) or RELEASE_YEAR not in X.columns:
        raise ValueError(f"X must be a DataFrame with a '{RELEASE_YEAR}' column")
    if not distributions:
        raise ValueError("at least one predictive distribution is required")
    if CLIMATOLOGY in distributions:
        raise ValueError(f"the name {CLIMATOLOGY!r} is reserved for the reference")
    volumes = check_thresholds(thresholds)
    target = check_target(y, len(X))
    folds = resolve_folds(cv, X)
    frames = []
    tails: dict[str, list[FoldTail]] = {}
    for k, fold in enumerate(folds):
        X_val, y_val = X.iloc[fold.val_idx], target[fold.val_idx]
        rates = (target[fold.train_idx][:, None] > np.asarray(volumes)).mean(axis=0)
        probabilities = {}
        for name, estimator in distributions.items():
            model, _ = fit_fold_model(estimator, X, target, fold, "log1p")
            probabilities[name] = exceedance_probabilities(model, X_val, volumes)
            tail = fold_tail(k, model, X_val, y_val, volumes)
            if tail is not None:
                tails.setdefault(name, []).append(tail)
        probabilities[CLIMATOLOGY] = np.tile(rates, (len(X_val), 1))
        for name, values in probabilities.items():
            for j, volume in enumerate(volumes):
                columns = {
                    METHOD: name,
                    THRESHOLD: volume,
                    FOLD_COLUMN: k,
                    RELEASE_YEAR: X_val[RELEASE_YEAR].to_numpy(),
                    "y_true": y_val,
                    "event": (y_val > volume).astype(np.int64),
                    "probability": values[:, j],
                }
                frames.append(pd.DataFrame(columns, index=X_val.index))
    return EventEvaluation(
        forecasts=pd.concat(frames).loc[:, list(FORECAST_COLUMNS)],
        folds=describe_folds(folds),
        methods=(*distributions, CLIMATOLOGY),
        thresholds=volumes,
        tails={
            name: TailEvaluation(folds=tuple(parts), thresholds=volumes)
            for name, parts in tails.items()
        },
    )


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_MUTED)
    ax.tick_params(colors=_MUTED, labelcolor=_TEXT, labelsize=9)
    ax.grid(color=_GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_reliability_diagrams(
    evaluation: EventEvaluation,
    *,
    level: float = 0.9,
    n_resamples: int = 200,
    seed: int | None = None,
    path: str | Path | None = None,
) -> Figure:
    """Plot one CORP reliability diagram per distribution and volume.

    Parameters
    ----------
    evaluation : EventEvaluation
        Out-of-fold event forecasts of at most :data:`MAX_RELIABILITY_METHODS`
        distributions.
    level : float, default 0.9
        Pointwise level of the consistency band.
    n_resamples : int, default 200
        Resamples behind each band.
    seed : int, optional
        Seed of the resamples.
    path : str or Path, optional
        File to save the figure to.

    Returns
    -------
    matplotlib.figure.Figure
        Distributions in rows and volumes in columns. Ticks along the bottom
        and the top of a panel mark the forecasts of the releases without and
        with the event.

    Raises
    ------
    ImportError
        If matplotlib is not installed.
    ValueError
        If there are too many distributions for one figure.
    """
    try:
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
    except ImportError as error:
        raise ImportError(
            'the reliability diagrams need matplotlib: pip install "vgsales[viz]"'
        ) from error

    methods = [m for m in evaluation.methods if m != CLIMATOLOGY]
    if len(methods) > MAX_RELIABILITY_METHODS:
        raise ValueError(
            f"the figure shows at most {MAX_RELIABILITY_METHODS} distributions, got "
            f"{len(methods)}"
        )
    n_columns = len(evaluation.thresholds)
    fig = Figure(
        figsize=(2.9 * n_columns + 0.8, 2.9 * len(methods) + 1.0), layout="constrained"
    )
    axes = fig.subplots(
        len(methods), n_columns, sharex=True, sharey=True, squeeze=False
    )
    curves = evaluation.reliability()
    for i, method in enumerate(methods):
        for j, volume in enumerate(evaluation.thresholds):
            ax, cell = axes[i, j], evaluation._cell(method, volume)
            p, event = cell["probability"], cell["event"] == 1
            band = consistency_band(p, level=level, n_resamples=n_resamples, seed=seed)
            ax.fill_between(
                band["probability"], band["lower"], band["upper"], color=_BAND, lw=0
            )
            ax.plot([0, 1], [0, 1], color=_MUTED, lw=1, ls="--")
            curve = curves[(curves[METHOD] == method) & (curves[THRESHOLD] == volume)]
            ax.plot(
                curve[["forecast_low", "forecast_high"]].to_numpy().ravel(),
                np.repeat(curve["recalibrated"].to_numpy(), 2),
                color=_CURVE,
                lw=2,
            )
            ax.vlines(p[~event], -0.06, -0.02, color=_MUTED, lw=0.5, alpha=0.25)
            ax.vlines(p[event], 1.02, 1.06, color=_MUTED, lw=0.5, alpha=0.25)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.07, 1.07)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
            ax.set_title(
                f"{method}, sales > {volume:g}M", loc="left", fontsize=10, color=_TEXT
            )
            _style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Forecast probability", color=_TEXT)
    for ax in axes[:, 0]:
        ax.set_ylabel("Recalibrated probability", color=_TEXT)
    fig.legend(
        [
            Line2D([], [], color=_CURVE, lw=2),
            Patch(color=_BAND, lw=0),
            Line2D([], [], color=_MUTED, lw=1, ls="--"),
        ],
        ["Isotonic fit", f"{level:.0%} consistency band", "Calibration"],
        loc="outside lower center",
        ncols=3,
        frameon=False,
        fontsize=9,
        labelcolor=_TEXT,
    )
    if path is not None:
        fig.savefig(path, dpi=150, facecolor="white")
    return fig
