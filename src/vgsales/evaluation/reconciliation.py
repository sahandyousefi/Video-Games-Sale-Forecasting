r"""Outcomes of served forecasts.

A forecast log (:mod:`vgsales.serving.forecast_log`) records what the service
returned. Once a later extract holds the sales of those releases, the log can
be scored, which measures the model as it was used: on the releases that
someone asked about, with the attributes known at the time, and by the bundle
that was served. The holdout scores of a bundle measure none of these.

**Matching.** A logged release is matched with the rows of the extract that
share its title key (:func:`vgsales.data.grouping.title_key`) and its console,
compared without case. The release date is not part of the match, because a
release can move after its forecast. Every logged forecast receives one status:

- ``absent``: the extract does not list the release;
- ``untracked``: the extract lists it without observed sales in the configured
  scope;
- ``ambiguous``: several rows with observed sales match;
- ``in_sample``: the release year is not after the fitting years of the bundle,
  so the release, or the year it came out in, may have been fitted;
- ``late``: the forecast was made after the release date, when early sales
  could be known to the caller;
- ``superseded``: a later forecast of the same release was made before its
  release date;
- ``scored``: the last forecast of the release up to its release date.

One forecast per release is scored, so that releases requested often do not
weigh more than others. ``late`` forecasts can be admitted, for example to
score a replay of past releases.

**Scores.** The point forecasts are scored as in cross-validation and the
intervals by their coverage, width and interval score, for all scored rows and
for the uncensored ones. The recorded sales of releases inside the censoring
window are a lower bound of their lifetime sales, so the miss rate is also
reported with its bounds (:mod:`vgsales.evaluation.censoring`), and the
misses are backtested in order of release date
(:mod:`vgsales.evaluation.backtest`).

**Limits.** The scored releases are not a random sample. Callers choose what to
request, and the extract tracks the sales of some releases only, mostly those
of larger titles, so the scores are conditional on both. The releases of one
year share market conditions, and the tests treat them as independent.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from vgsales.data.cleaning import normalise_text
from vgsales.data.grouping import title_key
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.dataset import Dataset
from vgsales.evaluation.backtest import backtest_intervals
from vgsales.evaluation.censoring import miss_bounds_table
from vgsales.evaluation.coverage import coverage_by
from vgsales.evaluation.intervals import interval_metrics
from vgsales.evaluation.metrics import regression_metrics

SCORED: Final = "scored"
SUPERSEDED: Final = "superseded"
LATE: Final = "late"
IN_SAMPLE: Final = "in_sample"
AMBIGUOUS: Final = "ambiguous"
UNTRACKED: Final = "untracked"
ABSENT: Final = "absent"
STATUS_ORDER: Final = (
    SCORED,
    SUPERSEDED,
    LATE,
    IN_SAMPLE,
    AMBIGUOUS,
    UNTRACKED,
    ABSENT,
)
BUNDLE_COLUMNS: Final = ("model", "interval_method", "bundle_created", "level_updates")
KEYS: Final = ("title_key", "console_key")


def row_subsets(censored: ArrayLike, minimum: int = 1) -> dict[str, np.ndarray]:
    """Masks of all rows and, when it holds ``minimum`` rows, the uncensored."""
    flag = np.asarray(censored, dtype=bool)
    subsets = {"all": np.ones(flag.size, dtype=bool)}
    if (~flag).sum() >= minimum:
        subsets["uncensored"] = ~flag
    return subsets


def subset_scores(
    y_true: ArrayLike, predictions: pd.DataFrame, censored: ArrayLike, alpha: float
) -> dict[str, dict[str, float]]:
    """Interval and point metrics of all rows and of the uncensored ones.

    Parameters
    ----------
    y_true : array-like of float
        Recorded sales in millions of units.
    predictions : pandas.DataFrame
        Columns ``prediction``, ``lower`` and ``upper``, aligned with
        ``y_true`` by position.
    censored : array-like of bool
        Right-censoring flag of every row.
    alpha : float
        Nominal miscoverage of the intervals.

    Returns
    -------
    dict of str to dict
        Metrics keyed by ``all`` and, when there are any, ``uncensored``.
    """
    sales = np.asarray(y_true, dtype=np.float64)
    scores = {}
    for subset, mask in row_subsets(censored).items():
        rows = predictions.loc[mask]
        scores[subset] = {
            **interval_metrics(sales[mask], rows["lower"], rows["upper"], alpha),
            **regression_metrics(sales[mask], rows["prediction"]),
        }
    return scores


def subset_backtests(
    y_true: ArrayLike,
    predictions: pd.DataFrame,
    censored: ArrayLike,
    order: ArrayLike,
    alpha: float,
    seed: int | None = None,
) -> pd.DataFrame:
    """Backtests of the interval misses of all and of the uncensored rows.

    Parameters
    ----------
    y_true, predictions, censored, alpha
        As for :func:`subset_scores`, with at least two rows.
    order : array-like
        Sort key of every row in time.
    seed : int, optional
        Seed of the random order of rows with equal keys.

    Returns
    -------
    pandas.DataFrame
        Fields of :class:`vgsales.evaluation.backtest.IntervalBacktest`,
        indexed by ``rows``.
    """
    sales = np.asarray(y_true, dtype=np.float64)
    key = np.asarray(order)
    rows = {}
    for subset, mask in row_subsets(censored, minimum=2).items():
        test = backtest_intervals(
            sales[mask],
            predictions["lower"].to_numpy()[mask],
            predictions["upper"].to_numpy()[mask],
            alpha,
            order=key[mask],
            seed=seed,
        )
        rows[subset] = test.to_dict()
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "rows"
    return table


def _console_key(console: pd.Series) -> pd.Series:
    return normalise_text(console).map(lambda v: v.casefold(), na_action="ignore")


def _outcomes(dataset: Dataset) -> pd.DataFrame:
    features = dataset.features
    outcomes = pd.DataFrame(
        {
            "title_key": features["title_key"],
            "console_key": _console_key(features["console"]),
            "released": dataset.release_dates,
            "sales": dataset.target,
            "censored": dataset.censored,
        }
    )
    # Missing keys would match each other in the joins below.
    return outcomes.dropna(subset=list(KEYS))


def match_outcomes(log: pd.DataFrame, dataset: Dataset) -> pd.DataFrame:
    """Join logged forecasts with the observed sales of an extract.

    Parameters
    ----------
    log : pandas.DataFrame
        Output of :func:`vgsales.serving.forecast_log.read_forecast_log`.
    dataset : Dataset
        Modelling dataset of the extract.

    Returns
    -------
    pandas.DataFrame
        The rows of ``log`` in their order with the matching keys, the
        release date ``released``, ``sales`` and ``censored`` of the one
        matching row, the number of ``matches`` with observed sales, and
        ``listed``, whether the extract lists the release at all.
    """
    rows = log.reset_index(drop=True).copy()
    rows["title_key"] = title_key(normalise_text(rows["title"]))
    rows["console_key"] = _console_key(rows["console"])
    reference = dataset.reference
    listed = pd.MultiIndex.from_arrays(
        [title_key(reference["title"]), _console_key(reference["console"])]
    )
    keys = rows[list(KEYS)]
    rows["listed"] = pd.MultiIndex.from_frame(keys).isin(listed) & keys.notna().all(
        axis=1
    )
    outcomes = _outcomes(dataset)
    sizes = outcomes.groupby(list(KEYS)).size().rename("matches").reset_index()
    rows = rows.merge(sizes, on=list(KEYS), how="left")
    rows["matches"] = rows["matches"].fillna(0).astype("int64")
    unique = outcomes.drop_duplicates(list(KEYS), keep=False)
    rows = rows.merge(unique, on=list(KEYS), how="left")
    rows["censored"] = rows["censored"].eq(True)
    return rows


def assign_status(rows: pd.DataFrame, include_late: bool = False) -> pd.Series:
    """Classify matched forecasts, see the module description.

    Parameters
    ----------
    rows : pandas.DataFrame
        Output of :func:`match_outcomes`.
    include_late : bool, default False
        Admit forecasts made after the release date.

    Returns
    -------
    pandas.Series
        Status of every row, one of :data:`STATUS_ORDER`.
    """
    made = rows["time"].dt.tz_convert(None).dt.normalize()
    checks = [
        (~rows["listed"] & rows["matches"].eq(0), ABSENT),
        (rows["matches"].eq(0), UNTRACKED),
        (rows["matches"].gt(1), AMBIGUOUS),
        (rows["released"].dt.year <= rows["last_fitting_year"], IN_SAMPLE),
    ]
    if not include_late:
        checks.append((made > rows["released"], LATE))
    status = pd.Series(
        np.select([mask for mask, _ in checks], [name for _, name in checks], ""),
        index=rows.index,
        name="status",
    )
    eligible = rows.loc[status.eq("")].sort_values("time", kind="stable")
    earlier = eligible.duplicated(list(KEYS), keep="last")
    status.loc[eligible.index] = np.where(earlier, SUPERSEDED, SCORED)
    return status


def _common_alpha(scored: pd.DataFrame) -> float:
    levels = sorted((1.0 - scored["nominal_coverage"]).round(12).unique())
    if len(levels) != 1:
        raise ValueError(
            "the scored forecasts have intervals of several nominal miscoverages "
            f"({', '.join(f'{level:g}' for level in levels)}); reconcile the "
            "records of one level at a time"
        )
    return float(levels[0])


@dataclass(frozen=True)
class Reconciliation:
    """Logged forecasts with their outcomes.

    Attributes
    ----------
    rows : pandas.DataFrame
        Output of :func:`match_outcomes` with the ``status`` of every
        forecast.
    alpha : float or None
        Nominal miscoverage of the scored intervals, None when no forecast is
        scored.
    include_late : bool
        True when forecasts made after the release date were admitted.
    """

    rows: pd.DataFrame
    alpha: float | None
    include_late: bool = False

    @property
    def scored(self) -> pd.DataFrame:
        """Rows with status ``scored``, with a fresh index."""
        return self.rows.loc[self.rows["status"].eq(SCORED)].reset_index(drop=True)

    @property
    def scored_alpha(self) -> float:
        """Nominal miscoverage of the scored intervals.

        Raises
        ------
        ValueError
            If no forecast is scored.
        """
        if self.alpha is None:
            raise ValueError("no logged forecast is scored")
        return self.alpha

    def counts(self) -> dict[str, int]:
        """Number of forecasts with every status."""
        counts = self.rows["status"].value_counts()
        return {status: int(counts.get(status, 0)) for status in STATUS_ORDER}

    def timing(self) -> dict[str, float]:
        """Lead times and moved release dates of the scored forecasts.

        Returns
        -------
        dict
            Quartiles of the days from the forecast to the release, the share
            of releases that came out on another day than the one in the
            request, and the median number of days by which those moved, in
            either direction (NaN when none moved).
        """
        scored = self.scored
        made = scored["time"].dt.tz_convert(None).dt.normalize()
        lead = (scored["released"] - made).dt.days
        delay = (scored["released"] - scored["release_date"]).dt.days
        moved = delay[delay.ne(0)]
        return {
            "lead_days_q25": float(lead.quantile(0.25)),
            "lead_days_median": float(lead.median()),
            "lead_days_q75": float(lead.quantile(0.75)),
            "moved_share": float(delay.ne(0).mean()),
            "moved_days_median": float(moved.abs().median()),
        }

    def scores(self) -> dict[str, dict[str, float]]:
        """Point and interval metrics, see :func:`subset_scores`."""
        rows = self.scored
        return subset_scores(rows["sales"], rows, rows["censored"], self.scored_alpha)

    def _intervals(self) -> tuple[pd.DataFrame, pd.Series]:
        rows = self.scored
        intervals = rows.loc[:, ["lower", "upper"]].assign(y_true=rows["sales"])
        return intervals, rows["released"].dt.year.rename(RELEASE_YEAR)

    def by_year(self) -> pd.DataFrame:
        """Coverage by release year with Wilson intervals."""
        intervals, years = self._intervals()
        return coverage_by(intervals, years, self.scored_alpha)

    def bounds(self) -> pd.DataFrame:
        """Bounds on the miss rate under right-censoring, by release year."""
        intervals, years = self._intervals()
        return miss_bounds_table(
            intervals, self.scored["censored"], years, self.scored_alpha
        )

    def backtests(self, seed: int | None = None) -> pd.DataFrame | None:
        """Backtests in order of release date, None for fewer than two rows."""
        rows = self.scored
        if len(rows) < 2:
            return None
        return subset_backtests(
            rows["sales"],
            rows,
            rows["censored"],
            rows["released"],
            self.scored_alpha,
            seed,
        )

    def by_bundle(self) -> pd.DataFrame:
        """Scores of the forecasts of every bundle and level update.

        Returns
        -------
        pandas.DataFrame
            One row per combination of :data:`BUNDLE_COLUMNS`, in order of
            creation, with the number of releases ``n``, the working level,
            ``coverage``, ``interval_score_log``, ``rmsle`` and ``mae_log``.
        """
        records = []
        for key, rows in self.scored.groupby(list(BUNDLE_COLUMNS), sort=False):
            scores = subset_scores(
                rows["sales"], rows, np.ones(len(rows), dtype=bool), self.scored_alpha
            )["all"]
            names = ("coverage", "interval_score_log", "rmsle", "mae_log")
            records.append(
                {
                    **dict(zip(BUNDLE_COLUMNS, key, strict=True)),
                    "n": len(rows),
                    "working_level": float(rows["working_level"].iloc[0]),
                    **{name: scores[name] for name in names},
                }
            )
        table = pd.DataFrame(records)
        order = ["bundle_created", "model", "level_updates"]
        return table.sort_values(order, ignore_index=True)

    def summary(self) -> Mapping[str, Any]:
        """Describe the reconciliation as plain Python types."""
        scored = self.scored
        return {
            "n_forecasts": len(self.rows),
            "status": self.counts(),
            "include_late": self.include_late,
            "alpha": self.alpha,
            "n_scored": len(scored),
            "n_censored": int(scored["censored"].sum()),
            "first_forecast": self.rows["time"].min().isoformat(),
            "last_forecast": self.rows["time"].max().isoformat(),
        }


def reconcile(
    log: pd.DataFrame, dataset: Dataset, *, include_late: bool = False
) -> Reconciliation:
    """Match a forecast log with an extract and select the scored forecasts.

    Parameters
    ----------
    log : pandas.DataFrame
        Output of :func:`vgsales.serving.forecast_log.read_forecast_log`.
    dataset : Dataset
        Modelling dataset of an extract that is later than the forecasts.
    include_late : bool, default False
        Admit forecasts made after the release date.

    Returns
    -------
    Reconciliation
        Every logged forecast with its status and outcome.

    Raises
    ------
    ValueError
        If ``log`` is empty or the scored forecasts have several nominal
        levels.
    """
    if log.empty:
        raise ValueError("the forecast log holds no forecasts")
    rows = match_outcomes(log, dataset)
    rows["status"] = assign_status(rows, include_late)
    scored = rows.loc[rows["status"].eq(SCORED)]
    alpha = None if scored.empty else _common_alpha(scored)
    return Reconciliation(rows=rows, alpha=alpha, include_late=include_late)
