"""Report of the outcomes of served forecasts.

The forecasts are joined with later sales by
:mod:`vgsales.evaluation.reconciliation`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import pandas as pd

from vgsales.evaluation.reconciliation import (
    ABSENT,
    AMBIGUOUS,
    IN_SAMPLE,
    LATE,
    SCORED,
    SUPERSEDED,
    UNTRACKED,
    Reconciliation,
)
from vgsales.evaluation.reports.bundle import BUNDLE_COLUMNS
from vgsales.evaluation.reports.common import (
    dump_json,
    header_lines,
    labelled,
    markdown_table,
    to_jsonable,
    utc_now,
    write_text,
)
from vgsales.evaluation.reports.coverage import (
    BACKTEST_TESTS,
    YEAR_COLUMNS,
    backtest_markdown,
    miss_bounds_section,
)

RECONCILIATION_JSON = "reconciliation.json"
RECONCILIATION_MARKDOWN = "reconciliation.md"
_STATUS_MEANINGS: Final = {
    SCORED: "last forecast of the release up to its release date",
    SUPERSEDED: "a later forecast of the release is scored",
    LATE: "made after the release date",
    IN_SAMPLE: "released in or before the last fitting year of the bundle",
    AMBIGUOUS: "several releases with observed sales match the title and console",
    UNTRACKED: "listed in the extract without observed sales",
    ABSENT: "not listed in the extract",
}
_RECONCILED_BUNDLE_COLUMNS: Final = (
    ("model", "Model"),
    ("interval_method", "Intervals"),
    ("bundle_created", "Bundle created"),
    ("level_updates", "Level updates"),
    ("working_level", "Working level"),
    ("n", "Releases"),
    ("coverage", "Coverage"),
    ("interval_score_log", "Interval score log"),
    ("rmsle", "RMSLE"),
    ("mae_log", "MAE log"),
)


def _timing_text(result: Reconciliation) -> str:
    timing = result.timing()
    text = (
        f"The scored forecasts were made a median of "
        f"{timing['lead_days_median']:.0f} days before the release (quartiles "
        f"{timing['lead_days_q25']:.0f} and {timing['lead_days_q75']:.0f}). "
        f"{timing['moved_share']:.0%} of the releases came out on another day than "
        "the one in the request"
    )
    if timing["moved_share"] > 0:
        text += f", by a median of {timing['moved_days_median']:.0f} days"
    text += "."
    if result.include_late:
        text += " Negative lead times belong to forecasts made after the release."
    return text


def reconciliation_markdown(
    result: Reconciliation,
    metadata: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> str:
    """Render the outcomes of served forecasts as markdown.

    Parameters
    ----------
    result : Reconciliation
        Output of :func:`vgsales.evaluation.reconciliation.reconcile`.
    metadata : mapping, optional
        As for :func:`cv_markdown`, with ``forecast_log`` (the path of the log)
        and ``n_invalid`` (its unreadable lines).
    seed : int, optional
        Seed of the order of releases with equal dates in the backtests.

    Returns
    -------
    str
        Markdown document. Without a scored forecast it holds the matching
        counts only.
    """
    metadata = metadata or {}
    summary = result.summary()
    lines = header_lines(metadata)
    if metadata.get("forecast_log"):
        lines.append(f"- Forecast log: {metadata['forecast_log']}")
    lines.append(
        f"- Forecasts: {summary['n_forecasts']} made between "
        f"{summary['first_forecast'][:10]} and {summary['last_forecast'][:10]}; "
        f"{metadata.get('n_invalid', 0)} unreadable log lines left out"
    )
    snapshot = metadata.get("dataset", {}).get("snapshot")
    if snapshot:
        lines.append(f"- Snapshot of the extract: {snapshot}")
    status = pd.DataFrame(
        {
            "Forecasts": list(summary["status"].values()),
            "Meaning": [_STATUS_MEANINGS[name] for name in summary["status"]],
        },
        index=pd.Index(list(summary["status"]), name="Status"),
    )
    matching = (
        "Logged releases are matched with the extract by title and console, not by "
        "release date, which can move after the forecast. One forecast per "
        "release is scored. Callers choose the releases they request and the "
        "extract tracks the sales of some releases only, mostly of larger "
        "titles, so the scores below are conditional on both."
    )
    if result.include_late:
        matching += " Forecasts made after the release date are admitted."
    sections = [
        "# Outcomes of served forecasts",
        "\n".join(lines),
        "## Matching",
        matching,
        markdown_table(status),
    ]
    if summary["n_scored"] == 0:
        sections.append("No logged forecast can be scored with this extract.")
        return "\n\n".join(sections) + "\n"

    alpha = result.scored_alpha
    scores = pd.DataFrame(result.scores()).T
    scores.index.name = "rows"
    years = result.by_year()
    years["n"] = years["n"].astype(int)
    sections += [
        _timing_text(result),
        "## Scores",
        f"Forecasts of {summary['n_scored']} releases, of which "
        f"{summary['n_censored']} were released inside the censoring window and "
        "have recorded sales that understate their lifetime sales; the "
        "uncensored row leaves them out. The intervals are central with nominal "
        f"coverage {1 - alpha:.0%}. The interval score (Gneiting and Raftery, "
        "2007) adds to the width a penalty of 2/alpha times the distance of each "
        "miss, and lower is better.",
        markdown_table(labelled(scores, BUNDLE_COLUMNS)),
        "## Scores by bundle",
        "Every fit of a bundle and every update of its interval level is listed "
        "on its own row. Rows score different releases, so their differences are "
        "not a comparison of the bundles.",
        markdown_table(
            labelled(result.by_bundle(), _RECONCILED_BUNDLE_COLUMNS), index=False
        ),
        "## Coverage by release year",
        markdown_table(labelled(years, YEAR_COLUMNS)),
        *miss_bounds_section(result.bounds(), alpha),
    ]
    backtests = result.backtests(seed)
    if backtests is not None:
        sections += [
            "## Backtests of interval misses",
            "The releases are put in order of release date, with those of one day "
            "in a random order. A release is a miss when its recorded sales lie "
            "outside its interval. " + BACKTEST_TESTS.format(alpha=alpha),
            backtest_markdown(backtests, "Rows"),
        ]
    return "\n\n".join(sections) + "\n"


def reconciliation_record(
    result: Reconciliation,
    metadata: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Collect the outcomes of served forecasts in a JSON-ready dict."""
    record: dict[str, Any] = {
        "metadata": dict(metadata or {}),
        "summary": result.summary(),
    }
    if record["summary"]["n_scored"]:
        backtests = result.backtests(seed)
        record |= {
            "timing": result.timing(),
            "scores": result.scores(),
            "by_bundle": result.by_bundle().to_dict("records"),
            "coverage_by_year": result.by_year().reset_index().to_dict("records"),
            "miss_bounds": result.bounds().reset_index().to_dict("records"),
            "backtests": None
            if backtests is None
            else backtests.reset_index().to_dict("records"),
        }
    return to_jsonable(record)


def write_reconciliation_report(
    result: Reconciliation,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> tuple[Path, Path]:
    """Write ``reconciliation.json`` and ``reconciliation.md`` to ``directory``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    record = reconciliation_record(result, metadata, seed)
    json_path = write_text(directory / RECONCILIATION_JSON, dump_json(record))
    markdown = reconciliation_markdown(result, metadata, seed)
    return json_path, write_text(directory / RECONCILIATION_MARKDOWN, markdown)
