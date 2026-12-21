"""Index of the reports written to one directory.

``make reproduce`` runs the commands of the pipeline in order and ends with
``vgsales index``, which lists the markdown reports of the report directory
in the order of the pipeline, with the title, data source, package version,
creation time and fingerprints of the extract and the configuration read
from each report (:mod:`vgsales.provenance`), the JSON file that holds its
full results, and the figures. The index also flags reports that come from
more than one data source, package version, extract, configuration or
environment, which happens when a directory mixes runs. Two runs on the
same path can read different extracts, two runs with the same configuration
file can use different values after an edit, and two runs of the same
package version can use different library versions; only the fingerprints
tell these apart.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import pandas as pd

from vgsales.evaluation.reports import markdown_table

INDEX_MARKDOWN: Final = "index.md"
FIGURE_DIR: Final = "figures"
FIGURE_SUFFIXES: Final = (".png", ".svg", ".pdf")
# Pipeline order of the reports, as run by `make reproduce`, with the reports of
# `tune` and `reconcile`, which run apart from it.
PIPELINE: Final = (
    ("cv_comparison", "evaluate", "cv_metrics"),
    ("tuning_*", "tune", None),
    ("recency_selection", "recency", None),
    ("ablation_*", "ablation", None),
    ("monotone_comparison", "monotone", None),
    ("censoring_comparison", "censoring", None),
    ("holdout_*", "train", None),
    ("challenge_*", "challenge", None),
    ("seed_stability", "seeds", None),
    ("interval_comparison", "intervals", "interval_metrics"),
    ("slate_forecasts", "slate", None),
    ("decision_costs", "decisions", None),
    ("event_forecasts", "events", None),
    ("bundle_*", "bundle", None),
    ("shap_importance", "explain", None),
    ("series_comparison", "series", "series_metrics"),
    ("drift_report", "drift", None),
    ("reconciliation", "reconcile", None),
)
_SKIPPED: Final = {INDEX_MARKDOWN, "README.md"}
_SOURCE = re.compile(r"^- Source: (.+)$", re.MULTILINE)
_VERSION = re.compile(r"^- Package version (\S+), generated (\S+)$", re.MULTILINE)
_TITLE = re.compile(r"^# (.+)$", re.MULTILINE)
_FINGERPRINTS = re.compile(
    r"^- Fingerprints \(SHA-256[^)]*\): data `([0-9a-f]+|unknown)`, "
    r"configuration `([0-9a-f]+|unknown)`",
    re.MULTILINE,
)
_ENVIRONMENT = re.compile(
    r"^- Fingerprints \(SHA-256[^)]*\):.*environment `([0-9a-f]+)`", re.MULTILINE
)
UNKNOWN: Final = "unknown"


@dataclass(frozen=True)
class ReportEntry:
    """One markdown report of the index.

    Attributes
    ----------
    path : Path
        Markdown file.
    step : int
        Position of the producing command in :data:`PIPELINE`, or
        ``len(PIPELINE)`` for reports of unknown commands.
    command : str
        Producing command, empty when unknown.
    title, source, version, created : str
        Read from the report; ``unknown`` when absent.
    data : Path or None
        JSON file with the full results, when present.
    data_fingerprint, config_fingerprint, environment_fingerprint : str
        Short digests of the extract, the configuration and the environment
        read from the report; ``unknown`` when absent.
    """

    path: Path
    step: int
    command: str
    title: str
    source: str
    version: str
    created: str
    data: Path | None
    data_fingerprint: str = UNKNOWN
    config_fingerprint: str = UNKNOWN
    environment_fingerprint: str = UNKNOWN


def _match(stem: str) -> tuple[int, str, str]:
    for step, (pattern, command, data_stem) in enumerate(PIPELINE):
        if fnmatch.fnmatchcase(stem, pattern):
            return step, command, data_stem or stem
    return len(PIPELINE), "", stem


def read_entry(path: Path) -> ReportEntry:
    """Read the title, source, version, creation time and fingerprints.

    Parameters
    ----------
    path : Path
        Markdown report written by one of the commands.

    Returns
    -------
    ReportEntry
        Entry of the index.
    """
    text = path.read_text(encoding="utf-8")
    step, command, data_stem = _match(path.stem)
    title = _TITLE.search(text)
    source = _SOURCE.search(text)
    version = _VERSION.search(text)
    fingerprints = _FINGERPRINTS.search(text)
    environment = _ENVIRONMENT.search(text)
    data = path.with_name(f"{data_stem}.json")
    return ReportEntry(
        path=path,
        step=step,
        command=command,
        title=title.group(1).strip() if title else path.stem,
        source=source.group(1).strip() if source else UNKNOWN,
        version=version.group(1) if version else UNKNOWN,
        created=version.group(2) if version else UNKNOWN,
        data=data if data.is_file() else None,
        data_fingerprint=fingerprints.group(1) if fingerprints else UNKNOWN,
        config_fingerprint=fingerprints.group(2) if fingerprints else UNKNOWN,
        environment_fingerprint=environment.group(1) if environment else UNKNOWN,
    )


def collect_reports(directory: str | Path) -> list[ReportEntry]:
    """Return the markdown reports of ``directory`` in pipeline order.

    Subdirectories, the index itself and ``README.md`` are not listed.

    Raises
    ------
    FileNotFoundError
        If ``directory`` does not exist.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"report directory {directory} not found")
    paths = [
        path
        for path in sorted(directory.glob("*.md"))
        if path.is_file() and path.name not in _SKIPPED
    ]
    entries = [read_entry(path) for path in paths]
    return sorted(entries, key=lambda entry: (entry.step, entry.path.name))


def collect_figures(directory: str | Path) -> list[Path]:
    """Return the figures under ``directory/figures``, sorted by path."""
    figures = Path(directory) / FIGURE_DIR
    if not figures.is_dir():
        return []
    return sorted(
        path
        for path in figures.rglob("*")
        if path.is_file() and path.suffix.lower() in FIGURE_SUFFIXES
    )


def index_table(entries: list[ReportEntry], directory: str | Path) -> pd.DataFrame:
    """Tabulate the entries with paths relative to ``directory``."""
    directory = Path(directory)

    def link(path: Path | None) -> str:
        if path is None:
            return ""
        relative = path.relative_to(directory).as_posix()
        return f"[{relative}]({relative})"

    return pd.DataFrame(
        {
            "command": [entry.command or "other" for entry in entries],
            "report": [link(entry.path) for entry in entries],
            "title": [entry.title for entry in entries],
            "source": [entry.source for entry in entries],
            "version": [entry.version for entry in entries],
            "generated": [entry.created for entry in entries],
            "extract": [entry.data_fingerprint for entry in entries],
            "config": [entry.config_fingerprint for entry in entries],
            "environment": [entry.environment_fingerprint for entry in entries],
            "data": [link(entry.data) for entry in entries],
        }
    )


def fingerprint_notes(entries: list[ReportEntry]) -> list[str]:
    """Describe mixed or missing fingerprints among the entries.

    Parameters
    ----------
    entries : list of ReportEntry
        Entries of one report directory.

    Returns
    -------
    list of str
        One note per finding: more than one extract, configuration or
        environment, reports without data and configuration fingerprints,
        and reports without an environment fingerprint. Empty when every
        report carries the same three fingerprints.
    """
    notes = []
    for attribute, kind in (
        ("data_fingerprint", "extracts"),
        ("config_fingerprint", "configurations"),
    ):
        digests = sorted({getattr(entry, attribute) for entry in entries} - {UNKNOWN})
        if len(digests) > 1:
            notes.append(
                f"The reports were computed from {len(digests)} different "
                f"{kind} ({', '.join(digests)}); results computed from "
                f"different {kind} are not comparable."
            )
    missing = [
        entry.path.name
        for entry in entries
        if UNKNOWN in (entry.data_fingerprint, entry.config_fingerprint)
    ]
    if missing:
        notes.append(
            f"{len(missing)} of {len(entries)} reports carry no fingerprint and "
            "cannot be checked against the others: " + ", ".join(missing) + "."
        )
    environments = sorted({e.environment_fingerprint for e in entries} - {UNKNOWN})
    if len(environments) > 1:
        notes.append(
            f"The reports were computed under {len(environments)} different "
            f"environments ({', '.join(environments)}); the Python and library "
            "versions of each are listed in its header, and results can differ "
            "between versions."
        )
    unrecorded = [e.path.name for e in entries if e.environment_fingerprint == UNKNOWN]
    if unrecorded:
        notes.append(
            f"{len(unrecorded)} of {len(entries)} reports record no environment: "
            + ", ".join(unrecorded)
            + "."
        )
    return notes


def index_markdown(directory: str | Path, created: str | None = None) -> str:
    """Render the index of the reports of ``directory`` as markdown.

    Parameters
    ----------
    directory : str or Path
        Report directory.
    created : str, optional
        Creation time written in the index; the current UTC time by default.

    Returns
    -------
    str
        Markdown document.

    Raises
    ------
    ValueError
        If the directory holds no report.
    """
    directory = Path(directory)
    entries = collect_reports(directory)
    if not entries:
        raise ValueError(f"no reports in {directory}")
    created = created or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sections = [
        "# Report index",
        f"- {len(entries)} reports, listed in the order of the pipeline\n"
        f"- Index generated {created}",
    ]
    sources = sorted({entry.source for entry in entries})
    versions = sorted({entry.version for entry in entries})
    notes = []
    if len(sources) > 1:
        notes.append(
            "The reports come from more than one data source ("
            + ", ".join(sources)
            + "); compare them with care."
        )
    if len(versions) > 1:
        notes.append(
            "The reports were written by more than one package version ("
            + ", ".join(versions)
            + ")."
        )
    notes += fingerprint_notes(entries)
    if "synthetic" in sources:
        notes.append(
            "Reports with source synthetic describe the generator and carry no "
            "information about the market."
        )
    if notes:
        sections.append("\n".join(f"- {note}" for note in notes))
    sections += [
        "## Reports",
        markdown_table(index_table(entries, directory), index=False),
    ]
    figures = collect_figures(directory)
    if figures:
        sections += [
            "## Figures",
            "\n".join(
                f"- [{p.relative_to(directory).as_posix()}]"
                f"({p.relative_to(directory).as_posix()})"
                for p in figures
            ),
        ]
    return "\n\n".join(sections) + "\n"


def write_index(directory: str | Path, created: str | None = None) -> Path:
    """Write :data:`INDEX_MARKDOWN` to ``directory`` and return its path."""
    directory = Path(directory)
    path = directory / INDEX_MARKDOWN
    path.write_text(index_markdown(directory, created), encoding="utf-8")
    return path
