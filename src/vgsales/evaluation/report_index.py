"""Index of the reports written to one directory.

``make reproduce`` runs the commands of the pipeline in order and ends with
``vgsales index``, which lists the markdown reports of the report directory
in the order of the pipeline, with the title, data source, package version
and creation time read from each report, the JSON file that holds its full
results, and the figures. The index also flags reports that come from more
than one data source or package version, which happens when a directory
mixes runs.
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
# Pipeline order of the reports, as run by `make reproduce`.
PIPELINE: Final = (
    ("cv_comparison", "evaluate", "cv_metrics"),
    ("tuning_*", "tune", None),
    ("recency_selection", "recency", None),
    ("ablation_*", "ablation", None),
    ("holdout_*", "train", None),
    ("challenge_*", "challenge", None),
    ("seed_stability", "seeds", None),
    ("interval_comparison", "intervals", "interval_metrics"),
    ("bundle_*", "bundle", None),
    ("shap_importance", "explain", None),
    ("series_comparison", "series", "series_metrics"),
    ("drift_report", "drift", None),
)
_SKIPPED: Final = {INDEX_MARKDOWN, "README.md"}
_SOURCE = re.compile(r"^- Source: (.+)$", re.MULTILINE)
_VERSION = re.compile(r"^- Package version (\S+), generated (\S+)$", re.MULTILINE)
_TITLE = re.compile(r"^# (.+)$", re.MULTILINE)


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
    """

    path: Path
    step: int
    command: str
    title: str
    source: str
    version: str
    created: str
    data: Path | None


def _match(stem: str) -> tuple[int, str, str]:
    for step, (pattern, command, data_stem) in enumerate(PIPELINE):
        if fnmatch.fnmatchcase(stem, pattern):
            return step, command, data_stem or stem
    return len(PIPELINE), "", stem


def read_entry(path: Path) -> ReportEntry:
    """Read the title, source, version and creation time of a report.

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
    data = path.with_name(f"{data_stem}.json")
    return ReportEntry(
        path=path,
        step=step,
        command=command,
        title=title.group(1).strip() if title else path.stem,
        source=source.group(1).strip() if source else "unknown",
        version=version.group(1) if version else "unknown",
        created=version.group(2) if version else "unknown",
        data=data if data.is_file() else None,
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
            "data": [link(entry.data) for entry in entries],
        }
    )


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
