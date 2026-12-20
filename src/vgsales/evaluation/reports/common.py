"""Metadata lines, table helpers and file output shared by the reports."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vgsales.provenance import CONFIG, DATA, ENVIRONMENT, SHORT_LENGTH, short

SYNTHETIC = "synthetic"
METRIC_LABELS = {
    "rmsle": "RMSLE",
    "mae_log": "MAE log",
    "medae_log": "MedAE log",
    "r2_log": "R^2 log",
    "rmse": "RMSE",
    "mae": "MAE",
    "medae": "MedAE",
    "r2": "R^2",
    "mase": "MASE",
    "skill": "Skill",
    "interval_score_log": "Interval score log",
}


def to_jsonable(value: Any) -> Any:
    """Convert numpy, pandas and non-finite values to strict JSON types."""
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [to_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path | pd.Timestamp):
        return str(value)
    return value


def markdown_table(
    frame: pd.DataFrame, float_format: str = "{:.4f}", index: bool = True
) -> str:
    """Render a frame as a GitHub-flavoured markdown table.

    Parameters
    ----------
    frame : pandas.DataFrame
        Table to render.
    float_format : str, default "{:.4f}"
        Format applied to float cells; missing values are rendered as ``n/a``.
    index : bool, default True
        Include the index as the first column.

    Returns
    -------
    str
        Markdown table without a trailing newline.
    """
    table = frame.reset_index() if index else frame

    def cell(value: Any) -> str:
        if isinstance(value, float | np.floating):
            return "n/a" if np.isnan(value) else float_format.format(value)
        return str(value).replace("|", "\\|")

    header = [str(column) for column in table.columns]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for row in table.itertuples(index=False):
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines)


def labelled(frame: pd.DataFrame, columns: Sequence[tuple[str, str]]) -> pd.DataFrame:
    present = [(name, label) for name, label in columns if name in frame.columns]
    return frame.loc[:, [name for name, _ in present]].rename(columns=dict(present))


def format_p(value: float) -> str:
    if np.isnan(value):
        return "n/a"
    return "< 0.0001" if value < 1e-4 else f"{value:.4f}"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fingerprint_line(metadata: Mapping[str, Any]) -> str | None:
    """Return the report line with the short data and configuration digests.

    Returns
    -------
    str or None
        Markdown list item with the first :data:`vgsales.provenance.SHORT_LENGTH`
        digits of the data and configuration digests, and of the environment,
        batch and forecast log digests when present; None when ``metadata``
        holds no fingerprints.
    """
    digests = metadata.get("fingerprints")
    if not digests:
        return None
    parts = [
        f"data `{short(digests.get(DATA))}`",
        f"configuration `{short(digests.get(CONFIG))}`",
    ]
    if digests.get(ENVIRONMENT):
        parts.append(f"environment `{short(digests[ENVIRONMENT])}`")
    for key, label in (("batch", "batch"), ("forecast_log", "forecast log")):
        if digests.get(key):
            parts.append(f"{label} `{short(digests[key])}`")
    return f"- Fingerprints (SHA-256, first {SHORT_LENGTH} digits): " + ", ".join(parts)


def environment_line(metadata: Mapping[str, Any]) -> str | None:
    """Return the report line with the Python and library versions of the run.

    Returns
    -------
    str or None
        Markdown list item, or None when ``metadata`` holds no environment.
    """
    record = metadata.get(ENVIRONMENT)
    if not record:
        return None
    line = (
        f"- Environment: Python {record.get('python', 'unknown')} on "
        f"{record.get('platform', 'unknown')}"
    )
    libraries = record.get("libraries") or {}
    if libraries:
        line += "; " + ", ".join(f"{name} {v}" for name, v in libraries.items())
    return line


def header_lines(metadata: Mapping[str, Any]) -> list[str]:
    source = metadata.get("source", "unknown")
    lines = [f"- Source: {source}"]
    if source == SYNTHETIC:
        lines.append(
            "- The data are synthetic. Scores describe the generator and carry "
            "no information about the market."
        )
    lines.append(
        f"- Package version {metadata.get('version', 'unknown')}, "
        f"generated {metadata.get('created', utc_now())}"
    )
    for line in (fingerprint_line(metadata), environment_line(metadata)):
        if line:
            lines.append(line)
    return lines


def source_lines(metadata: Mapping[str, Any], scores: bool = True) -> list[str]:
    lines = header_lines(metadata)
    dataset = metadata.get("dataset")
    if dataset:
        dev, test = dataset["development"], dataset["holdout"]
        lines.append(
            f"- Development: {dev['n_rows']} rows released "
            f"{dev['first_year']} to {dev['last_year']}; holdout: "
            f"{test['n_rows']} rows released {test['first_year']} to "
            f"{test['last_year']}, of which {test['n_censored']} right-censored"
        )
    skipped = metadata.get("skipped_models")
    if skipped:
        lines.append(
            "- Configured but not evaluated (optional library not installed): "
            + ", ".join(skipped)
        )
    transform = metadata.get("config", {}).get("target", {}).get("transform")
    if transform and scores:
        lines.append(
            f"- Models are fitted on the {transform} scale of total sales; all "
            "metrics score back-transformed predictions in millions of units"
        )
    elif transform:
        lines.append(f"- Models are fitted on the {transform} scale of total sales")
    return lines


def year_range(start: pd.Series, end: pd.Series) -> list[str]:
    return [str(a) if a == b else f"{a}-{b}" for a, b in zip(start, end, strict=True)]


def fold_table(folds: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fold": folds["fold"],
            "training years": year_range(folds["train_start"], folds["train_end"]),
            "validation years": year_range(folds["val_start"], folds["val_end"]),
            "n_train": folds["n_train"],
            "n_val": folds["n_val"],
            "n_purged": folds["n_purged"],
        }
    )


def dump_json(record: Mapping[str, Any]) -> str:
    return json.dumps(record, indent=2, allow_nan=False) + "\n"


def write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
