"""Report of the drift of a batch against a reference window.

The inputs and predictions are compared by :mod:`vgsales.monitoring.report`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from vgsales.evaluation.reports.common import (
    dump_json,
    format_p,
    labelled,
    markdown_table,
    source_lines,
    to_jsonable,
    utc_now,
    write_text,
)
from vgsales.monitoring.report import PREDICTION, DriftReport

DRIFT_JSON = "drift_report.json"
DRIFT_MARKDOWN = "drift_report.md"
_NUMERIC_DRIFT = (
    ("missing_reference", "Missing ref"),
    ("missing_current", "Missing cur"),
    ("median_reference", "Median ref"),
    ("median_current", "Median cur"),
    ("psi", "PSI"),
    ("psi_expected", "E[PSI]"),
    ("bins", "Bins"),
    ("test", "Test"),
    ("effect", "Effect"),
    ("p_holm", "p (Holm)"),
    ("status", "Status"),
)
_CATEGORICAL_DRIFT = (
    ("missing_reference", "Missing ref"),
    ("missing_current", "Missing cur"),
    ("unseen_current", "Unseen cur"),
    ("psi", "PSI"),
    ("psi_expected", "E[PSI]"),
    ("bins", "Bins"),
    ("effect", "Cramer's V"),
    ("dof", "dof"),
    ("p_holm", "p (Holm)"),
    ("largest_change", "Largest change"),
    ("status", "Status"),
)


def _drift_rows(table: pd.DataFrame, columns: Sequence[tuple[str, str]]) -> str:
    rows = table.copy()
    rows.index.name = "Column"
    rows["p_holm"] = rows["p_holm"].map(format_p)
    rows["bins"] = rows["bins"].astype(int)
    if rows["kind"].eq("categorical").all():
        rows["dof"] = rows["dof"].astype(int)
    return markdown_table(labelled(rows, columns))


def _drift_summary(report: DriftReport) -> str:
    summary = report.summary()
    flagged = report.flagged()
    inputs = flagged.loc[flagged.index != PREDICTION]
    if inputs.empty:
        text = f"None of the {summary['n_columns']} monitored input columns is flagged."
    else:
        names = ", ".join(f"{name} ({row.status})" for name, row in inputs.iterrows())
        text = (
            f"{len(inputs)} of {summary['n_columns']} monitored input columns "
            f"are flagged: {names}."
        )
    if summary["prediction"] is not None:
        text += f" Predicted sales: {summary['prediction']}."
    return text


def _drift_method(report: DriftReport) -> str:
    settings = report.settings
    pooled = (
        "every category"
        if settings.max_categories is None
        else f"the {settings.max_categories} most frequent reference categories"
    )
    return (
        "The population stability index (PSI) compares the shares of the two "
        f"samples over up to {settings.n_bins} reference quantile bins for "
        f"numeric columns and over {pooled} for categorical columns, with one "
        "bin for the remaining categories and one for missing values. E[PSI] is "
        "the approximate value of the index between two samples of these sizes "
        "drawn from one distribution. Numeric columns are tested with the "
        "two-sample Kolmogorov-Smirnov test (ks) on observed values, with the "
        "statistic D as effect size. Categorical columns, and numeric columns "
        f"with at most {settings.n_bins} distinct reference values, are tested "
        "with the chi-square test of homogeneity (chi2) after merging "
        f"categories with expected counts below {settings.min_expected:g}, with "
        "Cramer's V as effect size. The "
        "p-values of the input columns are adjusted with the procedure of Holm "
        "(1979). A column is flagged as a moderate (major) shift when its PSI "
        f"reaches {settings.moderate:g} ({settings.major:g}) and its adjusted "
        f"p-value is below {settings.alpha:g}. Unseen cur is the share of "
        "observed current values whose category does not occur in the "
        "reference; the model encodes them like rare categories."
    )


def drift_markdown(
    report: DriftReport, metadata: Mapping[str, Any] | None = None
) -> str:
    """Render a drift report as markdown.

    Parameters
    ----------
    report : DriftReport
        Output of :func:`vgsales.monitoring.report.drift_report`.
    metadata : mapping, optional
        As for :func:`cv_markdown`, with ``bundle_path`` when the predictions
        come from a serving bundle.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    lines = source_lines(metadata, scores=False)
    if metadata.get("bundle_path"):
        lines.append(f"- Bundle file: {metadata['bundle_path']}")
    lines.append(
        f"- Reference: {report.reference} ({report.n_reference} rows); current "
        f"batch: {report.current} ({report.n_current} rows)"
    )
    table = report.table
    numeric = table.loc[table["kind"] != "categorical"]
    categorical = table.loc[table["kind"] == "categorical"]
    sections = [
        f"# Drift report: {report.current} against {report.reference}",
        "\n".join(lines),
        "## Summary",
        _drift_summary(report),
        "## Method",
        _drift_method(report),
    ]
    if not numeric.empty:
        heading = "## Numeric inputs"
        if PREDICTION in numeric.index:
            heading += " and predicted sales"
        sections += [heading, _drift_rows(numeric, _NUMERIC_DRIFT)]
    if not categorical.empty:
        sections += [
            "## Categorical inputs",
            _drift_rows(categorical, _CATEGORICAL_DRIFT),
        ]
    return "\n\n".join(sections) + "\n"


def drift_record(
    report: DriftReport, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Collect a drift report as a JSON-serialisable record."""
    return to_jsonable(
        {
            "metadata": dict(metadata or {}),
            "summary": report.summary(),
            "columns": report.table.reset_index().to_dict("records"),
        }
    )


def write_drift_report(
    report: DriftReport,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``drift_report.json`` and ``drift_report.md`` to ``directory``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    json_path = write_text(
        directory / DRIFT_JSON, dump_json(drift_record(report, metadata))
    )
    md_path = write_text(directory / DRIFT_MARKDOWN, drift_markdown(report, metadata))
    return json_path, md_path
