"""Report of constrained and unconstrained fits of the boosting models.

The fits are compared on the folds, with the monotonicity of their prediction
paths (:mod:`vgsales.evaluation.monotonicity`).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vgsales.evaluation.cv import FOLD_KEYS
from vgsales.evaluation.monotonicity import (
    UNCONSTRAINED,
    MonotoneComparison,
    monotone_table,
)
from vgsales.evaluation.reports.common import (
    METRIC_LABELS,
    dump_json,
    fold_table,
    markdown_table,
    source_lines,
    to_jsonable,
    utc_now,
    write_text,
)

MONOTONE_JSON = "monotone_comparison.json"
MONOTONE_MARKDOWN = "monotone_comparison.md"


def _directions(monotone: Mapping[str, int]) -> str:
    return ", ".join(
        f"{column} {'non-decreasing' if d == 1 else 'non-increasing'}"
        for column, d in monotone.items()
    )


def _monotone_markdown_table(table: pd.DataFrame, metric: str) -> pd.DataFrame:
    label = METRIC_LABELS.get(metric, metric)
    rows = table.reset_index()

    def number(value: float, digits: int = 4) -> str:
        return "n/a" if np.isnan(value) else f"{value:.{digits}f}"

    out = pd.DataFrame(
        {
            "Model": rows["model"],
            "Variant": rows["variant"],
            f"{label} mean (sd)": [
                f"{number(m)} ({number(s)})"
                for m, s in zip(rows["mean"], rows["std"], strict=True)
            ],
            f"{label} pooled": [number(v) for v in rows["pooled"]],
            "Delta mean": [number(v) for v in rows["delta_mean"]],
            "Better folds": [
                "" if np.isnan(b) else f"{int(b)} of {int(n)}"
                for b, n in zip(rows["n_better"], rows["n_folds"], strict=True)
            ],
            "p": [number(v) for v in rows["p_value"]],
            "Violating rows": [number(v, 3) for v in rows["violating_rows"]],
            "Mean drop": [number(v) for v in rows["mean_drop"]],
            "Max drop": [number(v) for v in rows["max_drop"]],
        }
    )
    return out


def monotone_markdown(
    comparisons: Mapping[str, MonotoneComparison],
    metric: str,
    n_grid: int,
    fixed: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render constrained against unconstrained fits as a markdown document.

    Parameters
    ----------
    comparisons : mapping of str to MonotoneComparison
        Comparisons keyed by model name, on the same folds and constraints.
    metric : str
        Metric of the comparison.
    n_grid : int
        Number of quantile levels of the path grids.
    fixed : mapping, optional
        Columns held fixed along the paths.
    metadata : mapping, optional
        As for :func:`cv_markdown`.

    Returns
    -------
    str
        Markdown document.
    """
    if not comparisons:
        raise ValueError("comparisons must not be empty")
    metadata = metadata or {}
    first = next(iter(comparisons.values()))
    folds = first.results[UNCONSTRAINED].per_fold
    label = METRIC_LABELS.get(metric, metric)
    held = ", ".join(f"{column} at {value}" for column, value in (fixed or {}).items())
    held = f", with {held}" if held else ""
    n_folds = len(folds)
    sections = [
        "# Monotone constraints",
        "\n".join(source_lines(metadata)),
        "## Design",
        "Each model is cross-validated on the expanding-window folds of the "
        "development years twice: without monotone constraints and with the "
        f"constraints {_directions(first.monotone)}. Both fits use the same "
        "folds, preprocessing and seed. On the validation rows of every fold, "
        f"the prediction path of each release is computed over {n_grid} "
        f"quantiles of the training values of {first.column}{held}, on the "
        "modelling scale. The holdout is not read.",
        "## Folds",
        markdown_table(fold_table(folds), index=False),
        "## Comparison",
        f"Delta mean is the fold mean of the constrained minus the "
        f"unconstrained {label}; Better folds counts the folds on which the "
        f"constrained fit scores better, and p is the two-sided Wilcoxon "
        f"signed-rank test of the per-fold differences. With {n_folds} folds "
        f"the smallest attainable p-value is {2.0 ** (1 - n_folds):.4f}. "
        "Violating rows is the share of validation releases whose path moves "
        "against the constraint at least once, averaged over folds. Mean drop "
        "is the total movement against the constraint along a path, averaged "
        "over releases and folds, and Max drop the largest single step over "
        "all folds, both on the log(1 + sales) scale, where 0.05 is about 5% "
        "of 1 + sales.",
        markdown_table(
            _monotone_markdown_table(monotone_table(comparisons, metric), metric),
            index=False,
        ),
        "## Interpretation",
        "A constrained fit has no violations on the grid by construction. A "
        "share of violating rows in the unconstrained fit with a delta close "
        "to zero favours the constraint: it removes behaviour that contradicts "
        "the prior at no measurable cost in accuracy. A clear loss of accuracy "
        "under the constraint indicates that the relation is not monotone in "
        "the data, or that the constrained input interacts with others. Paths "
        "vary one input at a time and are checked on the grid only.",
    ]
    return "\n\n".join(sections) + "\n"


def write_monotone_report(
    comparisons: Mapping[str, MonotoneComparison],
    metric: str,
    n_grid: int,
    directory: str | Path,
    fixed: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``monotone_comparison.json`` and ``monotone_comparison.md``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    first = next(iter(comparisons.values()))
    folds = first.results[UNCONSTRAINED].per_fold
    models = {
        name: {
            "table": comparison.table(metric).to_dict(orient="index"),
            "fold_scores": {
                variant: result.per_fold.to_dict(orient="records")
                for variant, result in comparison.results.items()
            },
            "violations": comparison.violations.to_dict(orient="records"),
        }
        for name, comparison in comparisons.items()
    }
    record = to_jsonable(
        {
            "metadata": metadata,
            "constraints": first.monotone,
            "column": first.column,
            "fixed": dict(fixed or {}),
            "n_grid": n_grid,
            "metric": metric,
            "folds": folds.loc[:, list(FOLD_KEYS)].to_dict(orient="records"),
            "models": models,
        }
    )
    json_path = write_text(directory / MONOTONE_JSON, dump_json(record))
    markdown = monotone_markdown(comparisons, metric, n_grid, fixed, metadata)
    md_path = write_text(directory / MONOTONE_MARKDOWN, markdown)
    return json_path, md_path
