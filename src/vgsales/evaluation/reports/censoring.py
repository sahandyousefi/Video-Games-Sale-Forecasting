"""Report of the treatments of incomplete sales on censored folds.

The treatments are compared by :mod:`vgsales.evaluation.censored_cv`, for every
model and half-life of the sales rate.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from vgsales.evaluation.reports.common import (
    METRIC_LABELS,
    dump_json,
    fold_table,
    format_p,
    markdown_table,
    source_lines,
    to_jsonable,
    utc_now,
    write_text,
)
from vgsales.evaluation.reports.model_set import model_set_record

if TYPE_CHECKING:
    from vgsales.evaluation.censored_cv import CensoringTreatmentComparison

    Comparisons = Mapping[str, Mapping[float, CensoringTreatmentComparison]]

CENSORING_JSON = "censoring_comparison.json"
CENSORING_MARKDOWN = "censoring_comparison.md"


def _first(comparisons: Comparisons) -> CensoringTreatmentComparison:
    if not comparisons or not all(comparisons.values()):
        raise ValueError("comparisons must hold at least one model and half-life")
    return next(iter(next(iter(comparisons.values())).values()))


def _comparison_record(comparison: CensoringTreatmentComparison) -> dict[str, Any]:
    return {
        "edge_share": comparison.edge_share,
        "summary": comparison.summary().reset_index().to_dict(orient="records"),
        "paired_tests": comparison.paired_tests()
        .reset_index()
        .to_dict(orient="records"),
        "censoring": comparison.censoring.to_dict(orient="records"),
        "model_set": model_set_record(comparison.model_set),
        "per_fold": {
            name: result.per_fold.loc[:, ["fold", *result.metrics]].to_dict(
                orient="records"
            )
            for name, result in comparison.results.items()
        },
    }


def censoring_record(
    comparisons: Comparisons, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Collect the comparisons of every model and half-life.

    Parameters
    ----------
    comparisons : mapping of str to mapping of float to CensoringTreatmentComparison
        Comparisons keyed by model name and then by half-life, on the same folds.
    metadata : mapping, optional
        Provenance such as ``source`` and ``version``.

    Returns
    -------
    dict
        Keys ``window_years``, ``metric``, ``folds``, ``models`` (for each model
        and half-life the share at the edge of the window, the summary, the
        paired tests, the censoring by fold, the model confidence set and the
        scores by fold of every treatment) and ``metadata``, as plain Python
        types.
    """
    first = _first(comparisons)
    folds = next(iter(first.results.values())).per_fold
    models = {
        name: {f"{h:g}": _comparison_record(c) for h, c in by_half_life.items()}
        for name, by_half_life in comparisons.items()
    }
    return to_jsonable(
        {
            "window_years": first.window_years,
            "metric": first.metric,
            "folds": folds.loc[:, "fold":"n_purged"].to_dict(orient="records"),
            "models": models,
            "metadata": dict(metadata or {}),
        }
    )


def _censoring_table(comparison: CensoringTreatmentComparison) -> pd.DataFrame:
    table = comparison.censoring
    return pd.DataFrame(
        {
            "fold": table["fold"],
            "snapshot": table["snapshot"],
            "n_train": table["n_train"],
            "censored": table["n_censored"],
            "fitted when dropped": table["n_dropped_fit"],
            "mean share": [f"{v:.1%}" for v in table["mean_share"]],
            "smallest share": [f"{v:.1%}" for v in table["min_share"]],
        }
    )


def _treatment_table(comparison: CensoringTreatmentComparison) -> pd.DataFrame:
    metric = comparison.metric
    label = METRIC_LABELS.get(metric, metric)
    summary = comparison.summary()
    tests = comparison.paired_tests()
    mean, std = summary[f"{metric}_mean"], summary[f"{metric}_std"]
    better, p_values = [], []
    for name in summary.index:
        if name in tests.index:
            row = tests.loc[name]
            better.append(f"{row['n_better']} of {row['n_folds']}")
            p_values.append(format_p(float(row["p_value"])))
        else:
            better.append("reference")
            p_values.append("")
    return pd.DataFrame(
        {
            "treatment": summary.index,
            f"{label} mean (sd)": [
                f"{m:.4f} (n/a)" if np.isnan(sd) else f"{m:.4f} ({sd:.4f})"
                for m, sd in zip(mean, std, strict=True)
            ],
            f"{label} pooled": summary[f"{metric}_pooled"].to_numpy(),
            "mean error log": summary["mean_error_log"].to_numpy(),
            "folds better": better,
            "p (folds)": p_values,
            "in set": ["yes" if v else "no" for v in summary["in_set"]],
        }
    )


def censoring_markdown(
    comparisons: Comparisons, metadata: Mapping[str, Any] | None = None
) -> str:
    """Render the comparisons of every model and half-life as markdown.

    Parameters
    ----------
    comparisons : mapping of str to mapping of float to CensoringTreatmentComparison
        As for :func:`censoring_record`.
    metadata : mapping, optional
        Provenance such as ``source`` and ``version``.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    first = _first(comparisons)
    folds = next(iter(first.results.values())).per_fold
    label = METRIC_LABELS.get(first.metric, first.metric)
    model_set = first.model_set
    sections = [
        "# Treatments of incomplete sales",
        "\n".join(source_lines(metadata)),
        "The training releases of each expanding-window fold that lie within "
        f"{first.window_years} years of the snapshot of the fold, the first day "
        "after its last training year, are censored artificially: the recorded "
        "sales of a release of age $a$ years are the share "
        "$\\pi(a) = 1 - 2^{-a/h}$ of its final sales, where $h$ is the half-life "
        "of the sales rate. Each model is fitted four times on every fold: with "
        "the final sales of every release (complete, which no snapshot "
        "provides), with the recorded sales taken as final (final), without the "
        "censored releases (dropped) and with their recorded sales as lower "
        "bounds of a censored likelihood (censored). All fits are scored "
        "against the final sales of the validation years. Mean error log is the "
        "mean of $\\log(1 + \\hat y) - \\log(1 + y)$ over the validation rows, "
        "negative when a treatment underpredicts. Folds better counts the folds "
        f"on which a treatment has a lower {label} than final, p (folds) is the "
        "two-sided signed-rank test of the fold scores, and in set marks the "
        f"treatments of the {1.0 - model_set.alpha:.0%} model confidence set by "
        f"{label}, from {model_set.n_resamples} bootstrap replicates of the "
        f"{model_set.n_groups} title groups of the validation rows.",
        "The recorded share is a function of the age of a release only, so a "
        "recorded value grows with the final one. The censored likelihood "
        "assumes that the censoring point carries no information on the final "
        "sales given the inputs, which this mechanism violates, and real sales "
        "accumulate at rates that differ between releases. The comparison shows "
        "the direction and size of the bias of each treatment under these "
        "shares; it does not estimate the shares of the extract.",
        "## Folds",
        markdown_table(fold_table(folds), index=False),
    ]
    half_lives = list(next(iter(comparisons.values())))
    for half_life in half_lives:
        reference = next(iter(comparisons.values()))[half_life]
        sections += [
            f"## Half-life of {half_life:g} years",
            f"The share recorded at the edge of the window is "
            f"{reference.edge_share:.1%}.",
            markdown_table(_censoring_table(reference), index=False),
        ]
        for name, by_half_life in comparisons.items():
            sections += [
                f"### {name}",
                markdown_table(_treatment_table(by_half_life[half_life]), index=False),
            ]
    return "\n\n".join(sections) + "\n"


def write_censoring_report(
    comparisons: Comparisons,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``censoring_comparison.json`` and ``censoring_comparison.md``.

    Raises
    ------
    ValueError
        If ``comparisons`` holds no model or no half-life.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    _first(comparisons)
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    json_path = write_text(
        directory / CENSORING_JSON, dump_json(censoring_record(comparisons, metadata))
    )
    md_path = write_text(
        directory / CENSORING_MARKDOWN, censoring_markdown(comparisons, metadata)
    )
    return json_path, md_path
