"""Report of the cross-validated effect of removing feature groups.

The effects are computed by :mod:`vgsales.evaluation.ablation`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vgsales.evaluation.cv import FOLD_KEYS
from vgsales.evaluation.metrics import GREATER_IS_BETTER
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


def ablation_stem(model: str) -> str:
    """Return the file stem of the ablation report of ``model``."""
    return f"ablation_{model}"


def _ablation_effects(table: pd.DataFrame, metric: str) -> pd.DataFrame:
    label = METRIC_LABELS.get(metric, metric)

    def mean_sd(mean: pd.Series, std: pd.Series) -> list[str]:
        return [
            f"{m:.4f} (n/a)" if np.isnan(sd) else f"{m:.4f} ({sd:.4f})"
            for m, sd in zip(mean, std, strict=True)
        ]

    out = pd.DataFrame(index=table.index)
    out["removed columns"] = [r or "none" for r in table["removed"]]
    out[f"{label} mean (sd)"] = mean_sd(table["mean"], table["std"])
    out["Effect mean (sd)"] = mean_sd(table["delta_mean"], table["delta_std"])
    out["Effect pooled"] = table["delta_pooled"].to_numpy()
    out["Folds worse"] = [
        f"{w}/{n}" for w, n in zip(table["n_worse"], table["n_folds"], strict=True)
    ]
    out["p (Holm)"] = ["n/a" if np.isnan(p) else f"{p:.3f}" for p in table["p_holm"]]
    return out


def ablation_markdown(
    model: str,
    table: pd.DataFrame,
    folds: pd.DataFrame,
    metric: str,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render a feature group ablation as a markdown document.

    Parameters
    ----------
    model : str
        Model name.
    table : pandas.DataFrame
        Output of :func:`vgsales.evaluation.ablation.ablation_table`.
    folds : pandas.DataFrame
        Per-fold table of one result, for the fold layout.
    metric : str
        Metric of ``table``.
    metadata : mapping, optional
        As for :func:`cv_markdown`.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    label = METRIC_LABELS.get(metric, metric)
    better = "lower" if metric not in GREATER_IS_BETTER else "higher"
    n_folds = len(folds)
    sections = [
        f"# Feature group ablation: {model}",
        "\n".join(source_lines(metadata)),
        "## Design",
        f"{model} is cross-validated on the expanding-window folds of the "
        "development years with all configured features (full), without each "
        "feature group, and without the groups of each variant. Every "
        "ablation refits the whole pipeline, encoders included, on the same "
        f"folds. The effect of an ablation is its {label} minus the {label} "
        f"of the full model on each fold; {better} is better, so a "
        f"{'positive' if better == 'lower' else 'negative'} effect means that "
        "the removed columns improve the forecast. Folds worse counts the "
        "folds on which the ablation scores worse than the full model. The "
        "holdout is not used.",
        "## Folds",
        markdown_table(fold_table(folds), index=False),
        "## Effects",
        "Ablations are sorted by decreasing mean effect. The p-values are "
        "two-sided Wilcoxon signed-rank tests of the per-fold differences "
        "with Holm's adjustment; with "
        f"{n_folds} folds the smallest attainable p-value is "
        f"{2.0 ** (1 - n_folds):.4f}, so they describe the consistency of an "
        "effect across validation years rather than its significance.",
        markdown_table(_ablation_effects(table, metric)),
        "## Interpretation",
        "The effect of a group is conditional on the other groups being "
        "present. Correlated groups can stand in for each other, so the "
        "effects do not add up, and a small effect does not mean that a "
        "group carries no information. A variant that removes inputs known "
        "only around release, such as launch_day, estimates the accuracy of "
        "a forecast made before those inputs exist.",
    ]
    return "\n\n".join(sections) + "\n"


def write_ablation_report(
    model: str,
    table: pd.DataFrame,
    folds: pd.DataFrame,
    metric: str,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``ablation_<model>.json`` and ``ablation_<model>.md``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    record = to_jsonable(
        {
            "metadata": metadata,
            "model": model,
            "metric": metric,
            "folds": folds.loc[:, list(FOLD_KEYS)].to_dict(orient="records"),
            "ablations": table.to_dict(orient="index"),
        }
    )
    stem = ablation_stem(model)
    json_path = write_text(directory / f"{stem}.json", dump_json(record))
    markdown = ablation_markdown(model, table, folds, metric, metadata)
    md_path = write_text(directory / f"{stem}.md", markdown)
    return json_path, md_path
