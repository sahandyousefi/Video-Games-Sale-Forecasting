"""Report of the half-life selection of the recency weights.

It holds the cross-validated scores of each candidate half-life and the
selected half-life of each model (:mod:`vgsales.evaluation.recency`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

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

if TYPE_CHECKING:
    from vgsales.evaluation.recency import HalfLifeSelection


RECENCY_JSON = "recency_selection.json"
RECENCY_MARKDOWN = "recency_selection.md"


def _half_life_label(half_life: float | None) -> str:
    if half_life is None or math.isinf(half_life):
        return "equal weights"
    return f"{half_life:g} years"


def recency_record(
    selections: Mapping[str, HalfLifeSelection],
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect the half-life selection of every model and its provenance.

    Parameters
    ----------
    selections : mapping of str to HalfLifeSelection
        Selections keyed by model name, computed on the same folds.
    metadata : mapping, optional
        Provenance such as ``source`` and ``version``.

    Returns
    -------
    dict
        Keys ``folds``, ``models`` (for each model the selection metric, the
        selected half-life, null for equal weights, and one row per
        candidate with ``half_life`` null for equal weights) and
        ``metadata``, as plain Python types.
    """
    models = {}
    folds: list[dict[str, Any]] = []
    for name, selection in selections.items():
        table = selection.table.reset_index()
        table["half_life"] = [
            None if math.isinf(h) else h for h in table["half_life"].astype(float)
        ]
        models[name] = {
            "metric": selection.metric,
            "selected_half_life": selection.best_half_life,
            "candidates": table.to_dict(orient="records"),
        }
        if not folds:
            first = next(iter(selection.results.values())).per_fold
            folds = first.loc[:, "fold":"n_purged"].to_dict(orient="records")
    return to_jsonable(
        {"folds": folds, "models": models, "metadata": dict(metadata or {})}
    )


def _recency_table(selection: HalfLifeSelection) -> pd.DataFrame:
    table = selection.table
    metric = selection.metric
    label = METRIC_LABELS.get(metric, metric)
    mean, std = table[f"{metric}_mean"], table[f"{metric}_std"]
    return pd.DataFrame(
        {
            "half-life": [_half_life_label(h) for h in table.index],
            f"{label} mean (sd)": [
                f"{m:.4f} (n/a)" if np.isnan(sd) else f"{m:.4f} ({sd:.4f})"
                for m, sd in zip(mean, std, strict=True)
            ],
            f"{label} pooled": table[f"{metric}_pooled"].to_numpy(),
            "folds better": [
                f"{b} of {n}"
                for b, n in zip(table["n_better"], table["n_folds"], strict=True)
            ],
            "ESS share": table["ess_share"].to_numpy(),
        }
    )


def recency_markdown(
    selections: Mapping[str, HalfLifeSelection],
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render the half-life selection of every model as a markdown document.

    Parameters
    ----------
    selections : mapping of str to HalfLifeSelection
        Selections keyed by model name, computed on the same folds.
    metadata : mapping, optional
        As for :func:`cv_markdown`.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    first = next(iter(selections.values()))
    folds = next(iter(first.results.values())).per_fold
    label = METRIC_LABELS.get(first.metric, first.metric)
    best = "highest" if first.metric in GREATER_IS_BETTER else "lowest"
    sections = [
        "# Recency weights",
        "\n".join(source_lines(metadata)),
        "Each model is cross-validated on the expanding-window folds of the "
        "development years with weights $w_i \\propto 2^{-(T - t_i)/h}$, where "
        "$t_i$ is the release year of training row $i$, $T$ the latest training "
        "release year of the fold and $h$ the half-life, and with equal weights "
        f"($h = \\infty$). The selected half-life has the {best} fold mean "
        f"{label}; ties and the absence of an improvement keep equal weights. "
        "Folds better counts the folds on which a half-life beats equal weights. "
        "ESS share is the Kish effective sample size of the training weights "
        "as a share of the training rows, averaged over the folds. The same "
        "folds select and score the half-life, so the score of the selected "
        "half-life is optimistically biased; the holdout is not used.",
        "## Folds",
        markdown_table(fold_table(folds), index=False),
    ]
    summary = []
    for name, selection in selections.items():
        chosen = selection.best_half_life
        setting = (
            "no change to the configuration"
            if chosen is None
            else f"`models.params.{name}.half_life: {chosen:g}`"
        )
        sections += [
            f"## {name}",
            markdown_table(_recency_table(selection), index=False),
            f"Selected: {_half_life_label(chosen)} ({setting}).",
        ]
        summary.append({"model": name, "selected": _half_life_label(chosen)})
    sections += [
        "## Selected half-lives",
        markdown_table(pd.DataFrame(summary), index=False),
    ]
    return "\n\n".join(sections) + "\n"


def write_recency_report(
    selections: Mapping[str, HalfLifeSelection],
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``recency_selection.json`` and ``recency_selection.md``.

    The JSON file also holds the per-fold scores of every candidate.

    Raises
    ------
    ValueError
        If ``selections`` is empty.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    if not selections:
        raise ValueError("selections must not be empty")
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    record = recency_record(selections, metadata)
    for name, selection in selections.items():
        record["models"][name]["per_fold"] = {
            _half_life_label(h): to_jsonable(
                result.per_fold.loc[:, ["fold", *result.metrics]].to_dict(
                    orient="records"
                )
            )
            for h, result in selection.results.items()
        }
    json_path = write_text(directory / RECENCY_JSON, dump_json(record))
    md_path = write_text(
        directory / RECENCY_MARKDOWN, recency_markdown(selections, metadata)
    )
    return json_path, md_path
