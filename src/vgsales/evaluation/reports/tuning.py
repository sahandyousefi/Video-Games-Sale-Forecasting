"""Report of a hyperparameter search.

It holds the best configuration, its per-fold scores and the trial table
(:mod:`vgsales.tuning.search`).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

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
    from vgsales.tuning.search import TuningResult


TOP_TRIALS = 10


def tuning_record(
    result: TuningResult, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Collect the best configuration of a search and its provenance.

    Parameters
    ----------
    result : TuningResult
        Outcome of :func:`vgsales.tuning.search.tune`.
    metadata : mapping, optional
        Provenance such as ``source`` and ``version``.

    Returns
    -------
    dict
        Keys ``model``, ``params`` (sampled parameters of the best trial),
        ``objective``, ``search`` and ``metadata``, as plain Python types.
    """
    return to_jsonable(
        {
            "model": result.name,
            "params": result.best_params,
            "objective": {
                "metric": result.metric,
                "direction": result.direction,
                "value": result.best_value,
                "fold_scores": list(result.best_fold_scores),
                "n_folds": result.n_folds,
            },
            "search": {
                "n_trials": result.n_trials(),
                "n_complete": result.n_trials("complete"),
                "n_pruned": result.n_trials("pruned"),
                "seed": result.seed,
                "fixed_params": result.fixed_params,
            },
            "metadata": dict(metadata or {}),
        }
    )


def _format_param(value: Any) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def tuning_markdown(
    result: TuningResult, metadata: Mapping[str, Any] | None = None
) -> str:
    """Render a hyperparameter search as a markdown document.

    Parameters
    ----------
    result : TuningResult
        Outcome of :func:`vgsales.tuning.search.tune`.
    metadata : mapping, optional
        As for :func:`cv_markdown`.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    label = METRIC_LABELS.get(result.metric, result.metric)
    best = "lowest" if result.direction == "minimize" else "highest"
    folds = fold_table(result.folds)
    folds[label] = list(result.best_fold_scores)
    params = pd.DataFrame(
        {"value": [_format_param(value) for value in result.best_params.values()]},
        index=pd.Index(list(result.best_params), name="parameter"),
    )
    complete = result.trials[result.trials["state"] == "complete"]
    top = complete.sort_values("value", ascending=result.direction == "minimize")
    top = top.drop(columns=["state", "partial_value", "n_folds"]).head(TOP_TRIALS)
    fixed = ", ".join(f"{k}={v}" for k, v in result.fixed_params.items()) or "none"
    sections = [
        f"# Hyperparameter search: {result.name}",
        "\n".join(source_lines(metadata)),
        f"The tree-structured Parzen estimator proposed {result.n_trials()} "
        f"configurations (sampler seed {result.seed}). Completed: "
        f"{result.n_trials('complete')}; pruned by the median rule: "
        f"{result.n_trials('pruned')}. The "
        f"objective is the mean {label} over {result.n_folds} expanding-window "
        "folds of the development years; the holdout is not used. Parameters "
        f"held fixed: {fixed}. The best fold mean is optimistically biased as an "
        "estimate of the error of the selected configuration, because the same "
        "folds selected it.",
        "## Best configuration",
        f"Fold mean {label}: {result.best_value:.4f}.",
        markdown_table(params),
        markdown_table(folds, index=False),
        f"## Completed trials ({best} {label} first, at most {TOP_TRIALS})",
        markdown_table(top, index=False),
    ]
    return "\n\n".join(sections) + "\n"


def write_tuning_report(
    result: TuningResult,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``tuning_<name>.json`` and ``tuning_<name>.md`` to ``directory``.

    The JSON file holds the record of :func:`tuning_record` and every trial.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    record = tuning_record(result, metadata)
    record["trials"] = to_jsonable(result.trials.to_dict(orient="records"))
    json_path = write_text(directory / f"tuning_{result.name}.json", dump_json(record))
    md_path = write_text(
        directory / f"tuning_{result.name}.md", tuning_markdown(result, metadata)
    )
    return json_path, md_path
