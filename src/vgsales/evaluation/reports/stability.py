"""Report of the spread of scores and forecasts across seeds.

The spread is computed by :mod:`vgsales.evaluation.stability`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import pandas as pd

from vgsales.evaluation.cv import FOLD_KEYS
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
from vgsales.evaluation.stability import StabilityRun, stability_table

STABILITY_JSON: Final = "seed_stability.json"
STABILITY_MARKDOWN: Final = "seed_stability.md"


def _stability_markdown_table(table: pd.DataFrame, metric: str) -> pd.DataFrame:
    label = METRIC_LABELS.get(metric, metric)
    columns = {
        "seed_mean": f"{label} fold mean",
        "seed_sd": "Seed sd",
        "fold_seed_sd": "Fold seed sd",
        "fold_sd": "Fold sd",
        "holdout_mean": f"Holdout {label}",
        "holdout_sd": "Holdout seed sd",
        "mean_sd_log": "Forecast sd mean",
        "p90_sd_log": "Forecast sd P90",
        "max_sd_log": "Forecast sd max",
    }
    out = pd.DataFrame(index=table.index)
    for column, title in columns.items():
        out[title] = [f"{value:.4f}" for value in table[column]]
    return out


def stability_markdown(
    runs: Mapping[str, StabilityRun],
    metric: str,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render the seed stability check as a markdown document.

    Parameters
    ----------
    runs : mapping of str to StabilityRun
        Runs keyed by model name, on the same folds and seeds.
    metric : str
        Metric of the summary table.
    metadata : mapping, optional
        As for :func:`cv_markdown`.

    Returns
    -------
    str
        Markdown document.
    """
    if not runs:
        raise ValueError("runs must not be empty")
    metadata = metadata or {}
    first = next(iter(runs.values()))
    seeds = ", ".join(str(seed) for seed in first.cv.seeds)
    folds = next(iter(first.cv.results.values())).per_fold
    label = METRIC_LABELS.get(metric, metric)
    sections = [
        "# Seed stability",
        "\n".join(source_lines(metadata)),
        "## Design",
        f"Each model is cross-validated on the expanding-window folds of the "
        f"development years with the seeds {seeds}, and fitted on all "
        "development years with the same seeds to forecast the holdout. Only "
        "the randomness inside the fit changes: row and column subsampling, "
        "random permutations and initialisation. Folds, preprocessing and data "
        "are the same for every seed, so the spread is a lower bound on the "
        "uncertainty of a score, not a confidence interval. The holdout is "
        "read to measure the spread of the forecasts, not to select a model.",
        "## Folds",
        markdown_table(fold_table(folds), index=False),
        "## Spread across seeds",
        f"{label} fold mean is the fold mean of {label} averaged over the "
        "seeds. Seed sd is the standard deviation across seeds of the fold "
        "mean, the quantity that `vgsales evaluate` compares between models; "
        "a difference between two models smaller than their seed sd is within "
        "the seed noise. Fold seed sd is the standard deviation across seeds "
        "of a single fold's score, averaged over folds, and Fold sd the "
        "standard deviation across folds of the seed-averaged scores, the "
        f"variation between blocks of release years. Holdout {label} is the "
        "mean over seeds of the holdout score, with its standard deviation "
        "across seeds. The forecast sd of a holdout row is the standard "
        "deviation of its forecasts across seeds on the log(1 + sales) scale, "
        "where 0.05 is about 5% of the forecast; the columns give its mean, "
        "90th percentile and maximum over the holdout rows.",
        markdown_table(
            _stability_markdown_table(stability_table(runs, metric), metric)
        ),
        "## Interpretation",
        "A seed sd of zero means that the fit does not depend on the seed "
        "under the configured parameters. A seed sd that is large relative to the "
        "differences between models in the cross-validation report means "
        "that the ranking of those models can change with the seed; averaging "
        "the forecasts of several seeds reduces this noise at the cost of "
        "proportionally longer fits.",
    ]
    return "\n\n".join(sections) + "\n"


def write_stability_report(
    runs: Mapping[str, StabilityRun],
    metric: str,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``seed_stability.json`` and ``seed_stability.md``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    first = next(iter(runs.values()))
    folds = next(iter(first.cv.results.values())).per_fold
    models = {
        name: {
            "summary": run.cv.summary().to_dict(orient="index"),
            "fold_scores": run.cv.scores().to_dict(orient="records"),
            "holdout_scores": run.holdout.reset_index().to_dict(orient="records"),
            "forecast_spread": run.spread,
        }
        for name, run in runs.items()
    }
    record = to_jsonable(
        {
            "metadata": metadata,
            "seeds": list(first.cv.seeds),
            "metric": metric,
            "folds": folds.loc[:, list(FOLD_KEYS)].to_dict(orient="records"),
            "table": stability_table(runs, metric).to_dict(orient="index"),
            "models": models,
        }
    )
    json_path = write_text(directory / STABILITY_JSON, dump_json(record))
    md_path = write_text(
        directory / STABILITY_MARKDOWN, stability_markdown(runs, metric, metadata)
    )
    return json_path, md_path
