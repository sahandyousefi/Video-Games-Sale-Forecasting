"""Report of the cross-validated scores of the point models.

When two or more models are compared on two or more folds, the report adds
paired Wilcoxon signed-rank tests of the per-fold primary metric against the
best model (:mod:`vgsales.evaluation.significance`), and the model confidence
set when one was computed.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vgsales.evaluation.combination import weight_matrix
from vgsales.evaluation.cv import CVResult, comparison_table
from vgsales.evaluation.metrics import GREATER_IS_BETTER, PRIMARY_METRIC
from vgsales.evaluation.model_set import ModelConfidenceSet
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
from vgsales.evaluation.reports.model_set import model_set_record, model_set_section
from vgsales.evaluation.retransform import has_smearing, retransformation_table
from vgsales.evaluation.significance import paired_comparison

CV_JSON = "cv_metrics.json"
CV_MARKDOWN = "cv_comparison.md"
_POOLED_COLUMNS = ("rmsle", "mae_log", "r2_log", "rmse", "mae")


def _score_table(results: Mapping[str, CVResult]) -> pd.DataFrame:
    table = comparison_table(dict(results))
    out = pd.DataFrame(index=table.index)
    mean, std = table[f"{PRIMARY_METRIC}_mean"], table[f"{PRIMARY_METRIC}_std"]
    label = METRIC_LABELS[PRIMARY_METRIC]
    out[f"{label} mean (sd)"] = [
        f"{m:.4f} (n/a)" if np.isnan(s) else f"{m:.4f} ({s:.4f})"
        for m, s in zip(mean, std, strict=True)
    ]
    for metric in _POOLED_COLUMNS:
        column = f"{metric}_pooled"
        if column in table.columns:
            out[f"{METRIC_LABELS[metric]} pooled"] = table[column]
    return out


def paired_tests(results: Mapping[str, CVResult]) -> pd.DataFrame | None:
    """Paired tests of the primary metric against the best model.

    Returns
    -------
    pandas.DataFrame or None
        Output of :func:`vgsales.evaluation.significance.paired_comparison`,
        or None when fewer than two models or two folds are available.
    """
    if len(results) < 2:
        return None
    first = next(iter(results.values()))
    if len(first.per_fold) < 2 or PRIMARY_METRIC not in first.metrics:
        return None
    return paired_comparison(results, PRIMARY_METRIC)


def _paired_section(table: pd.DataFrame) -> list[str]:
    label = METRIC_LABELS[PRIMARY_METRIC]
    reference = table["reference"].iloc[0]
    n_folds = int(table["n_folds"].iloc[0])
    out = pd.DataFrame(index=table.index)
    out["folds better"] = [
        f"{better}/{n}"
        for better, n in zip(table["n_better"], table["n_folds"], strict=True)
    ]
    out["median difference"] = table["median_diff"]
    out["W+"] = [f"{w:g}" for w in table["statistic"]]
    out["p"] = table["p_value"]
    out["p (Holm)"] = table["p_holm"]
    text = (
        f"The {label} of each fold is paired with that of {reference}, the "
        f"model with the best pooled {label}. Folds better counts the "
        f"validation years on which a model scores better than {reference}; "
        "the median difference is taken over folds, model minus reference. "
        "p is the two-sided Wilcoxon signed-rank p-value and p (Holm) adjusts "
        f"it for the {len(table)} comparisons. With {n_folds} folds the "
        f"smallest attainable p-value is {2.0 ** (1 - n_folds):.4f}. The folds "
        "share training years, so the p-values describe how consistently the "
        "ranking holds across validation years rather than the significance "
        "of a difference in generalization error."
    )
    return ["## Paired comparison", text, markdown_table(out)]


def _weight_section(weights: pd.DataFrame) -> list[str]:
    sections = [
        "## Stacked combination weights",
        "In every fold the weights are fitted on out-of-fold forecasts of the "
        "inner years, the latest years of the training window, and the "
        "components are then refitted on the whole window. The rmse columns "
        "give the RMSE on the log scale over the inner rows. The combination "
        "is fitted on these rows, so its inner RMSE is optimistic; its "
        "accuracy is the fold score above. Missing inner scores mean that the "
        "window was too short for the inner folds and equal weights were used.",
    ]
    for model in dict.fromkeys(weights["model"]):
        sections += [f"### {model}", markdown_table(weight_matrix(weights, model))]
    return sections


def _retransformation_section(results: Mapping[str, CVResult]) -> list[str]:
    table = retransformation_table(results)
    out = pd.DataFrame(index=table.index.rename("model"))
    out["RMSLE pooled"] = table["rmsle_pooled"]
    out["RMSE pooled"] = table["rmse_pooled"]
    out["Mean error"] = table["mean_error"]
    out["Forecast / observed units"] = table["total_ratio"]
    out["Smearing factor (fold mean)"] = table["smearing_factor_mean"]
    return [
        "## Retransformation",
        "Rows marked +smearing multiply 1 + y by the smearing factor of Duan "
        "(1983), estimated in each fold from out-of-sample residuals of the "
        "latest training years; the other rows use exp(z) - 1. Both come from "
        "the same fitted models. Mean error and the ratio of forecast to "
        "observed units are computed on the pooled out-of-fold predictions, "
        "in millions of units.",
        markdown_table(out),
    ]


def cv_markdown(
    results: Mapping[str, CVResult],
    metadata: Mapping[str, Any] | None = None,
    weights: pd.DataFrame | None = None,
    model_set: ModelConfidenceSet | None = None,
) -> str:
    """Render the cross-validation comparison as a markdown document.

    Parameters
    ----------
    results : mapping of str to CVResult
        Results keyed by model name, all computed on the same folds.
    metadata : mapping, optional
        Keys ``source``, ``version``, ``created``, ``config`` and
        ``dataset`` as written by the command line.
    weights : pandas.DataFrame, optional
        Weights of the stacked combinations by fold, from
        :meth:`vgsales.evaluation.combination.WeightRecorder.table`.
    model_set : ModelConfidenceSet, optional
        Model confidence set of the pooled out-of-fold forecasts.

    Returns
    -------
    str
        Markdown document.
    """
    if not results:
        raise ValueError("results must not be empty")
    metadata = metadata or {}
    first = next(iter(results.values()))
    better = ", ".join(METRIC_LABELS[m] for m in sorted(GREATER_IS_BETTER))
    sections = [
        "# Cross-validation comparison",
        "\n".join(source_lines(metadata)),
        "## Folds",
        "Expanding window over release years. Training rows whose title has "
        "rows in the validation block are purged.",
        markdown_table(fold_table(first.per_fold), index=False),
        "## Scores",
        f"{METRIC_LABELS[PRIMARY_METRIC]} is given as the mean and sample standard "
        "deviation across folds. Pooled columns are computed once on the "
        "out-of-fold predictions of all folds. Models are sorted by pooled "
        f"{METRIC_LABELS[PRIMARY_METRIC]}. Lower is better except for {better}.",
        markdown_table(_score_table(results)),
    ]
    paired = paired_tests(results)
    if paired is not None:
        sections += _paired_section(paired)
    if model_set is not None:
        sections += model_set_section(model_set, "models")
    if has_smearing(results):
        sections += _retransformation_section(results)
    if weights is not None and not weights.empty:
        sections += _weight_section(weights)
    return "\n\n".join(sections) + "\n"


def cv_record(
    results: Mapping[str, CVResult],
    metadata: Mapping[str, Any] | None = None,
    weights: pd.DataFrame | None = None,
    model_set: ModelConfidenceSet | None = None,
) -> dict[str, Any]:
    """Collect metadata, per-fold scores and aggregates in a JSON-ready dict.

    ``weights`` and ``model_set`` are as for :func:`cv_markdown` and are
    stored under ``combination_weights``, by row, and ``model_set``.
    """
    models = {
        name: {
            "summary": result.summary().to_dict(orient="index"),
            "per_fold": result.per_fold.to_dict(orient="records"),
        }
        for name, result in results.items()
    }
    record: dict[str, Any] = {"metadata": dict(metadata or {}), "models": models}
    paired = paired_tests(results)
    if paired is not None:
        record["paired_tests"] = {
            "metric": PRIMARY_METRIC,
            "test": "wilcoxon_signed_rank",
            "tests": paired.to_dict(orient="index"),
        }
    if model_set is not None:
        record["model_set"] = model_set_record(model_set)
    if has_smearing(results):
        record["retransformation"] = retransformation_table(results).to_dict(
            orient="index"
        )
    if weights is not None and not weights.empty:
        record["combination_weights"] = weights.to_dict(orient="records")
    return to_jsonable(record)


def write_cv_report(
    results: Mapping[str, CVResult],
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
    weights: pd.DataFrame | None = None,
    model_set: ModelConfidenceSet | None = None,
) -> tuple[Path, Path]:
    """Write ``cv_metrics.json`` and ``cv_comparison.md`` to ``directory``.

    ``weights`` and ``model_set`` are as for :func:`cv_markdown`.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    record = cv_record(results, metadata, weights, model_set)
    json_path = write_text(directory / CV_JSON, dump_json(record))
    markdown = cv_markdown(results, metadata, weights, model_set)
    md_path = write_text(directory / CV_MARKDOWN, markdown)
    return json_path, md_path
