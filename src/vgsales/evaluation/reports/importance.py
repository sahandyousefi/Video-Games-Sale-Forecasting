"""Report of the global and local explanations of the boosting models.

It holds the TreeSHAP importance of the models fitted on the development years
(:mod:`vgsales.explain.tree_shap`), with dependence plots and local explanations
of single rows (:mod:`vgsales.explain.local`) and, when requested, permutation
importance on the holdout (:mod:`vgsales.explain.permutation`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from vgsales.evaluation.reports.common import (
    METRIC_LABELS,
    dump_json,
    markdown_table,
    source_lines,
    to_jsonable,
    utc_now,
    write_text,
)
from vgsales.explain.permutation import (
    compare_rankings,
    grouped_shap_importance,
    rank_correlation,
)
from vgsales.explain.tree_shap import importance_table

if TYPE_CHECKING:
    from vgsales.explain.local import LocalExplanation
    from vgsales.explain.permutation import PermutationResult
    from vgsales.explain.tree_shap import ShapExplanation


SHAP_JSON = "shap_importance.json"
SHAP_MARKDOWN = "shap_importance.md"


def _local_record(local: LocalExplanation) -> dict[str, Any]:
    contributions = local.contributions.reset_index()
    return {
        "label": local.label,
        "base_value": local.base_value,
        "prediction": local.prediction,
        "predicted_sales": local.predicted_sales(),
        "contributions": contributions.to_dict(orient="records"),
    }


def _permutation_table(
    explanations: Mapping[str, ShapExplanation], permutation: PermutationResult
) -> tuple[pd.DataFrame, float]:
    """Permutation and SHAP importance of the first model by column group."""
    explanation = next(iter(explanations.values()))
    importance = permutation.importance()
    shap = grouped_shap_importance(explanation, permutation.groups)
    table = compare_rankings(importance["importance"], shap)
    table.insert(1, "std", importance["std"].loc[table.index])
    table.insert(0, "columns", importance["columns"].loc[table.index])
    return table, rank_correlation(table)


def _permutation_record(
    explanations: Mapping[str, ShapExplanation], permutation: PermutationResult
) -> dict[str, Any]:
    table, rho = _permutation_table(explanations, permutation)
    return {
        "model": next(iter(explanations)),
        "metric": permutation.metric,
        "baseline": permutation.baseline,
        "n_repeats": permutation.scores.shape[1],
        "rank_correlation": rho,
        "importance": table.reset_index().to_dict(orient="records"),
        "scores": permutation.scores.to_dict(orient="index"),
    }


def shap_record(
    explanations: Mapping[str, ShapExplanation],
    metadata: Mapping[str, Any] | None = None,
    local: Sequence[LocalExplanation] = (),
    permutation: PermutationResult | None = None,
) -> dict[str, Any]:
    """Collect the SHAP importance of each model in a JSON-ready dict.

    Parameters
    ----------
    explanations : mapping of str to ShapExplanation
        Explanations keyed by model name.
    metadata : mapping, optional
        Provenance as written by the command line.
    local : sequence of LocalExplanation, optional
        Decompositions of single rows.
    permutation : PermutationResult, optional
        Permutation importance of the first model on the holdout.

    Returns
    -------
    dict
        Keys ``metadata``, ``models`` and, when given, ``local_explanations``
        and ``permutation``. Each model holds the number of explained rows,
        the base value and the importance by input column and by model
        column, on the modelling scale.
    """
    models = {
        name: {
            "n_rows": len(item.values),
            "base_value": item.base_value,
            "importance_by_input": item.grouped_importance().to_dict(),
            "importance_by_model_column": item.importance().to_dict(),
        }
        for name, item in explanations.items()
    }
    record: dict[str, Any] = {"metadata": dict(metadata or {}), "models": models}
    if local:
        record["local_explanations"] = [_local_record(item) for item in local]
    if permutation is not None:
        record["permutation"] = _permutation_record(explanations, permutation)
    return to_jsonable(record)


def _top_columns(explanations: Mapping[str, ShapExplanation], top: int) -> pd.DataFrame:
    columns = {}
    for name, item in explanations.items():
        importance = item.importance().head(top)
        cells = [f"{column} ({value:.4f})" for column, value in importance.items()]
        columns[name] = cells + [""] * (top - len(cells))
    table = pd.DataFrame(columns, index=pd.RangeIndex(1, top + 1, name="rank"))
    return table


def _dependence_section(metadata: Mapping[str, Any]) -> list[str]:
    paths = metadata.get("dependence_figures") or {}
    if not paths:
        return []
    model = metadata.get("local_model", "the first model")
    images = [f"![Dependence on {column}]({path})" for column, path in paths.items()]
    return [
        "## Dependence plots",
        f"SHAP value of the most important ordered model columns of {model} "
        "against the value of the column, on the explained rows. Points are "
        "coloured by the rank of the release year where it is not the plotted "
        "column. Vertical spread at a given value reflects interactions with "
        "other columns.",
        "\n\n".join(images),
    ]


def _local_section(
    local: Sequence[LocalExplanation], metadata: Mapping[str, Any]
) -> list[str]:
    if not local:
        return []
    model = metadata.get("local_model", "the first model")
    selection = metadata.get("local_selection", "selected development rows")
    figures = metadata.get("local_figures") or []
    sections = [
        "## Local explanations",
        f"Additive decomposition of the {model} prediction for {selection}. "
        "Each term is the sum of the SHAP values of the model columns of one "
        "input column on the log(1 + sales) scale; the remaining columns are "
        "summed in the last term. The terms add up to the prediction minus "
        "the expected prediction, and a term t multiplies the forecast of "
        "1 + sales by exp(t).",
    ]
    for position, item in enumerate(local):
        table = item.contributions.rename(columns={"value": "input value"})
        sections += [
            f"### {item.label}",
            f"Predicted sales {item.predicted_sales():.4f} million units; "
            f"prediction {item.prediction:.4f} and expected prediction "
            f"{item.base_value:.4f} on the log(1 + sales) scale.",
            markdown_table(table),
        ]
        if position < len(figures):
            sections.append(
                f"![Local explanation of {item.label}]({figures[position]})"
            )
    return sections


def _permutation_section(
    explanations: Mapping[str, ShapExplanation],
    permutation: PermutationResult | None,
    metadata: Mapping[str, Any],
) -> list[str]:
    if permutation is None:
        return []
    model = next(iter(explanations))
    label = METRIC_LABELS.get(permutation.metric, permutation.metric)
    table, rho = _permutation_table(explanations, permutation)
    holdout = metadata.get("dataset", {}).get("holdout", {})
    rows = "the holdout rows"
    if holdout:
        rows = (
            f"{holdout['n_rows']} holdout rows released {holdout['first_year']} "
            f"to {holdout['last_year']}"
        )
    out = pd.DataFrame(index=table.index)
    out["columns"] = table["columns"]
    out["permutation mean (sd)"] = [
        f"{m:.4f} (n/a)" if np.isnan(sd) else f"{m:.4f} ({sd:.4f})"
        for m, sd in zip(table["permutation"], table["std"], strict=True)
    ]
    out["rank"] = table["permutation_rank"].map("{:g}".format)
    out["SHAP"] = table["shap"]
    out["SHAP rank"] = table["shap_rank"].map("{:g}".format)
    agreement = (
        f"The Spearman rank correlation of the two rankings is {rho:.3f}."
        if np.isfinite(rho)
        else "The rank correlation is undefined for these rankings."
    )
    return [
        "## Permutation importance on the holdout",
        f"The {model} model fitted on the development years scores "
        f"{label} = {permutation.baseline:.4f} on {rows}. The columns of each "
        "group are permuted jointly across these rows "
        f"{permutation.scores.shape[1]} times, and the importance is the mean "
        f"increase of the {label} (Breiman, 2001; Fisher et al., 2019). Linked "
        "columns form one group: the critic score with its missingness "
        "indicator, and the release month with its quarter and holiday flag. "
        "SHAP is the grouped mean absolute SHAP value on the explained "
        "development rows. Permutation importance measures reliance on a "
        "group for held-out accuracy, SHAP the size of its attributions, so the "
        "rankings need not agree. Because the holdout spans few release years, "
        "columns that vary mainly between years, such as the release year, "
        "change little under permutation and score low by construction.",
        markdown_table(out),
        agreement,
    ]


def shap_markdown(
    explanations: Mapping[str, ShapExplanation],
    metadata: Mapping[str, Any] | None = None,
    top: int = 15,
    local: Sequence[LocalExplanation] = (),
    permutation: PermutationResult | None = None,
) -> str:
    """Render the SHAP importance of several models as a markdown document.

    Parameters
    ----------
    explanations : mapping of str to ShapExplanation
        Explanations keyed by model name, computed on the same rows.
    metadata : mapping, optional
        Keys ``source``, ``version``, ``created``, ``config``, ``dataset``,
        ``skipped_models``, ``explained_rows``, ``figures``,
        ``dependence_figures``, ``local_model``, ``local_selection`` and
        ``local_figures`` as written by the command line.
    top : int, default 15
        Number of model columns listed per model.
    local : sequence of LocalExplanation, optional
        Decompositions of single rows, listed in order.
    permutation : PermutationResult, optional
        Permutation importance of the first model on the holdout, compared
        with its grouped SHAP importance.

    Returns
    -------
    str
        Markdown document.
    """
    if not explanations:
        raise ValueError("explanations must not be empty")
    metadata = metadata or {}
    rows = metadata.get("explained_rows", {})
    n_rows = len(next(iter(explanations.values())).values)
    n_available = rows.get("n_available", n_rows)
    subset = (
        f"a random subsample of {n_rows} of the {n_available} development rows"
        if n_rows < n_available
        else f"all {n_rows} development rows"
    )
    tuned = metadata.get("tuned_params") or {}
    params = "configured parameters"
    if tuned:
        params += f" (tuned parameters for {', '.join(tuned)})"
    holdout_note = (
        "The holdout is used only for the permutation importance below."
        if permutation is not None
        else "The holdout is not used."
    )
    sections = [
        "# SHAP importance",
        "\n".join(source_lines(metadata, scores=False)),
        "## Method",
        f"Each model is fitted once on all development years with its {params} "
        "and explained by path-dependent TreeSHAP "
        f"(Lundberg et al., 2020) on {subset}. SHAP values are on the "
        "log(1 + sales) scale, where they add up to the prediction of the "
        "model. The importance of an input column is the mean absolute value "
        "of the sum of the SHAP values of its model columns (one-hot "
        "indicators, frequency and target encodings). Columns that carry "
        "related information share credit according to the splits of each "
        "model, so the ranking describes the fitted models, not causal effects "
        f"of the features. {holdout_note}",
        "## Importance by input column",
        "Mean absolute SHAP value. Input columns are sorted by their importance "
        "under the first model.",
        markdown_table(importance_table(explanations)),
        f"## Most important model columns (at most {top} per model)",
        markdown_table(_top_columns(explanations, top)),
    ]
    figures = metadata.get("figures") or {}
    if figures:
        sections.append("## Figures")
        for name, paths in figures.items():
            sections.append(
                f"![Global SHAP importance of {name}]({paths['importance']})\n\n"
                f"![SHAP values of {name} by row]({paths['summary']})"
            )
    sections += _dependence_section(metadata)
    sections += _local_section(local, metadata)
    sections += _permutation_section(explanations, permutation, metadata)
    return "\n\n".join(sections) + "\n"


def write_shap_report(
    explanations: Mapping[str, ShapExplanation],
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
    top: int = 15,
    local: Sequence[LocalExplanation] = (),
    permutation: PermutationResult | None = None,
) -> tuple[Path, Path]:
    """Write ``shap_importance.json`` and ``shap_importance.md`` to ``directory``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    record = shap_record(explanations, metadata, local, permutation)
    json_path = write_text(directory / SHAP_JSON, dump_json(record))
    markdown = shap_markdown(
        explanations, metadata, top=top, local=local, permutation=permutation
    )
    md_path = write_text(directory / SHAP_MARKDOWN, markdown)
    return json_path, md_path
