"""Report of the realized newsvendor costs of production quantities.

The quantities are set from the predictive distributions and from the point
forecast (:mod:`vgsales.evaluation.decisions`), and compared by the Murphy
diagrams of :mod:`vgsales.evaluation.murphy`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import pandas as pd

from vgsales.evaluation.cv import FOLD_KEYS
from vgsales.evaluation.decisions import POINT_RULES, DecisionEvaluation
from vgsales.evaluation.reports.common import (
    dump_json,
    fold_table,
    markdown_table,
    source_lines,
    to_jsonable,
    utc_now,
    write_text,
)

DECISION_JSON: Final = "decision_costs.json"
DECISION_MARKDOWN: Final = "decision_costs.md"


def _decision_cost_table(evaluation: DecisionEvaluation) -> pd.DataFrame:
    summary = evaluation.summary().reset_index()
    return pd.DataFrame(
        {
            "Fractile": [f"{t:.3f}" for t in summary["fractile"]],
            "Rule": summary["rule"].to_numpy(),
            "Releases": summary["n"].to_numpy(),
            "Mean cost": summary["cost"].to_numpy(),
            "Fold mean cost": summary["fold_cost"].to_numpy(),
            "Relative cost": summary["relative_cost"].to_numpy(),
            "In stock": summary["in_stock"].to_numpy(),
            "Quantity / demand": summary["quantity_ratio"].to_numpy(),
        }
    )


def _decision_test_table(evaluation: DecisionEvaluation) -> pd.DataFrame:
    tests = evaluation.paired_tests().reset_index()
    return pd.DataFrame(
        {
            "Fractile": [f"{t:.3f}" for t in tests["fractile"]],
            "Rule": tests["rule"].to_numpy(),
            "Cheaper than point": [
                f"{b} of {n}"
                for b, n in zip(tests["n_better"], tests["n_folds"], strict=True)
            ],
            "Mean difference": tests["mean_diff"].to_numpy(),
            "W+": [f"{v:g}" for v in tests["statistic"]],
            "p-value": [f"{v:.3g}" for v in tests["p_value"]],
            "Smallest p-value": [f"{v:.3g}" for v in tests["p_min"]],
        }
    )


def _decision_cost_settings(evaluation: DecisionEvaluation) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Underage cost": [f"{c:g}" for c in evaluation.underage_costs],
            "Overage cost": f"{evaluation.overage_cost:g}",
            "Critical fractile": [f"{t:.3f}" for t in evaluation.fractiles],
        }
    )


def _decision_markup_table(evaluation: DecisionEvaluation) -> pd.DataFrame:
    markups = evaluation.markups
    table = markups.pivot(index=FOLD_KEYS[0], columns="fractile", values="markup")
    table.columns = [f"markup at {t:.3f}" for t in table.columns]
    sizes = markups.groupby(FOLD_KEYS[0])["n_calibration"].first()
    table.insert(0, "calibration rows", sizes.loc[table.index].to_numpy())
    return table


def _murphy_markdown_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = summary.reset_index()

    def flag(values: pd.Series) -> list[str]:
        return ["yes" if value else "no" for value in values]

    return pd.DataFrame(
        {
            "Fractile": [f"{t:.3f}" for t in rows["fractile"]],
            "Rule": rows["rule"],
            "Below point": rows["share_below"],
            "Above point": rows["share_above"],
            "Dominates point": flag(rows["dominates_point"]),
            "Dominated by point": flag(rows["dominated_by_point"]),
        }
    )


def _murphy_section(
    evaluation: DecisionEvaluation, metadata: Mapping[str, Any]
) -> list[str]:
    sections = [
        "## Murphy diagrams",
        "The mean cost ranks the rules by one scoring function, the pinball "
        "loss in units. Every scoring function under which the quantile at the "
        "fractile is the optimal order is a mixture of elementary scores "
        "S(x, y) = (1{y < x} - tau)(1{theta < x} - 1{theta < y}) over "
        "thresholds theta (Ehm et al., 2016). The Murphy diagram plots the "
        "mean elementary score of each rule against theta; its area is the "
        "mean pinball loss, the mean cost divided by c_u + c_o. The table "
        f"gives, at each fractile, the shares of {evaluation.n_thresholds} "
        "thresholds spaced evenly in log(1 + theta) over the range of the "
        "quantities and the demand at which a rule scores below and above "
        "point. A rule dominates point when its curve lies on or below that of "
        "point at every threshold, checked exactly at the jumps of the curves; "
        "it then scores no worse under every such scoring function, on these "
        "releases. Curves that cross rank the rules differently for different "
        "cost structures. Dominance describes the sample; it is not a test.",
        markdown_table(
            _murphy_markdown_table(evaluation.murphy_summary()),
            float_format="{:.3f}",
            index=False,
        ),
    ]
    figure = metadata.get("figure")
    if figure:
        sections.append(f"![Murphy diagrams of the quantity rules]({figure})")
    return sections


def decision_markdown(
    evaluation: DecisionEvaluation, metadata: Mapping[str, Any] | None = None
) -> str:
    """Render the decision-based evaluation as a markdown document.

    Parameters
    ----------
    evaluation : DecisionEvaluation
        Output of :func:`vgsales.evaluation.decisions.evaluate_decisions`.
    metadata : mapping, optional
        As for :func:`interval_markdown`.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    intervals = metadata.get("config", {}).get("intervals", {})
    point = intervals.get("point_model", "the point model")
    scale = intervals.get("scale_model", "the scale model")
    years = intervals.get("calibration_years")
    latest = f"latest {years} training years" if years else "latest training years"
    distributions = ", ".join(r for r in evaluation.rules if r not in POINT_RULES)
    sections = [
        "# Decision costs",
        "\n".join(source_lines(metadata, scores=False)),
        "## Design",
        "Every validation release of the expanding-window folds receives one "
        "quantity per rule and critical fractile. A quantity q for demand y "
        "(millions of units) costs c_u max(y - q, 0) + c_o max(q - y, 0); the "
        "expected cost under a predictive distribution is lowest at its "
        "quantile at the critical fractile c_u / (c_u + c_o). The "
        f"distributions ({distributions}; point model: {point}, scale model: "
        f"{scale}) order that quantile. point orders the point forecast of "
        f"{point} fitted on all training years, whatever the costs. "
        "point_markup raises that forecast by a markup on the log(1 + sales) "
        "scale, the one-sided conformal quantile at the fractile of the signed "
        f"residuals of the {latest}, predicted by the same model fitted on the "
        "earlier years. Quantities below zero are raised to zero.",
        markdown_table(_decision_cost_settings(evaluation), index=False),
        "## Folds",
        markdown_table(fold_table(evaluation.folds), index=False),
        "## Costs",
        "Mean cost is the cost per release pooled over all validation "
        "releases, and Fold mean cost the mean over folds of the cost per "
        "release of each fold, with c_u and c_o as costs per million units. "
        "Relative "
        "cost divides the mean cost by that of point at the same fractile; "
        "below one the rule is cheaper. In stock is the share of releases with "
        "q at least y, which a calibrated quantile at the fractile matches; "
        "Quantity / demand is the total quantity over the total demand. Unit "
        "sales are heavy tailed, so a few large releases account for much of "
        "every mean cost.",
        markdown_table(_decision_cost_table(evaluation), index=False),
        "## Paired comparison",
        "Differences of the fold mean costs, rule minus point, with the "
        "two-sided Wilcoxon signed-rank test. A negative mean difference "
        "favours the rule. The folds of an expanding window share training "
        "rows, so the test is descriptive.",
        markdown_table(_decision_test_table(evaluation), index=False),
        "## Markups",
        "Markup of point_markup on the log(1 + sales) scale by fold, with the "
        "number of calibration residuals behind it.",
        markdown_table(_decision_markup_table(evaluation)),
        *_murphy_section(evaluation, metadata),
        "## References",
        "Arrow, K. J., Harris, T. and Marschak, J. (1951). Optimal inventory "
        "policy. Econometrica, 19(3), 250-272.\n\n"
        "Ehm, W., Gneiting, T., Jordan, A. and Krüger, F. (2016). Of quantiles "
        "and expectiles: consistent scoring functions, Choquet representations "
        "and forecast rankings. Journal of the Royal Statistical Society: "
        "Series B, 78(3), 505-562.\n\n"
        "Gneiting, T. (2011). Quantiles as optimal point forecasts. "
        "International Journal of Forecasting, 27(2), 197-207.",
    ]
    return "\n\n".join(sections) + "\n"


def decision_record(
    evaluation: DecisionEvaluation, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Collect the decision costs in a JSON-ready dict."""
    return to_jsonable(
        {
            "metadata": dict(metadata or {}),
            "rules": list(evaluation.rules),
            "underage_costs": list(evaluation.underage_costs),
            "overage_cost": evaluation.overage_cost,
            "fractiles": list(evaluation.fractiles),
            "folds": evaluation.folds.to_dict(orient="records"),
            "summary": evaluation.summary().reset_index().to_dict(orient="records"),
            "paired_tests": evaluation.paired_tests()
            .reset_index()
            .to_dict(orient="records"),
            "per_fold": evaluation.per_fold.to_dict(orient="records"),
            "markups": evaluation.markups.to_dict(orient="records"),
            "murphy": {
                "n_thresholds": evaluation.n_thresholds,
                "summary": evaluation.murphy_summary()
                .reset_index()
                .to_dict(orient="records"),
                "curves": evaluation.murphy_curves().to_dict(orient="records"),
            },
        }
    )


def write_decision_report(
    evaluation: DecisionEvaluation,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``decision_costs.json`` and ``decision_costs.md``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    json_path = write_text(
        directory / DECISION_JSON, dump_json(decision_record(evaluation, metadata))
    )
    md_path = write_text(
        directory / DECISION_MARKDOWN, decision_markdown(evaluation, metadata)
    )
    return json_path, md_path
