"""Section on the two links of the residual scale model.

The links are compared by :mod:`vgsales.evaluation.scale_links`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from vgsales.evaluation.reports.common import markdown_table, to_jsonable
from vgsales.evaluation.reports.model_set import model_set_record
from vgsales.evaluation.scale_links import ScaleLinkComparison


def _bootstrap_p(value: float, n_resamples: int) -> str:
    if np.isnan(value):
        return ""
    # A share of zero only bounds the p-value by the number of replicates.
    return f"{value:.3g}" if value > 0.0 else f"< {1 / n_resamples:.2g}"


def scale_link_section(comparison: ScaleLinkComparison) -> list[str]:
    summary = comparison.summary()
    table = summary.reset_index()
    scores = pd.DataFrame(
        {
            "Method": table["method"],
            "Link": table["link"],
            "Coverage": table["coverage"],
            "Coverage spread": table["coverage_spread"],
            "Width log": table["width_log"],
            "Interval score log": table["interval_score_log"],
            "CRPS3 log": table["crps3_log"],
            "CRPS grid log": [
                "n/a" if np.isnan(v) else f"{v:.4f}" for v in table["crps_grid_log"]
            ],
            "At the floor": [f"{v:.1%}" for v in table["floored_share"]],
            "At the floor, top scores": [
                f"{v:.1%}" for v in table["top_floored_share"]
            ],
            "In set": ["yes" if v else "no" for v in table["in_set"]],
        }
    )
    tests = comparison.paired_tests().reset_index()
    level = next(iter(comparison.model_sets.values()))
    names = {
        "interval_score_log": "Interval score log",
        "crps3_log": "CRPS3 log",
        "crps_grid_log": "CRPS grid log",
    }
    paired = pd.DataFrame(
        {
            "Method": tests["method"],
            "Score": tests["score"].map(names),
            "Median difference": tests["median_diff"],
            "Folds better": [
                f"{better}/{n}"
                for better, n in zip(tests["n_better"], tests["n_folds"], strict=True)
            ],
            "p (folds)": [f"{v:.3g}" for v in tests["p_value"]],
            "p (titles)": [
                _bootstrap_p(v, level.n_resamples) for v in tests["p_titles"]
            ],
        }
    )
    return [
        "## Link of the scale model",
        "The methods that divide residuals by a fitted scale are refitted with "
        "both links on the same folds. With the identity link the scale model "
        "is a regression on the absolute residuals and its prediction is raised "
        "to the floor where it falls below; with the log link it is a "
        "regression on their logarithm. Coverage spread is the largest minus the "
        f"smallest coverage over {comparison.n_bins} bins of the point forecast. "
        "The shares at the floor are fold means over the validation rows and "
        "over the largest tenth of the calibration scores; when the second is "
        "high, the conformal quantile rests on residuals divided by the floor. "
        f"In set marks the links of the {1.0 - level.alpha:.0%} model confidence "
        "set by the interval score.",
        markdown_table(scores, index=False),
        "Differences are the log link minus the identity link, so negative "
        "values favour the log link. p (folds) is the signed-rank test of the "
        f"fold scores, whose smallest attainable value is {tests['p_min'].min():.4g}, "
        f"and p (titles) the bootstrap test over {level.n_groups} title groups, "
        "which does not describe changes between release years.",
        markdown_table(paired, index=False),
    ]


def scale_link_record(comparison: ScaleLinkComparison) -> dict[str, Any]:
    """Collect the comparison of the scale links in a JSON-ready dict."""
    return to_jsonable(
        {
            "n_bins": comparison.n_bins,
            "summary": comparison.summary().reset_index().to_dict("records"),
            "paired_tests": comparison.paired_tests().reset_index().to_dict("records"),
            "model_sets": {
                method: model_set_record(model_set)
                for method, model_set in comparison.model_sets.items()
            },
        }
    )
