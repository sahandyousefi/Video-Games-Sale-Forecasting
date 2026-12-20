"""Section and record of a model confidence set.

The set is computed by :mod:`vgsales.evaluation.model_set`.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import pandas as pd

from vgsales.evaluation.model_set import ModelConfidenceSet
from vgsales.evaluation.reports.common import METRIC_LABELS, markdown_table, to_jsonable

_LOSS_NAMES: Final = {
    "rmsle": "squared log error",
    "mae_log": "absolute log error",
    "rmse": "squared error",
    "mae": "absolute error",
    "interval_score_log": "interval score on the log scale",
}


def model_set_section(result: ModelConfidenceSet, subject: str) -> list[str]:
    """Section on a model confidence set; ``subject`` names what is compared."""
    table = result.table
    squared = result.metric in ("rmsle", "rmse")
    label = METRIC_LABELS.get(result.metric, result.metric)
    pooled = np.sqrt(table["mean_loss"]) if squared else table["mean_loss"]
    last = table["step"] == len(table)
    out = pd.DataFrame(index=table.index.rename(subject.removesuffix("s")))
    out[f"{label} pooled"] = pooled
    out["step"] = [
        "last" if is_last else str(step)
        for step, is_last in zip(table["step"], last, strict=True)
    ]
    out["t"] = table["statistic"]
    out["p (step)"] = table["step_p_value"]
    out["p (set)"] = table["p_value"]
    out["in set"] = ["yes" if member else "no" for member in table["in_set"]]
    level = f"{1.0 - result.alpha:.0%}"
    loss = _LOSS_NAMES.get(result.metric, result.metric)
    text = (
        f"The model confidence set (Hansen et al., 2011) holds the {subject} "
        "that the data do not separate from the best one: it contains the best "
        f"with {level} confidence. The loss of a release is the {loss}. "
        "Each step tests whether the remaining entries have equal expected "
        "loss and removes the one with the largest standardized mean loss "
        "relative to their average (t). The steps run to the last entry; p "
        "(step) is the p-value of the test at which an entry is removed and p "
        "(set) the largest p-value up to that step, so an entry belongs to the "
        f"set when p (set) is at least {result.alpha:g}. The p-values come "
        f"from {result.n_resamples} bootstrap replicates of the "
        f"{result.n_groups} title groups of the {result.n_rows} out-of-fold "
        "rows. They describe the sampling of titles within the validation "
        "years, not changes of the ranking from year to year."
    )
    return [
        "## Model confidence set",
        text,
        f"{level} set: {', '.join(result.members)}.",
        markdown_table(out),
    ]


def model_set_record(result: ModelConfidenceSet) -> dict[str, Any]:
    """Collect a model confidence set in a JSON-ready dict."""
    record = {
        "metric": result.metric,
        "alpha": result.alpha,
        "n_rows": result.n_rows,
        "n_groups": result.n_groups,
        "n_resamples": result.n_resamples,
        "members": list(result.members),
        "table": result.table.to_dict(orient="index"),
    }
    return to_jsonable(record)
