"""Section on the year-by-year coverage of adaptive conformal intervals.

The intervals are evaluated by :mod:`vgsales.evaluation.adaptive`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import numpy as np
import pandas as pd

from vgsales.evaluation.adaptive import (
    SPLIT_METHOD,
    AdaptiveConformalResult,
    adaptive_summary,
    adaptive_table,
)
from vgsales.evaluation.coverage import METHOD_COLUMN
from vgsales.evaluation.reports.common import markdown_table, to_jsonable

_ADAPTIVE_LABELS: Final = {
    "mean_coverage": "Mean coverage",
    "pooled_coverage": "Pooled coverage",
    "deviation": "Deviation",
    "bound": "Bound",
    "max_deviation": "Max deviation",
    "rms_deviation": "RMS deviation",
    "mean_width_log": "Width log",
    "n_unbounded": "Unbounded",
    "n_empty": "Empty",
    "final_level": "Final level",
}


def adaptive_pivot(table: pd.DataFrame, value: str = "coverage") -> pd.DataFrame:
    """Per-year values of each adaptive method, with the year size, in wide form.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`vgsales.evaluation.adaptive.adaptive_table`.
    value : str, default "coverage"
        Column of ``table`` to spread, for example ``coverage`` or ``level``.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``release_year`` when every block is one year, and by the
        year range ``years`` otherwise, with column ``n`` and one column per
        method in the order of ``table``.
    """
    methods = list(dict.fromkeys(table[METHOD_COLUMN]))
    single = bool((table["val_start"] == table["val_end"]).all())
    label = "release_year" if single else "years"
    if single:
        keys = table["val_start"]
    else:
        keys = table["val_start"].astype(str) + "-" + table["val_end"].astype(str)
    frame = table.assign(**{label: keys.to_numpy()})
    wide = frame.pivot(index=label, columns=METHOD_COLUMN, values=value)
    sizes = frame.drop_duplicates(label).set_index(label)["n"]
    out = pd.concat([sizes.rename("n"), wide.loc[:, methods]], axis=1)
    out.index.name = label
    out.columns.name = None
    return out


def _adaptive_summary_table(
    results: Mapping[str, AdaptiveConformalResult],
) -> pd.DataFrame:
    table = adaptive_summary(results).loc[:, list(_ADAPTIVE_LABELS)]
    # The bound does not exist for a fixed level; n/a reads better than inf.
    table["bound"] = table["bound"].where(np.isfinite(table["bound"]))
    for column in ("n_unbounded", "n_empty"):
        table[column] = table[column].astype(int)
    table = table.rename(columns=_ADAPTIVE_LABELS)
    table.index.name = "Method"
    return table


def adaptive_section(
    results: Mapping[str, AdaptiveConformalResult], metadata: Mapping[str, Any]
) -> list[str]:
    settings = metadata.get("config", {}).get("intervals", {})
    first = next(iter(results.values()))
    n_steps = len(first.per_step)
    point = settings.get("point_model", "the point model")
    calibration = settings.get("calibration_years")
    calibrated = (
        f"calibrated on their latest {calibration} years"
        if calibration
        else "calibrated on their latest years"
    )
    table = adaptive_table(results)
    sections = [
        "## Adaptive conformal intervals",
        f"Adaptive conformal inference (Gibbs and Candès, 2021) over the last "
        f"{n_steps} development years, one year per step. For each year the "
        f"point model ({point}) is refitted on the earlier years and "
        f"{calibrated}. {SPLIT_METHOD} is the split conformal interval of that "
        "fit at the nominal level; aci_g starts at the nominal level and, after "
        "each year, adds g times the nominal miscoverage minus the miscoverage "
        "of the year to its working level. All methods share the point "
        "forecasts and calibration scores, so their differences come from the "
        "level alone. Mean coverage weights every year equally, pooled "
        "coverage every row. Deviation is the distance of the mean yearly "
        "miscoverage from alpha, and Bound is the guarantee of Gibbs and "
        "Candès on it, (max(a1, 1 - a1) + g) / (g T) with a1 the initial level "
        "and T the number of years, which holds for any sequence of data but "
        "is loose over few years. Max and RMS deviation are the largest and "
        "the root mean square distance of the yearly coverage from the "
        "nominal level. Width log averages the bounded years on the "
        "log(1 + sales) scale; a working level at or below zero gives an "
        "unbounded interval, and one at or above one an empty set.",
        markdown_table(_adaptive_summary_table(results)),
        "### Coverage by release year",
        markdown_table(adaptive_pivot(table, "coverage")),
    ]
    adaptive = table[table[METHOD_COLUMN] != SPLIT_METHOD]
    if len(adaptive):
        sections += [
            "### Working level by release year",
            "Level used for the intervals of each year, before its update.",
            markdown_table(adaptive_pivot(adaptive, "level")),
        ]
    return sections


def adaptive_record(results: Mapping[str, AdaptiveConformalResult]) -> dict[str, Any]:
    """Collect the year-by-year adaptive conformal results in a JSON-ready dict."""
    first = next(iter(results.values()))
    return to_jsonable(
        {
            "alpha": first.alpha,
            "initial": first.initial,
            "summary": adaptive_summary(results).reset_index().to_dict("records"),
            "per_year": adaptive_table(results).to_dict(orient="records"),
        }
    )
