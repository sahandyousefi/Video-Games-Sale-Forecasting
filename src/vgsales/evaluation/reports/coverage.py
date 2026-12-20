"""Coverage tables and backtests of interval forecasts.

The sections are shared by the interval, bundle and reconciliation reports:
coverage by group (:mod:`vgsales.evaluation.coverage`), the Kupiec and
Christoffersen backtests (:mod:`vgsales.evaluation.backtest`) and the bounds on
the miss rate under right-censoring (:mod:`vgsales.evaluation.censoring`).
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from vgsales.evaluation.coverage import (
    FORECAST_BIN,
    METHOD_COLUMN,
    coverage_homogeneity,
)
from vgsales.evaluation.reports.common import format_p, markdown_table

INTERVAL_COLUMNS = (
    ("coverage", "Coverage"),
    ("below", "Below"),
    ("above", "Above"),
    ("width_log", "Width log"),
    ("interval_score_log", "Interval score log"),
    ("interval_score", "Interval score"),
    ("crps3_log", "CRPS3 log"),
    ("crps3", "CRPS3"),
    ("crps_log", "CRPS log"),
    ("crps_grid_log", "CRPS grid log"),
    ("crps_grid", "CRPS grid"),
    ("rmsle", "RMSLE"),
)
YEAR_COLUMNS = (
    ("n", "Rows"),
    ("coverage", "Coverage"),
    ("coverage_low", "Wilson low"),
    ("coverage_high", "Wilson high"),
    ("below", "Below"),
    ("above", "Above"),
)
BACKTEST_TESTS: Final = (
    "LR uc is the proportion-of-failures statistic of Kupiec (1995) for a miss "
    "rate of alpha = {alpha:g}, with 1 degree of freedom. LR ind is the "
    "statistic of Christoffersen (1998) for independent misses against a "
    "first-order Markov chain, with 1 degree of freedom, and LR cc tests both "
    "properties jointly, with 2. pi 01 and pi 11 are the miss rates after a hit "
    "and after a miss; pi 11 above pi 01 means that misses cluster in time, as "
    "they do when the releases of a period share market conditions that the "
    "features do not describe. The distributions are asymptotic, and the "
    "independence test has little power against weak clustering at these "
    "sample sizes."
)


def coverage_pivot(table: pd.DataFrame, label: str) -> pd.DataFrame:
    """Coverage of each method by group, with the group size, in wide form.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`vgsales.evaluation.coverage.coverage_table`.
    label : str
        Name of the group column.

    Returns
    -------
    pandas.DataFrame
        Indexed by group, with column ``n`` and one coverage column per
        method in the order of ``table``.
    """
    methods = list(dict.fromkeys(table[METHOD_COLUMN]))
    wide = table.pivot(index=label, columns=METHOD_COLUMN, values="coverage")
    sizes = table.drop_duplicates(label).set_index(label)["n"]
    out = pd.concat([sizes.rename("n"), wide.loc[:, methods]], axis=1)
    out.index.name = label
    out.columns.name = None
    return out


def forecast_section(by_forecast: pd.DataFrame, alpha: float) -> list[str]:
    n_bins = by_forecast[FORECAST_BIN].nunique()
    table = pd.DataFrame(
        {
            "Method": by_forecast[METHOD_COLUMN],
            "Bin": by_forecast[FORECAST_BIN].astype(int),
            "Forecast range": [
                f"{low:.3f} to {high:.3f}"
                for low, high in zip(
                    by_forecast["forecast_low"],
                    by_forecast["forecast_high"],
                    strict=True,
                )
            ],
            "n": by_forecast["n"].astype(int),
            "Coverage (95% CI)": [
                f"{c:.3f} ({lo:.3f}, {hi:.3f})"
                for c, lo, hi in zip(
                    by_forecast["coverage"],
                    by_forecast["coverage_low"],
                    by_forecast["coverage_high"],
                    strict=True,
                )
            ],
            "Below": by_forecast["below"],
            "Above": by_forecast["above"],
            "Width log": by_forecast["width_log"],
            "Interval score log": by_forecast["interval_score_log"],
        }
    )
    tests = coverage_homogeneity(by_forecast, alpha)
    summary = pd.DataFrame(
        {
            "Chi-square": [f"{v:.1f}" for v in tests["statistic"]],
            "dof": tests["dof"].astype(int),
            "p-value": [f"{v:.3g}" for v in tests["p_value"]],
            "Spread": tests["spread"],
            "Max deviation": tests["max_deviation"],
        },
        index=tests.index.rename("Method"),
    )
    return [
        "## Coverage by forecast range",
        f"The out-of-fold rows of each method are split into {n_bins} bins of "
        "equal size by the method's own point forecast, numbered from the "
        "lowest; the forecast range is in millions of units. Pooled coverage "
        "can be close to the nominal level while the intervals are too "
        "narrow for small releases and too wide for large ones, when the "
        "spread of the errors on the log(1 + sales) scale depends on the "
        "size of the release. Below and Above are the shares under and over "
        "the interval, and Width log and Interval score log are means on the "
        "log(1 + sales) scale. Coverage intervals are Wilson intervals.",
        markdown_table(table, float_format="{:.3f}", index=False),
        "Pearson's chi-square test of independence between coverage and bin "
        f"tests equal coverage across bins, with {n_bins - 1} degrees of "
        "freedom. It treats rows as independent, which titles of one release "
        "year are not, so the p-value is approximate. Spread is the largest "
        "minus the smallest bin coverage, and Max deviation the largest "
        "distance of a bin coverage from the nominal level.",
        markdown_table(summary, float_format="{:.3f}"),
    ]


def backtest_markdown(table: pd.DataFrame, label: str) -> str:
    rows = pd.DataFrame(index=table.index.rename(label))
    rows["Releases"] = table["n"].astype(int)
    rows["Misses"] = table["misses"].astype(int)
    rows["Miss rate"] = [f"{v:.3f}" for v in table["miss_rate"]]
    for test in ("uc", "ind", "cc"):
        rows[f"LR {test}"] = [f"{v:.2f}" for v in table[f"lr_{test}"]]
        rows[f"p {test}"] = [f"{v:.3g}" for v in table[f"p_{test}"]]
    for column in ("pi_01", "pi_11"):
        rows[column.replace("_", " ")] = [
            "n/a" if np.isnan(v) else f"{v:.3f}" for v in table[column]
        ]
    return markdown_table(rows)


def backtest_section(backtests: pd.DataFrame, alpha: float) -> list[str]:
    return [
        "## Backtests of interval misses",
        "The pooled out-of-fold rows of each method are put in order of release "
        "month, with the releases of one month in a random order drawn with the "
        "configured seed, since the extract is sorted by sales. A row is a miss "
        "when its observed sales lie outside its interval. "
        + BACKTEST_TESTS.format(alpha=alpha)
        + " The rows of one validation year are forecast by the model of one "
        "fold, so a fold whose model is biased also produces a run of misses.",
        backtest_markdown(backtests, "Method"),
    ]


def miss_bounds_section(bounds: pd.DataFrame, alpha: float) -> list[str]:
    """Section on the miss rate when recent sales are still accumulating."""
    out = pd.DataFrame(index=bounds.index.rename("Release year"))
    for column, label in (
        ("n", "Releases"),
        ("n_censored", "Censored"),
        ("settled", "Settled misses"),
        ("open", "Open"),
        ("recorded", "Miss rate as recorded"),
    ):
        out[label] = bounds[column]
    for name, label in (
        ("miss", "Miss rate bounds"),
        ("below", "Below"),
        ("above", "Above"),
        ("limit", "95% limits"),
    ):
        out[label] = [
            f"{low:.3f} to {high:.3f}"
            for low, high in zip(
                bounds[f"{name}_low"], bounds[f"{name}_high"], strict=True
            )
        ]
    out[f"p (rate at most {alpha:g})"] = bounds["p_value"].map(format_p)
    return [
        "## Miss rate under right-censoring",
        "The recorded sales of a release inside the censoring window are a lower "
        "bound of its lifetime sales. Recorded sales above the interval settle a "
        "miss; every other censored release is open, since later sales can move "
        "it into the interval or past it. The miss rate is therefore only known "
        "to lie between the share of settled misses and that share plus the "
        "share of open releases (Manski, 2003), and the shares below and above "
        "the interval have bounds of their own. The rate as recorded, which the "
        "coverage above uses, lies within the bounds. The limits add sampling "
        "error by the exact method of Clopper and Pearson (1934). The p-value "
        f"tests a miss rate of at most {alpha:g} with the settled misses, so a "
        "small value is evidence of undercoverage whatever the open releases "
        "turn out to sell, while a large one is not evidence of calibration. "
        "Releases are treated as independent.",
        markdown_table(out),
    ]
