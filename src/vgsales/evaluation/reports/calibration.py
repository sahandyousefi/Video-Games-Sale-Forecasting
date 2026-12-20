"""PIT tables and quantile-grid scores of the predictive distributions.

The statistics are computed by :mod:`vgsales.evaluation.probabilistic`.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from vgsales.evaluation.interval_cv import (
    IntervalCVResult,
    grid_pit_table,
    weighted_grid_table,
)
from vgsales.evaluation.reports.common import markdown_table


def _bin_label(lower: float, upper: float) -> str:
    return f"[{lower:g}, {upper:g}]" if upper >= 1.0 else f"[{lower:g}, {upper:g})"


def pit_summary(table: pd.DataFrame, statistic: str = "chi_square") -> pd.DataFrame:
    """Arrange stacked PIT histograms with one row per method.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`vgsales.evaluation.interval_cv.pit_table` or
        :func:`vgsales.evaluation.interval_cv.distribution_pit_table`.
    statistic : str, default "chi_square"
        Name of the column that holds the test statistic.

    Returns
    -------
    pandas.DataFrame
        Indexed by method, followed by the row ``expected``; one share
        column per bin, labelled by its levels, and the columns
        ``statistic`` and ``p_value`` (NaN for ``expected``).
    """
    labels = [
        _bin_label(lo, hi)
        for lo, hi in zip(table["lower"], table["upper"], strict=True)
    ]
    frame = table.assign(bin=labels)
    order = list(dict.fromkeys(labels))
    shares = frame.pivot(index="method", columns="bin", values="share")
    methods = list(dict.fromkeys(frame["method"]))
    out = shares.loc[methods, order]
    tests = frame.drop_duplicates("method").set_index("method")
    out[statistic] = tests.loc[methods, "statistic"]
    out["p_value"] = tests.loc[methods, "p_value"]
    first = frame[frame["method"] == methods[0]]
    expected = dict(zip(first["bin"], first["expected"], strict=True))
    out.loc["expected"] = [*(expected[label] for label in order), np.nan, np.nan]
    out.index.name = "method"
    out.columns.name = None
    return out


def pit_markdown(
    summary: pd.DataFrame, label: str = "Chi-square", fmt: str = "{:.1f}"
) -> pd.DataFrame:
    out = pd.DataFrame(index=summary.index)
    for column in summary.columns[:-2]:
        out[column] = [f"{v:.3f}" for v in summary[column]]
    test = summary.columns[-2]
    out[label] = ["" if np.isnan(v) else fmt.format(v) for v in summary[test]]
    out["p-value"] = ["" if np.isnan(v) else f"{v:.3g}" for v in summary["p_value"]]
    out = out.rename(index={"expected": "Expected"})
    return out


def _weighted_markdown(table: pd.DataFrame) -> pd.DataFrame:
    labels = {"lower": "Lower tail", "center": "Centre", "upper": "Upper tail"}
    out = pd.DataFrame(index=table.index.rename("Method"))
    for suffix, unit in (("_log", " log"), ("", "")):
        for emphasis, label in labels.items():
            out[f"{label}{unit}"] = table[f"crps_grid_{emphasis}{suffix}"]
    for emphasis, label in labels.items():
        out[f"{label} share"] = [f"{v:.1%}" for v in table[f"{emphasis}_share"]]
    return out


def grid_section(results: Mapping[str, IntervalCVResult]) -> list[str]:
    table = grid_pit_table(results)
    if table is None:
        return []
    n_levels = len(next(r.grid_levels for r in results.values() if r.has_grid))
    summary = pit_summary(table)
    # Grid bins are narrow, so shares are given in percent and bins by number.
    shares = summary.iloc[:, :-2] * 100.0
    out = pd.DataFrame(index=summary.index)
    for k, column in enumerate(shares.columns, start=1):
        out[str(k)] = [f"{v:.1f}" for v in shares[column]]
    out["Chi-square"] = [
        "" if np.isnan(v) else f"{v:.1f}" for v in summary["chi_square"]
    ]
    out["p-value"] = ["" if np.isnan(v) else f"{v:.3g}" for v in summary["p_value"]]
    out = out.rename(index={"expected": "Expected"})
    return [
        "## Quantile grid",
        f"Predictive distributions are also scored on the grid of {n_levels} "
        f"levels k / {n_levels + 1}: by the mean pinball loss over the grid, "
        "which approximates the CRPS (CRPS grid, on the log(1 + sales) scale "
        "and in millions of units), and by the PIT binned between consecutive "
        "grid quantiles. Quantile regression on the grid is scored on its own "
        "quantiles and the Gaussian and Student-t distributions on theirs, so "
        "the CRPS grid "
        "columns compare the two on equal terms. The table gives the share of "
        f"observations, in percent, in each of the {n_levels + 1} bins, "
        "numbered from the lowest; under calibration every bin holds "
        f"{100 / (n_levels + 1):.1f} percent. Pearson's chi-square statistic "
        f"has {n_levels} degrees of freedom and treats rows as independent.",
        markdown_table(out),
        "### Tails and centre",
        "Quantile-weighted CRPS on the grid (Gneiting and Ranjan, 2011), "
        "pooled over the out-of-fold rows. The pinball loss at level t is "
        "weighted by (1 - t)^2 for the lower tail, t (1 - t) for the centre "
        "and t^2 for the upper tail. The scores remain proper, unlike a score "
        "restricted to the releases that sold most, and the lower tail, the "
        "upper tail and twice the centre add up to the CRPS grid. Upper tail "
        "is the score for questions about large sales. The shares divide the "
        "three parts by the CRPS grid on the log(1 + sales) scale. Lower is "
        "better for the scores; the shares only locate the loss.",
        markdown_table(_weighted_markdown(weighted_grid_table(results))),
    ]
