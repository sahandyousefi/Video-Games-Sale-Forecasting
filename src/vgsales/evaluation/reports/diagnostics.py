"""Per-fold diagnostics of the interval methods, such as the calibration size.

Each group of columns recorded by a method forms one section with its own
explanation (:data:`DIAGNOSTIC_SECTIONS`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import numpy as np
import pandas as pd

from vgsales.evaluation.interval_cv import IntervalCVResult
from vgsales.evaluation.reports.common import markdown_table, year_range
from vgsales.models.quantile_average import WEIGHT_PREFIX

_DIAGNOSTIC_COLUMNS = {
    "n_calibration": ("Calibration rows", "{:.0f}"),
    "calibration_ess": ("Effective size", "{:.1f}"),
    "unbounded_share": ("Unbounded share", "{:.3f}"),
    "n_groups": ("Groups with an indicator", "{:.0f}"),
    "threshold_spread": ("Threshold P90/P10", "{:.2f}"),
    "scale_spread": ("Scale P90/P10", "{:.2f}"),
    "floored_share": ("Floored share", "{:.3f}"),
    "top_floored_share": ("Floored share of top scores", "{:.3f}"),
    "scale_factor": ("Scale factor", "{:.3f}"),
    "tail_ratio": ("Tail ratio", "{:.3f}"),
    "degrees_of_freedom": ("Degrees of freedom", "{:.1f}"),
    "pit_ks": ("PIT KS distance", "{:.3f}"),
    "lower_level": ("Level of lower bound", "{:.3f}"),
    "upper_level": ("Level of upper bound", "{:.3f}"),
    "best_epoch": ("Epochs", "{:.0f}"),
    "validation_nll": ("Validation NLL", "{:.3f}"),
    "effective_components": ("Effective components", "{:.2f}"),
    "quartile_skewness": ("Quartile skewness", "{:.3f}"),
    "median_offset": ("Median offset", "{:.3f}"),
}
DIAGNOSTIC_SECTIONS: Final = {
    "weighted": (
        "Calibration weights",
        "Diagnostics of the weighted conformal intervals, with the validation "
        "rows of each fold as the forecast batch. The effective size is the "
        "Kish effective sample size of the calibration weights, (sum w)^2 / "
        "sum w^2; a value far below the number of calibration rows means that "
        "the weighted quantile rests on few rows. The unbounded share is the "
        "share of validation rows whose weighted quantile is infinite; these "
        "rows receive the largest calibration score, and the coverage "
        "guarantee does not apply to them.",
    ),
    "group_conformal": (
        "Groups of the calibration set",
        "Diagnostics of the group conformal intervals, with the validation "
        "rows of each fold as the forecast batch. Groups with an indicator "
        "counts the categories and forecast ranges with at least min_group_size "
        "calibration rows, over which coverage is guaranteed; the other groups "
        "count towards the intercept only. Threshold P90/P10 is the ratio of the "
        "90th to the 10th percentile of the thresholds over the validation rows, "
        "which is also the ratio of the interval widths on the log(1 + sales) "
        "scale. The unbounded share is the share of validation rows whose "
        "quantile regression has no finite solution; they receive the largest "
        "calibration score, and the guarantee does not apply to them.",
    ),
    "normalized": (
        "Interval scale",
        "Diagnostics of the normalized conformal intervals, with the "
        "validation rows of each fold as the forecast batch. Scale P90/P10 is "
        "the ratio of the 90th to the 10th percentile of the fitted residual "
        "scale over the validation rows, which is also the ratio of the "
        "interval widths on the log(1 + sales) scale; 1 means a constant "
        "width, as for the split conformal interval. The floored share is the "
        "share of validation rows whose scale is at the floor, scale_floor "
        "times the mean absolute training residual; these rows receive the "
        "narrowest interval. The floored share of top scores is the same share "
        "among the largest tenth of the calibration scores. When it is high, "
        "the conformal quantile rests on residuals divided by the floor, and "
        "the log link of the scale model (intervals.scale_link) avoids it.",
    ),
    "gaussian": (
        "Predictive scale",
        "Diagnostics of the Gaussian predictive distributions, with the "
        "validation rows of each fold as the forecast batch. Scale P90/P10 and "
        "the floored shares describe the fitted residual scale as for the "
        "normalized intervals. The scale factor multiplies the fitted scale to "
        "give the standard deviation; it is the root mean square of the "
        "standardized residuals of the calibration years and lies near 1.25 "
        "when the residuals are Gaussian with a stable spread. The tail ratio "
        "divides the conformal quantile of the absolute standardized "
        "calibration residuals by the Gaussian half-width; above 1 the "
        "residuals have heavier tails than the Gaussian at the nominal level.",
    ),
    "student_t": (
        "Predictive tails",
        "Diagnostics of the Student-t predictive distributions, with the "
        "validation rows of each fold as the forecast batch. Scale P90/P10, "
        "the floored shares and the scale factor are as for the Gaussian "
        "distributions; the scale factor and the degrees of freedom are "
        "estimated together by maximum likelihood on the calibration years. "
        "Few degrees of freedom mean heavy tails; at the upper bound of 200 "
        "the distribution is close to the Gaussian. The tail ratio divides the "
        "conformal quantile of the absolute standardized calibration residuals "
        "by the t half-width; near 1 the fitted tails match the residuals at "
        "the nominal level.",
    ),
    "recalibrated": (
        "Recalibration map",
        "Diagnostics of the recalibrated distributions, with the validation "
        "rows of each fold as the forecast batch. The scale and tail columns "
        "describe the base distribution as above. The PIT KS distance is the "
        "Kolmogorov-Smirnov distance of the PIT values of the calibration "
        "years under the base distribution from the uniform, which the map "
        "removes on those years. The levels of the lower and upper bounds are "
        "the levels of the base distribution at which the bounds of the "
        "central interval are read; without recalibration they are alpha/2 "
        "and 1 - alpha/2, and an asymmetric shift indicates a skewed residual "
        "distribution.",
    ),
    "mlp_mixture": (
        "Mixture components",
        "Diagnostics of the mixture density network, with the validation rows "
        "of each fold as the forecast batch. Epochs is the number of epochs "
        "selected on the latest training years, and the validation NLL the "
        "negative log-likelihood per release of log(1 + sales) on those years "
        "at that epoch. Effective components is the mean over the validation "
        "rows of 1 / sum pi_m^2, between 1 when one component carries the "
        "whole weight and the number of components when the weights are "
        "equal. Quartile skewness is the mean of (Q(3/4) + Q(1/4) - 2 Q(1/2)) "
        "/ (Q(3/4) - Q(1/4)) of the predictive distributions on the log scale; "
        "it is zero for a symmetric distribution such as the Gaussian or the "
        "Student-t, and positive when the right tail is longer.",
    ),
    "conformal_distribution": (
        "Conformal predictive distribution",
        "Diagnostics of the conformal predictive distributions, with the "
        "validation rows of each fold as the forecast batch. Calibration rows "
        "is the number of signed residuals that form the distribution. The "
        "median offset is the conformal median of the standardized residuals, "
        "by which the median of the distribution is shifted from the point "
        "forecast in units of the scale. Quartile skewness is (e(3/4) + e(1/4) "
        "- 2 e(1/2)) / (e(3/4) - e(1/4)) of the conformal quartiles of the "
        "residuals; it is zero for symmetric residuals and positive when the "
        "right tail is longer. With a scale model, Scale P90/P10 and the "
        "floored shares describe the scale as for the normalized intervals.",
    ),
    "quantile_average": (
        "Quantile average weights",
        "Weight of each component in the quantile average, by fold. Stacked "
        "weights are non-negative, sum to one and minimize the CRPS on the "
        "grid over out-of-fold quantiles of the latest training years; they "
        "describe which components forecast those years best in combination, "
        "not the rank of each component on its own, and a component may "
        "receive no weight because another one carries the same information. "
        "Weights that vary between folds mean that the components are close "
        "in accuracy or that their relative accuracy changes over time.",
    ),
}


def diagnostic_table(results: Mapping[str, IntervalCVResult]) -> pd.DataFrame | None:
    """Tabulate the per-fold diagnostics of the methods that report them.

    Parameters
    ----------
    results : mapping of str to IntervalCVResult
        Results keyed by method name.

    Returns
    -------
    pandas.DataFrame or None
        One row per method and fold with ``method``, ``fold``, ``validation
        years`` and the diagnostic columns, or None when no method reports
        diagnostics.
    """
    frames = []
    for name, result in results.items():
        if not result.diagnostics:
            continue
        folds = result.per_fold
        frame = pd.DataFrame(
            {
                "method": name,
                "fold": folds["fold"].to_numpy(),
                "validation years": year_range(folds["val_start"], folds["val_end"]),
            }
        )
        for column in result.diagnostics:
            frame[column] = folds[column].to_numpy(dtype=np.float64)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else None


def diagnostic_sections(
    results: Mapping[str, IntervalCVResult],
) -> list[tuple[str, str, pd.DataFrame]]:
    """Split the per-fold diagnostics into one titled table per method.

    Parameters
    ----------
    results : mapping of str to IntervalCVResult
        Results keyed by method name.

    Returns
    -------
    list of (str, str, pandas.DataFrame)
        Heading, description and diagnostic rows of every method that reports
        diagnostics, in the order of ``results``. Methods without an entry in
        :data:`DIAGNOSTIC_SECTIONS` get a generic heading and no description.
    """
    table = diagnostic_table(results)
    if table is None:
        return []
    sections = []
    for name, result in results.items():
        if not result.diagnostics:
            continue
        heading, text = DIAGNOSTIC_SECTIONS.get(name, (f"Diagnostics of {name}", ""))
        columns = ["method", "fold", "validation years", *result.diagnostics]
        rows = table.loc[table["method"] == name, columns].reset_index(drop=True)
        sections.append((heading, text, rows))
    return sections


def diagnostic_markdown(table: pd.DataFrame) -> str:
    out = table.copy()
    for column, (label, fmt) in _DIAGNOSTIC_COLUMNS.items():
        if column in out.columns:
            values = out.pop(column)
            out[label] = ["n/a" if np.isnan(v) else fmt.format(v) for v in values]
    for column in [c for c in out.columns if c.startswith(WEIGHT_PREFIX)]:
        label = f"Weight of {column.removeprefix(WEIGHT_PREFIX)}"
        out[label] = [f"{v:.3f}" for v in out.pop(column)]
    return markdown_table(out, index=False)
