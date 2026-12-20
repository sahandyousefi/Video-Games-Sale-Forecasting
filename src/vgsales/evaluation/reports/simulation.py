"""Report of the Monte Carlo coverage of the conformal methods.

The coverage on simulated data is set next to its finite-sample expectation
(:mod:`vgsales.evaluation.simulation`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

import pandas as pd

from vgsales.evaluation.reports.common import (
    dump_json,
    header_lines,
    markdown_table,
    to_jsonable,
    utc_now,
    write_text,
)
from vgsales.evaluation.simulation import (
    ALL_ROWS,
    EXCHANGEABLE,
    SCALE_SHIFT,
    CoverageSimulation,
)

SIMULATION_JSON: Final = "coverage_simulation.json"
SIMULATION_MARKDOWN: Final = "coverage_simulation.md"
SIMULATION_SOURCE: Final = "simulation"
_SCENARIO_NAMES: Final = {EXCHANGEABLE: "Exchangeable", SCALE_SHIFT: "Scale shift"}


def _ci_cells(frame: pd.DataFrame) -> list[str]:
    return [
        f"{c:.4f} ({lo:.4f}, {hi:.4f})"
        for c, lo, hi in zip(
            frame["coverage"], frame["low"], frame["high"], strict=True
        )
    ]


def _within_cells(frame: pd.DataFrame) -> list[str]:
    cells = []
    for expected, low, high in zip(
        frame["expected"], frame["low"], frame["high"], strict=True
    ):
        if math.isnan(expected):
            cells.append("n/a")
        else:
            cells.append("yes" if low <= expected <= high else "no")
    return cells


def _simulation_overall_table(simulation: CoverageSimulation) -> pd.DataFrame:
    summary = simulation.static_summary().reset_index()
    table = summary.loc[summary["group"] == ALL_ROWS]
    return pd.DataFrame(
        {
            "Scenario": table["scenario"].map(_SCENARIO_NAMES).to_numpy(),
            "Method": table["method"].to_numpy(),
            "Coverage (95% CI)": _ci_cells(table),
            "SD": table["sd"].to_numpy(),
            "Expected": table["expected"].to_numpy(),
            "Expected in CI": _within_cells(table),
            "Expected SD": table["expected_sd"].to_numpy(),
            "Below nominal": table["below_nominal"].to_numpy(),
            "Width log": table["width"].to_numpy(),
        }
    )


def _simulation_group_table(simulation: CoverageSimulation) -> pd.DataFrame:
    summary = simulation.static_summary().reset_index()
    table = summary.loc[summary["group"] != ALL_ROWS]
    return pd.DataFrame(
        {
            "Scenario": table["scenario"].map(_SCENARIO_NAMES).to_numpy(),
            "Method": table["method"].to_numpy(),
            "Group": table["group"].to_numpy(),
            "Calibration rows": [f"{n:.1f}" for n in table["n_calibration"]],
            "Coverage (95% CI)": _ci_cells(table),
            "Expected": table["expected"].to_numpy(),
            "Expected in CI": _within_cells(table),
            "Pooled share": table["pooled_share"].to_numpy(),
            "Width log": table["width"].to_numpy(),
        }
    )


def _simulation_sequential_table(simulation: CoverageSimulation) -> pd.DataFrame:
    table = simulation.sequential_summary().reset_index()
    return pd.DataFrame(
        {
            "Scenario": table["scenario"].map(_SCENARIO_NAMES).to_numpy(),
            "Method": table["method"].to_numpy(),
            "Gamma": [f"{g:g}" for g in table["gamma"]],
            "Mean coverage (95% CI)": _ci_cells(table),
            "Expected": table["expected"].to_numpy(),
            "Expected in CI": _within_cells(table),
            "Deviation": table["deviation"].to_numpy(),
            "Bound": table["bound"].to_numpy(),
            "Within bound": table["within_bound"].to_numpy(),
            "RMS deviation": table["rms_deviation"].to_numpy(),
            "Width log": table["width_log"].to_numpy(),
            "Unbounded": table["unbounded_share"].to_numpy(),
        }
    )


def _simulation_pit_table(simulation: CoverageSimulation) -> pd.DataFrame:
    table = simulation.pit_summary().reset_index()
    table["scenario"] = table["scenario"].map(_SCENARIO_NAMES)
    return table.rename(
        columns={
            "scenario": "Scenario",
            "max_deviation": "Max deviation",
            "ks_mean": "KS mean",
        }
    )


def _simulation_path_table(simulation: CoverageSimulation) -> pd.DataFrame:
    paths = simulation.paths.copy()
    paths["column"] = (
        paths["scenario"].map(_SCENARIO_NAMES) + ", " + paths["method"].astype(str)
    )
    table = paths.pivot(index="fold", columns="column", values="coverage")
    order = list(dict.fromkeys(paths["column"]))
    table = table.loc[:, order]
    table.index = table.index + 1
    table.index.name = "Forecast year"
    table.columns.name = None
    return table


def _simulation_design_text(
    simulation: CoverageSimulation, metadata: Mapping[str, Any]
) -> list[str]:
    design = simulation.design
    config = metadata.get("config", {})
    intervals = config.get("intervals", {})
    groups = ", ".join(
        f"{label} (scale {scale:g}, share {share:g})"
        for label, scale, share in zip(
            design.groups, design.group_scales, design.group_shares, strict=True
        )
    )
    noise = (
        "standard normal"
        if design.noise_df is None
        else f"Student-t with {design.noise_df:g} degrees of freedom, scaled to "
        "unit variance"
    )
    n_sequential = simulation.calibration_years * design.n_per_year
    gammas = ", ".join(f"{g:g}" for g in simulation.gammas)
    nominal = 1.0 - simulation.alpha
    static = (
        f"Each of the {simulation.n_replications} replications draws "
        f"{design.n_train} proper training rows, {design.n_calibration} "
        f"calibration rows spread over the latest {simulation.calibration_years} "
        f"release years and {design.n_test} test rows from z = 1 + 0.8 x1 - "
        "0.4 x2 + scale * noise, with x1 and x2 standard normal, the scale of "
        f"group g equal to its group scale times exp({design.heteroscedasticity:g} "
        f"x2), and {noise} noise. Groups: {groups}. Split, Mondrian (by group, "
        f"own quantile from {intervals.get('min_group_size', 'n/a')} calibration "
        "rows) and normalized conformal intervals at nominal coverage "
        f"{nominal:.0%} are fitted around a least-squares point model on x1, x2 "
        "and the group indicators; the normalized method fits a linear scale "
        "model on the same inputs. The conformal predictive distribution uses "
        "the same point and scale models, and its central interval lies between "
        "its quantiles at alpha/2 and 1 - alpha/2. Exchangeable scores the test "
        f"rows as drawn; Scale shift multiplies their residual scale by "
        f"{design.shift:g}."
    )
    sequential = (
        f"The sequential design runs {design.n_steps} forecast years of "
        f"{design.n_per_year} rows. The calibration scores of each year are the "
        f"{n_sequential} absolute residuals of the {simulation.calibration_years} "
        "years before it. Exchangeable keeps the residual scale constant; Scale "
        f"shift multiplies it by {design.drift:g} per year. Split conformal "
        f"intervals (step size 0) and adaptive intervals with step sizes {gammas} "
        "are run on the same residuals."
    )
    return [static, sequential]


def simulation_markdown(
    simulation: CoverageSimulation, metadata: Mapping[str, Any] | None = None
) -> str:
    """Render the coverage simulation as a markdown document.

    Parameters
    ----------
    simulation : CoverageSimulation
        Output of :func:`vgsales.evaluation.simulation.simulate_coverage`.
    metadata : mapping, optional
        Source, version, configuration and fingerprints of the run.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    static, sequential = _simulation_design_text(simulation, metadata)
    sections = [
        "# Coverage simulation",
        "\n".join(header_lines(metadata)),
        "## Design",
        "The data are simulated from a known generating process; no extract is "
        "read. The simulation checks the conformal methods of the package "
        "against their finite-sample theory, not the forecasts.",
        static,
        sequential,
        "## Coverage of all test rows",
        "Coverage is the share of test rows inside their interval, averaged "
        "over replications, with a normal 95% interval from its Monte Carlo "
        "standard error; SD is its spread across replications. Expected is "
        "k / (n + 1) with k = ceil((n + 1)(1 - alpha)) for the split and "
        "normalized methods on exchangeable rows, (k_u - k_l) / (n + 1) with "
        "k_l = floor((n + 1) alpha / 2) and k_u = ceil((n + 1)(1 - alpha / 2)) "
        "for the central interval of the conformal predictive distribution, "
        "and the share-weighted mean of the group values for the Mondrian "
        "method when every group has its own quantile. Expected SD is the "
        "spread implied by the Beta(k, n + 1 - k) distribution of the coverage "
        "given the calibration set, with k_u - k_l in place of k for the "
        "conformal distribution, and the binomial sampling of the test rows. "
        "No expectation applies under the scale shift. Width log is the mean "
        "interval width on the log scale.",
        markdown_table(_simulation_overall_table(simulation), index=False),
        "## Coverage by group",
        "The guarantee of the split and normalized methods is marginal; the "
        "Mondrian method calibrates within each group and has the expected "
        "coverage k / (n_g + 1) given its n_g calibration rows. Calibration "
        "rows is the mean number of rows behind the quantile applied to the "
        "group; Pooled share is the share of replications in which a Mondrian "
        "group fell back to the pooled quantile.",
        markdown_table(
            _simulation_group_table(simulation), float_format="{:.4f}", index=False
        ),
        "## PIT of the conformal predictive distribution",
        "Shares of the randomized PIT values of the test rows in equal bins, "
        "pooled over replications. On exchangeable rows the PIT is uniform "
        "marginally over the calibration sets, so every share should be close "
        "to 1 / bins; a larger residual scale of the test rows moves mass into "
        "the outer bins. Max deviation is the largest distance of a share from "
        "1 / bins. KS mean is the Kolmogorov-Smirnov distance of the PIT values "
        "of one replication from the uniform, averaged over replications; given "
        "its calibration set the PIT is not exactly uniform, so this distance "
        "combines the error of the empirical distribution of the n calibration "
        "scores with the sampling noise of the test rows.",
        markdown_table(_simulation_pit_table(simulation), index=False),
        "## Adaptive conformal inference",
        "Mean coverage is the mean of the yearly coverages over the forecast "
        "years, averaged over replications. Deviation is the mean absolute "
        "difference between the mean miscoverage and alpha, Bound the "
        "deterministic bound of Gibbs and Candès (2021) on it (infinite for "
        "split intervals), and Within bound the share of replications that "
        "respect it, which must be one. RMS deviation measures the year-to-year "
        "fluctuation of the coverage around the nominal level; Unbounded is the "
        "share of forecast years whose working level gave the whole real line.",
        markdown_table(_simulation_sequential_table(simulation), index=False),
        "## Coverage by forecast year",
        "Coverage of each forecast year averaged over replications.",
        markdown_table(_simulation_path_table(simulation)),
        "## References",
        "Gibbs, I. and Candès, E. (2021). Adaptive conformal inference under "
        "distribution shift. Advances in Neural Information Processing Systems "
        "34.\n\n"
        "Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J. and Wasserman, L. "
        "(2018). Distribution-free predictive inference for regression. Journal "
        "of the American Statistical Association, 113(523), 1094-1111.\n\n"
        "Vovk, V. (2012). Conditional validity of inductive conformal "
        "predictors. Proceedings of the Asian Conference on Machine Learning, "
        "PMLR 25, 475-490.\n\n"
        "Vovk, V., Shen, J., Manokhin, V. and Xie, M. (2019). Nonparametric "
        "predictive distributions based on conformal prediction. Machine "
        "Learning, 108(3), 445-474.",
    ]
    return "\n\n".join(sections) + "\n"


def simulation_record(
    simulation: CoverageSimulation, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Collect the summaries of the coverage simulation in a JSON-ready dict."""
    return to_jsonable(
        {
            "metadata": dict(metadata or {}),
            "alpha": simulation.alpha,
            "calibration_years": simulation.calibration_years,
            "gammas": list(simulation.gammas),
            "n_replications": simulation.n_replications,
            "design": asdict(simulation.design),
            "static": simulation.static_summary()
            .reset_index()
            .to_dict(orient="records"),
            "sequential": simulation.sequential_summary()
            .reset_index()
            .to_dict(orient="records"),
            "paths": simulation.paths.to_dict(orient="records"),
            "pit": simulation.pit_summary().reset_index().to_dict(orient="records"),
        }
    )


def write_simulation_report(
    simulation: CoverageSimulation,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``coverage_simulation.json`` and ``coverage_simulation.md``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    json_path = write_text(
        directory / SIMULATION_JSON, dump_json(simulation_record(simulation, metadata))
    )
    md_path = write_text(
        directory / SIMULATION_MARKDOWN, simulation_markdown(simulation, metadata)
    )
    return json_path, md_path
