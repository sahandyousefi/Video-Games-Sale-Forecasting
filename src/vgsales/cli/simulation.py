"""Command that simulates the coverage of the conformal methods.

``vgsales simulate`` reads no extract. It runs the Monte Carlo coverage
simulation of :mod:`vgsales.evaluation.simulation` with the ``simulation``
settings and the conformal settings of ``intervals``, and compares the
coverage of split, Mondrian, normalized and adaptive conformal intervals
with their finite-sample theory, on exchangeable data and under a shift of
the residual scale. Its report goes to ``--report-dir``, by default the
``simulation`` subdirectory of ``output.report_dir``, which keeps it out of
the index of the pipeline reports.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vgsales import __version__
from vgsales.cli.common import Commands, add_config_argument
from vgsales.config import Config
from vgsales.evaluation.reports import SIMULATION_SOURCE, write_simulation_report
from vgsales.evaluation.simulation import ALL_ROWS, simulate_coverage
from vgsales.provenance import provenance

SIMULATION_DIR = "simulation"


def _simulate(args: argparse.Namespace, config: Config) -> int:
    settings, intervals = config.simulation, config.intervals
    n_replications = args.n_replications or settings.n_replications
    print(f"vgsales {__version__}; coverage simulation, no extract is read")
    print(
        f"{n_replications} replications, alpha={intervals.alpha}, "
        f"calibration years: {intervals.calibration_years}, seed {config.seed}"
    )
    result = simulate_coverage(
        settings.design(),
        alpha=intervals.alpha,
        calibration_years=intervals.calibration_years,
        n_replications=n_replications,
        gammas=intervals.adaptive_gammas,
        min_group_size=intervals.min_group_size,
        scale_folds=intervals.scale_folds,
        scale_floor=intervals.scale_floor,
        scale_link=intervals.scale_link,
        n_levels=intervals.n_levels,
        seed=config.seed,
    )
    columns = ["coverage", "low", "high", "sd", "expected", "expected_sd", "width"]
    static = result.static_summary()
    overall = static.xs(ALL_ROWS, level="group").loc[:, columns]
    print("\ncoverage of all test rows (log scale widths):")
    print(overall.to_string(float_format="{:.4f}".format))
    print("\ncoverage by group:")
    groups = static.drop(index=ALL_ROWS, level="group")
    print(
        groups.loc[:, ["coverage", "expected", "pooled_share", "width"]].to_string(
            float_format="{:.4f}".format
        )
    )
    print("\nPIT shares of the conformal predictive distribution:")
    print(result.pit_summary().to_string(float_format="{:.4f}".format))
    columns = ["gamma", "coverage", "expected", "deviation", "bound"]
    columns += ["within_bound", "rms_deviation"]
    print("\nsplit and adaptive conformal intervals over the forecast years:")
    print(
        result.sequential_summary()
        .loc[:, columns]
        .to_string(float_format="{:.4f}".format)
    )
    directory = args.report_dir or Path(config.output.report_dir) / SIMULATION_DIR
    metadata = {
        "source": SIMULATION_SOURCE,
        "version": __version__,
        "config": config.to_dict(),
        **provenance(None, config),
    }
    paths = write_simulation_report(result, directory, metadata)
    print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


def add_simulate(commands: Commands, _options: argparse.ArgumentParser) -> None:
    """Add ``vgsales simulate`` to the command line."""
    parser = commands.add_parser(
        "simulate",
        help="simulate the coverage of the conformal methods on data with a "
        "known generating process",
    )
    add_config_argument(parser)
    parser.add_argument(
        "--n-replications",
        type=int,
        help="replications (default: simulation.n_replications)",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        help="directory of the report (default: the simulation subdirectory of "
        "output.report_dir)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress")
    parser.set_defaults(handler=_simulate)
