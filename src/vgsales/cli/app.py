"""Assembly of the argument parser and the entry point ``vgsales``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from vgsales import __version__
from vgsales.cli.common import shared_options
from vgsales.cli.distributions import add_decisions, add_events, add_slate
from vgsales.cli.explain import add_explain
from vgsales.cli.intervals import add_intervals
from vgsales.cli.models import add_challenge, add_evaluate, add_train
from vgsales.cli.monitoring import add_drift, add_reconcile
from vgsales.cli.records import add_environment, add_index
from vgsales.cli.selection import (
    add_ablation,
    add_censoring,
    add_monotone,
    add_recency,
    add_seeds,
)
from vgsales.cli.series import add_series
from vgsales.cli.serving import add_bundle, add_serve
from vgsales.cli.simulation import add_simulate
from vgsales.cli.tuning import add_tune
from vgsales.config import load_config

# In the order of the help message.
COMMANDS = (
    add_evaluate,
    add_train,
    add_challenge,
    add_bundle,
    add_serve,
    add_drift,
    add_reconcile,
    add_series,
    add_intervals,
    add_slate,
    add_decisions,
    add_events,
    add_simulate,
    add_explain,
    add_recency,
    add_ablation,
    add_seeds,
    add_monotone,
    add_censoring,
    add_index,
    add_environment,
    add_tune,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vgsales",
        description="Pre-release forecasting of video game unit sales.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    options = shared_options()
    commands = parser.add_subparsers(dest="command", required=True)
    for add_command in COMMANDS:
        add_command(commands, options)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the exit status."""
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        config = None if args.config is None else load_config(args.config)
        return args.handler(args, config)
    except (OSError, ImportError, ValueError, TypeError) as error:
        if args.verbose:
            raise
        print(f"vgsales: error: {error}", file=sys.stderr)
        return 1
