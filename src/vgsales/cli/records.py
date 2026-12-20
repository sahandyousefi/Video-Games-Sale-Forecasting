"""Commands that index the reports and print the library versions.

``vgsales index`` lists the markdown reports of the report directory in
the order of the pipeline, with their data source, package version,
creation time and fingerprints, and writes the list to ``index.md``. It
flags directories whose reports come from more than one extract,
configuration or environment. ``make reproduce`` runs the pipeline in order
and ends with it.

``vgsales environment`` prints the Python and library versions that reports
and bundles record, with their fingerprint. With ``--constraints`` it checks
every installed distribution against the versions pinned in a constraints file
and exits with status 1 when one departs from its pin or has none, which is the
check of the service image. It reads neither the configuration nor an extract.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vgsales.cli.common import Commands, add_config_argument
from vgsales.config import Config
from vgsales.evaluation.report_index import collect_reports, write_index
from vgsales.provenance import (
    environment,
    environment_digest,
    installed_versions,
    pin_violations,
    read_pins,
    short,
)


def _index(args: argparse.Namespace, config: Config) -> int:
    directory = Path(args.report_dir or config.output.report_dir)
    path = write_index(directory)
    for entry in collect_reports(directory):
        print(
            f"{entry.command or 'other':<10} {entry.path.name}  ({entry.source}; "
            f"data {entry.data_fingerprint}, config {entry.config_fingerprint}, "
            f"environment {entry.environment_fingerprint})"
        )
    print(f"\nwrote {path}")
    return 0


def add_index(commands: Commands, _options: argparse.ArgumentParser) -> None:
    """Add ``vgsales index`` to the command line."""
    parser = commands.add_parser(
        "index", help="write an index of the reports in the report directory"
    )
    add_config_argument(parser)
    parser.add_argument(
        "--report-dir",
        type=Path,
        help="directory of the reports (default: output.report_dir)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress")
    parser.set_defaults(handler=_index)


def _environment(args: argparse.Namespace, config: Config | None) -> int:
    record = environment()
    print(f"Python {record['python']} on {record['platform']}")
    for name, version in record["libraries"].items():
        print(f"{name:<14} {version}")
    print(f"environment fingerprint {short(environment_digest(record))}")
    if args.constraints is None:
        return 0
    violations = pin_violations(read_pins(args.constraints), installed_versions())
    if violations:
        print(f"\ndepartures from {args.constraints}:")
        print("\n".join(f"  {entry}" for entry in violations))
        return 1
    print(f"\nall installed versions match {args.constraints}")
    return 0


def add_environment(commands: Commands, _options: argparse.ArgumentParser) -> None:
    """Add ``vgsales environment`` to the command line."""
    parser = commands.add_parser(
        "environment", help="print the recorded library versions and check pins"
    )
    parser.add_argument(
        "--constraints",
        type=Path,
        metavar="FILE",
        help="constraints file with name==version entries; exit with status 1 "
        "when an installed version departs from its pin or has none",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress")
    parser.set_defaults(handler=_environment, config=None)
