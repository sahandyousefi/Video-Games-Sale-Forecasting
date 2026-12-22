"""Commands that monitor the inputs and the outcomes of a served model.

``vgsales drift`` compares the inputs of a batch with the development
years: by default the holdout years, or with ``--batch`` a CSV of request
rows whose features are computed by a serving bundle. With a bundle (from
``--bundle`` or the bundle of ``models.train`` in ``output.model_dir``) it
also compares the predicted sales. ``--fail-on`` turns a moderate or major
shift into exit status 3, for scheduled monitoring jobs.

``vgsales reconcile`` joins a forecast log of the service (``--log``) with the
observed sales of a later extract by title and console, and scores the last
forecast of every release made up to its release date: point errors, interval
coverage by release year, bounds on the miss rate under right-censoring,
backtests of the misses and scores by bundle
(:mod:`vgsales.evaluation.reconciliation`). Forecasts of releases from the
fitting years of their bundle are left out. ``--include-late`` admits
forecasts made after the release date, for a replay of past releases, and
``--output`` writes every logged forecast with its status and outcome as CSV.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from vgsales import __version__
from vgsales.cli.common import (
    Commands,
    print_backtests,
    print_header,
    print_miss_bounds,
    read_dataset,
    report_directory,
    report_metadata,
)
from vgsales.config import Config
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.dataset import Dataset
from vgsales.evaluation.reconciliation import reconcile
from vgsales.evaluation.reports import write_drift_report, write_reconciliation_report
from vgsales.features.prerelease import FRANCHISE_COLUMN
from vgsales.monitoring.report import STATUSES, DriftReport, DriftSettings, drift_report
from vgsales.provenance import DATA, file_digest, short
from vgsales.serving.bundle import ModelBundle
from vgsales.serving.forecast_log import read_forecast_log

DRIFT_FAILURE = 3


def _drift_bundle(
    args: argparse.Namespace, config: Config
) -> tuple[ModelBundle | None, Path | None]:
    if args.bundle is not None:
        return ModelBundle.load(args.bundle), args.bundle
    default = Path(config.output.model_dir) / f"{config.models.train}_bundle.joblib"
    if default.exists():
        return ModelBundle.load(default), default
    return None, None


def _drift_columns(config: Config) -> tuple[list[str], list[str]]:
    features = config.features
    numeric = [column for column in features.numeric if column != RELEASE_YEAR]
    # New releases bring new franchises, so the franchise key shifts by design.
    categorical = [
        column
        for column in (*features.categorical, *features.high_cardinality)
        if column != FRANCHISE_COLUMN
    ]
    return numeric, categorical


def _years(label: str, X: pd.DataFrame) -> str:
    years = X[RELEASE_YEAR]
    return f"{label} {years.min()}-{years.max()}"


def _print_drift(report: DriftReport) -> None:
    print(f"\ndrift of {report.current} against {report.reference}:")
    columns = ["kind", "psi", "psi_expected", "test", "effect", "p_holm", "status"]
    table = report.table.loc[:, columns]
    print(table.to_string(float_format="{:.4f}".format))
    summary = report.summary()
    flagged = ", ".join(summary["flagged"]) or "none"
    print(f"flagged input columns: {flagged}")


def _check_bundle_data(bundle: ModelBundle, dataset: Dataset, source: str) -> None:
    if bundle.metadata.get("source", source) != source:
        print(
            f"warning: the bundle was fitted on {bundle.metadata['source']}, "
            f"the reference rows come from {source}"
        )
    fitted = bundle.metadata.get("fingerprints", {}).get(DATA)
    if fitted and dataset.fingerprint and fitted != dataset.fingerprint:
        print(
            f"warning: the bundle was fitted on extract {short(fitted)}, the "
            f"reference rows come from extract {short(dataset.fingerprint)}"
        )


def _drift(args: argparse.Namespace, config: Config) -> int:
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    bundle, bundle_path = _drift_bundle(args, config)
    if bundle is None:
        if args.batch is not None:
            raise ValueError("--batch needs a bundle to compute the request features")
        print("no bundle: prediction drift is skipped (see `vgsales bundle`)")
    else:
        _check_bundle_data(bundle, dataset, source)
    X_ref, _ = dataset.development()
    if bundle is not None and args.batch is not None:
        X_cur = bundle.build_features(pd.read_csv(args.batch))
        current = f"batch {args.batch.name}"
    else:
        X_cur, _ = dataset.holdout()
        current = _years("holdout years", X_cur)
    predictions = {}
    if bundle is not None:
        predictions = {
            "reference_predictions": bundle.predict_features(X_ref)["prediction"],
            "current_predictions": bundle.predict_features(X_cur)["prediction"],
        }
    numeric, categorical = _drift_columns(config)
    report = drift_report(
        X_ref,
        X_cur,
        numeric=numeric,
        categorical=categorical,
        settings=DriftSettings(**asdict(config.drift)),
        reference_label=_years("development years", X_ref),
        current_label=current,
        **predictions,
    )
    _print_drift(report)
    directory = report_directory(args, config, source)
    if directory is not None:
        metadata = report_metadata(config, dataset, source)
        if bundle_path is not None:
            metadata["bundle_path"] = str(bundle_path)
        if args.batch is not None:
            metadata["batch_path"] = str(args.batch)
            metadata["fingerprints"]["batch"] = file_digest(args.batch)
        paths = write_drift_report(report, directory, metadata)
        print("\nwrote " + ", ".join(str(path) for path in paths))
    if args.fail_on is not None:
        failing = STATUSES[STATUSES.index(args.fail_on) :]
        if report.table["status"].isin(failing).any():
            print(f"drift at or above {args.fail_on}: exit status {DRIFT_FAILURE}")
            return DRIFT_FAILURE
    return 0


def add_drift(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales drift`` to the command line."""
    parser = commands.add_parser(
        "drift",
        parents=[options],
        help="compare the inputs and predictions of a batch with the development years",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        help="serving bundle for the predictions and the request features "
        "(default: the bundle of models.train in output.model_dir, if present)",
    )
    parser.add_argument(
        "--batch",
        type=Path,
        help="CSV of request rows to compare (default: the holdout years)",
    )
    parser.add_argument(
        "--fail-on",
        choices=STATUSES[1:],
        help=f"exit with status {DRIFT_FAILURE} when a column reaches this level",
    )
    parser.set_defaults(handler=_drift)


def _reconcile(args: argparse.Namespace, config: Config) -> int:
    log, n_invalid = read_forecast_log(args.log)
    dataset, source = read_dataset(args, config)
    print(f"vgsales {__version__}; source: {source}; forecast log: {args.log}")
    result = reconcile(log, dataset, include_late=args.include_late)
    print(f"\n{len(log)} forecasts by status ({n_invalid} unreadable lines):")
    for status, count in result.counts().items():
        print(f"  {status:<11} {count}")
    if result.alpha is None:
        print("\nno logged forecast can be scored with this extract")
    else:
        scores = pd.DataFrame(result.scores()).T
        columns = ["coverage", "below", "above", "interval_score_log"]
        columns += ["rmsle", "mae_log"]
        print("\nscores of the served forecasts (sales in millions of units):")
        print(scores.loc[:, columns].to_string(float_format="{:.4f}".format))
        print_miss_bounds(result.bounds(), result.alpha, "served")
        backtests = result.backtests(config.seed)
        if backtests is not None:
            print_backtests(backtests, "backtests of the interval misses")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.rows.to_csv(args.output, index=False)
        print(f"\nsaved {args.output}")
    directory = report_directory(args, config, source)
    if directory is not None:
        metadata = report_metadata(config, dataset, source)
        metadata |= {"forecast_log": str(args.log), "n_invalid": n_invalid}
        metadata["fingerprints"]["forecast_log"] = file_digest(args.log)
        paths = write_reconciliation_report(result, directory, metadata, config.seed)
        print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


def add_reconcile(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales reconcile`` to the command line."""
    parser = commands.add_parser(
        "reconcile",
        parents=[options],
        help="score the forecasts of a service log with the sales of a later extract",
    )
    parser.add_argument(
        "--log",
        type=Path,
        required=True,
        help="forecast log written by `vgsales serve --forecast-log`",
    )
    parser.add_argument(
        "--include-late",
        action="store_true",
        help="also score forecasts made after the release date",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="CSV of every logged forecast with its status and outcome",
    )
    parser.set_defaults(handler=_reconcile)
