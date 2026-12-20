"""Options, inputs, model construction and output shared by the commands."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, TypeAlias

import pandas as pd
from sklearn.base import BaseEstimator

from vgsales import __version__
from vgsales.config import DEFAULT_CONFIG_PATH, Config
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import Dataset, load_dataset, prepare_dataset
from vgsales.evaluation.backtest import BACKTEST_COLUMNS
from vgsales.evaluation.model_set import ModelConfidenceSet, model_confidence_set
from vgsales.evaluation.reports import SYNTHETIC
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.registry import make_model
from vgsales.provenance import provenance
from vgsales.tracking import Tracker
from vgsales.tuning.spaces import get_space
from vgsales.tuning.store import tuned_overrides, tuned_path

Commands: TypeAlias = argparse._SubParsersAction
TUNED_HELP = "apply tuned parameters from output.tuned_dir where they exist"


def add_config_argument(parser: argparse.ArgumentParser) -> None:
    """Add the ``--config`` option, whose default is the packaged configuration."""
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="YAML configuration (default: configs/default.yaml)",
    )


def shared_options() -> argparse.ArgumentParser:
    """Options of the commands that read an extract and write reports."""
    parser = argparse.ArgumentParser(add_help=False)
    add_config_argument(parser)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--data", type=Path, help="CSV extract (default: data.raw_path)"
    )
    source.add_argument(
        "--synthetic",
        type=int,
        metavar="N_TITLES",
        help="use the synthetic generator with this many titles",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        help="directory for JSON and markdown reports (default: output.report_dir; "
        "synthetic runs write reports only when this is set)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress")
    return parser


def build_model(
    name: str, config: Config, tuned: Mapping[str, Any] | None = None
) -> BaseEstimator:
    """Build the unfitted model ``name``.

    Parameters in ``tuned`` replace the configured ones.
    """
    return make_model(name, config, **dict(tuned or {}))


def tuned_params(
    args: argparse.Namespace, config: Config, names: Iterable[str]
) -> dict[str, dict[str, Any]]:
    if not args.tuned:
        return {}
    names = list(names)
    directory = Path(config.output.tuned_dir)
    tuned = tuned_overrides(names, directory)
    for name in _searchable(names):
        if name in tuned:
            print(f"{name}: tuned parameters from {tuned_path(directory, name)}")
        else:
            print(f"{name}: no tuned parameters in {directory}; configured values")
    return tuned


def _searchable(names: Iterable[str]) -> list[str]:
    searchable = []
    for name in names:
        try:
            get_space(name)
        except ValueError:
            continue
        searchable.append(name)
    return searchable


def read_dataset(args: argparse.Namespace, config: Config) -> tuple[Dataset, str]:
    if args.synthetic is not None:
        raw = make_synthetic(SyntheticSpec(n_titles=args.synthetic), seed=config.seed)
        return prepare_dataset(raw, config), SYNTHETIC
    path = Path(args.data or config.data.raw_path)
    return load_dataset(config, path), str(path)


def report_directory(
    args: argparse.Namespace, config: Config, source: str
) -> Path | None:
    if args.report_dir is not None:
        return args.report_dir
    if source == SYNTHETIC:
        return None
    return Path(config.output.report_dir)


def report_metadata(config: Config, dataset: Dataset, source: str) -> dict[str, Any]:
    return {
        "source": source,
        "version": __version__,
        "config": config.to_dict(),
        **provenance(dataset.fingerprint, config),
        "dataset": dataset.summary(),
    }


def print_header(dataset: Dataset, source: str) -> None:
    summary = dataset.summary()
    dev, test = summary["development"], summary["holdout"]
    print(f"vgsales {__version__}; source: {source}")
    if source == SYNTHETIC:
        print("synthetic data: scores describe the generator, not the market")
    print(
        f"development: {dev['n_rows']} rows, {dev['first_year']}-{dev['last_year']}; "
        f"holdout: {test['n_rows']} rows, {test['first_year']}-{test['last_year']} "
        f"({test['n_censored']} right-censored); purged: {summary['n_purged']}"
    )


def run_tags(command: str, source: str, model: str | None = None) -> dict[str, str]:
    tags = {"command": command, "source": source, "version": __version__}
    if model is not None:
        tags["model"] = model
    return tags


def log_inputs(tracker: Tracker, config: Config, dataset: Dataset) -> None:
    tracker.log_params(config.to_dict())
    tracker.log_params(dataset.summary(), prefix="dataset")
    digests = provenance(dataset.fingerprint, config)["fingerprints"]
    tracker.set_tags(
        {f"{key}_sha256": digest for key, digest in digests.items() if digest}
    )


def model_params(
    config: Config, name: str, tuned: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    return {**config.models.params_for(name), **dict(tuned or {})}


def log_reports(tracker: Tracker, paths: Iterable[Path]) -> None:
    for path in paths:
        tracker.log_artifact(path, "reports")


def print_run(run_id: str | None, config: Config) -> None:
    if run_id is not None:
        experiment = config.tracking.experiment
        print(f"\nMLflow run {run_id} in experiment {experiment}")


def compute_model_set(
    losses: pd.DataFrame, X: pd.DataFrame, metric: str, config: Config
) -> ModelConfidenceSet | None:
    """Model confidence set of the columns of ``losses``, None for a single one."""
    if losses.shape[1] < 2:
        return None
    settings = config.model_set
    result = model_confidence_set(
        losses,
        X[GROUP_COLUMN].loc[losses.index],
        alpha=settings.alpha,
        n_resamples=settings.n_resamples,
        seed=config.seed,
        metric=metric,
    )
    print(
        f"\n{1 - result.alpha:.0%} model confidence set by {metric} "
        f"({result.n_resamples} resamples of {result.n_groups} title groups):"
    )
    columns = ["relative_loss", "statistic", "step", "p_value", "in_set"]
    print(result.table.loc[:, columns].to_string(float_format="{:.4f}".format))
    return result


def print_backtests(table: pd.DataFrame, heading: str) -> None:
    print(f"\n{heading}:")
    columns = table.loc[:, list(BACKTEST_COLUMNS)]
    print(columns.to_string(float_format="{:.3f}".format))


def print_miss_bounds(table: pd.DataFrame, alpha: float, rows: str) -> None:
    print(
        f"\nbounds on the {rows} miss rate, recorded sales of censored releases "
        f"as lower bounds (nominal {alpha:g}):"
    )
    columns = ["n", "n_censored", "settled", "open", "recorded"]
    columns += ["miss_low", "miss_high", "limit_low", "limit_high", "p_value"]
    print(table.loc[:, columns].to_string(float_format="{:.3f}".format))
