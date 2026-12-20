"""Command that searches the hyperparameters of a model.

``vgsales tune`` searches the hyperparameters of one model with Optuna on the
same expanding-window folds and saves the best configuration to
``output.tuned_dir``. ``evaluate`` and ``train`` apply the saved parameters
with ``--tuned``; models without a tuned file keep their configured values.
Because the folds that select the parameters are the folds that
``evaluate`` scores, the cross-validation scores of a tuned model are
optimistically biased. The holdout score of ``train --tuned`` is not.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vgsales import __version__
from vgsales.cli.common import (
    Commands,
    log_inputs,
    log_reports,
    print_header,
    print_run,
    read_dataset,
    report_directory,
    report_metadata,
    run_tags,
)
from vgsales.config import Config
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.evaluation.reports import SYNTHETIC, write_tuning_report
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.registry import missing_dependency
from vgsales.tracking import log_tuning_result, make_tracker
from vgsales.tuning.search import TuningResult, quiet_optuna, tune
from vgsales.tuning.spaces import get_space
from vgsales.tuning.store import save_tuned


def _tuned_dir(args: argparse.Namespace, config: Config, source: str) -> Path | None:
    if args.output_dir is not None:
        return args.output_dir
    if source == SYNTHETIC:
        return None
    return Path(config.output.tuned_dir)


def _tune(args: argparse.Namespace, config: Config) -> int:
    name = args.model
    get_space(name)
    hint = missing_dependency(name)
    if hint is not None:
        raise ImportError(f"model {name!r} is unavailable: {hint}")
    if not args.verbose:
        quiet_optuna()
    settings = config.tuning
    n_trials = settings.n_trials if args.n_trials is None else args.n_trials
    timeout = settings.timeout if args.timeout is None else args.timeout
    tracker = make_tracker(config.tracking)
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    with tracker.run(f"tune {name}", tags=run_tags("tune", source, name)):
        run_id = tracker.run_id
        log_inputs(tracker, config, dataset)
        X, y = dataset.development()
        cv = ExpandingWindowSplit.from_config(config.split, group_column=GROUP_COLUMN)
        result = tune(
            name,
            config,
            X,
            y,
            cv,
            n_trials=n_trials,
            timeout=timeout,
            metric=settings.metric,
            n_startup_trials=settings.n_startup_trials,
            n_warmup_steps=settings.n_warmup_steps,
        )
        log_tuning_result(tracker, result)
        _print_search(result)

        provenance = {
            "source": source,
            "version": __version__,
            "dataset": dataset.summary(),
        }
        if run_id is not None:
            provenance["mlflow_run_id"] = run_id
        directory = _tuned_dir(args, config, source)
        if directory is not None:
            saved = save_tuned(result, directory, provenance)
            tracker.log_artifact(saved, "tuned")
            print(f"\nsaved {saved}")
        report_dir = report_directory(args, config, source)
        if report_dir is not None:
            metadata = report_metadata(config, dataset, source)
            if run_id is not None:
                metadata["mlflow_run_id"] = run_id
            paths = write_tuning_report(result, report_dir, metadata)
            log_reports(tracker, paths)
            print("wrote " + ", ".join(str(path) for path in paths))
    print_run(run_id, config)
    return 0


def _print_search(result: TuningResult) -> None:
    metric = result.metric
    print(
        f"\nsearch of {result.name}: {result.n_trials()} trials "
        f"({result.n_trials('complete')} completed, "
        f"{result.n_trials('pruned')} pruned), sampler seed {result.seed}"
    )
    print(f"best fold mean {metric}: {result.best_value:.4f}")
    print("best parameters:")
    for key, value in result.best_params.items():
        shown = f"{value:.6g}" if isinstance(value, float) else value
        print(f"  {key}: {shown}")
    columns = ["fold", "val_start", "val_end", "n_train", "n_val"]
    folds = result.folds.loc[:, columns].copy()
    folds[metric] = result.best_fold_scores
    print(f"\nper-fold {metric} of the best configuration:")
    print(folds.to_string(index=False, float_format="{:.4f}".format))


def add_tune(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales tune`` to the command line."""
    parser = commands.add_parser(
        "tune",
        parents=[options],
        help="search hyperparameters with Optuna on the cross-validation folds",
    )
    parser.add_argument("--model", required=True, help="model to tune")
    parser.add_argument(
        "--n-trials", type=int, help="number of trials (default: tuning.n_trials)"
    )
    parser.add_argument(
        "--timeout", type=float, help="time budget in seconds (default: tuning.timeout)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="directory of the tuned parameters (default: output.tuned_dir; "
        "synthetic runs save parameters only when this is set)",
    )
    parser.set_defaults(handler=_tune)
