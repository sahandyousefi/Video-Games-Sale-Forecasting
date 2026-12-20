"""Commands that compare, fit and challenge the point models.

``vgsales evaluate`` compares the configured models under expanding-window
cross-validation on the development years, all on the same folds. It is the
model selection step and never reads the holdout. Configured models whose
optional library is not installed are skipped with a note; models named with
``--models`` must be available. Besides the paired tests of the fold scores it
reports the model confidence set of the out-of-fold forecasts, the models that
cannot be told apart from the best one (``model_set`` section). With
``--smearing``, or with ``target.retransform: smearing``, every model is scored
with both the naive and the smeared retransformation of its forecasts, from
the same fits.

``vgsales train`` fits one model on all development years, scores it once on
the holdout of the latest release years and saves the fitted estimator. Its
forecasts in units follow ``target.retransform``.

``vgsales challenge`` fits a champion (by default ``models.train``) and a
challenger on all development years, scores both on the holdout and
bootstraps the differences of their scores over title groups, for all
holdout rows and for the uncensored ones, with percentile intervals.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from vgsales.cli.common import (
    TUNED_HELP,
    Commands,
    build_model,
    compute_model_set,
    log_inputs,
    log_reports,
    model_params,
    print_header,
    print_run,
    read_dataset,
    report_directory,
    report_metadata,
    run_tags,
    tuned_params,
)
from vgsales.config import Config
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.evaluation.bootstrap import BootstrapComparison, paired_bootstrap
from vgsales.evaluation.combination import WeightRecorder, weight_matrix
from vgsales.evaluation.cv import compare_models, comparison_table
from vgsales.evaluation.metrics import PRIMARY_METRIC, regression_metrics
from vgsales.evaluation.model_set import point_losses
from vgsales.evaluation.reports import (
    paired_tests,
    write_challenge_report,
    write_cv_report,
    write_holdout_report,
)
from vgsales.evaluation.retransform import (
    compare_with_smearing,
    model_name,
    retransformation_table,
)
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.registry import is_available, missing_dependency, required_modules
from vgsales.models.target import SmearedTargetRegressor, wrap_target
from vgsales.tracking import (
    log_cv_result,
    log_holdout_scores,
    make_tracker,
    model_requirements,
)

SUMMARY_METRICS = ("rmsle", "mae_log", "r2_log", "rmse", "mae")


def _models_to_evaluate(
    args: argparse.Namespace, config: Config
) -> tuple[dict[str, BaseEstimator], list[str], dict[str, dict[str, Any]]]:
    if args.models:
        names, skipped = list(args.models), []
    else:
        names = [n for n in config.models.evaluate if is_available(n, config)]
        skipped = [n for n in config.models.evaluate if n not in names]
        for name in skipped:
            print(f"skipped {name}: {missing_dependency(name, config)}")
        if not names:
            raise ValueError("none of the configured models is available")
    tuned = tuned_params(args, config, names)
    models = {name: build_model(name, config, tuned.get(name)) for name in names}
    return models, skipped, tuned


def _cross_validate(
    models: Mapping[str, BaseEstimator],
    X: pd.DataFrame,
    y: np.ndarray,
    config: Config,
    smearing: bool,
    on_fold: WeightRecorder | None = None,
) -> dict[str, Any]:
    cv = ExpandingWindowSplit.from_config(config.split, group_column=GROUP_COLUMN)
    if not smearing:
        return compare_models(
            models,
            X,
            y,
            cv,
            target_transform=config.target.transform,
            on_fold=on_fold,
        )
    if config.target.transform != "log1p":
        raise ValueError("smearing needs target.transform log1p")
    return compare_with_smearing(
        models, X, y, cv, smearing_years=config.target.smearing_years, on_fold=on_fold
    )


def _print_weights(weights: pd.DataFrame) -> None:
    for name in dict.fromkeys(weights["model"]):
        print(
            f"\nstacked weights of {name} by fold, with the inner out-of-fold "
            "RMSE on the log scale:"
        )
        print(weight_matrix(weights, name).to_string(float_format="{:.4f}".format))


def _print_retransformation(results: Mapping[str, Any]) -> None:
    columns = ["rmsle_pooled", "rmse_pooled", "mean_error", "total_ratio"]
    columns.append("smearing_factor_mean")
    table = retransformation_table(results).loc[:, columns]
    print("\nnaive and smeared forecasts (pooled, sales in millions of units):")
    print(table.to_string(float_format="{:.4f}".format))


def _evaluate(args: argparse.Namespace, config: Config) -> int:
    models, skipped, tuned = _models_to_evaluate(args, config)
    smearing = args.smearing or config.target.retransform == "smearing"
    tracker = make_tracker(config.tracking)
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    with tracker.run("evaluate", tags=run_tags("evaluate", source)):
        run_id = tracker.run_id
        log_inputs(tracker, config, dataset)
        X, y = dataset.development()
        recorder = WeightRecorder()
        results = _cross_validate(models, X, y, config, smearing, recorder)
        weights = recorder.table()
        folds = next(iter(results.values())).per_fold
        print("\nfolds:")
        print(folds.loc[:, "fold":"n_purged"].to_string(index=False))
        columns = [f"{PRIMARY_METRIC}_mean", f"{PRIMARY_METRIC}_std"]
        columns += [f"{metric}_pooled" for metric in SUMMARY_METRICS]
        table = comparison_table(results).loc[:, columns]
        print("\ncross-validation scores (sales in millions of units):")
        print(table.to_string(float_format="{:.4f}".format))
        if smearing:
            _print_retransformation(results)
        for label, result in results.items():
            name = model_name(label)
            tags = run_tags("evaluate", source, label)
            with tracker.run(f"cv {label}", tags=tags, nested=True):
                params = model_params(config, name, tuned.get(name))
                tracker.log_params(params, prefix="model")
                log_cv_result(tracker, result)
        paired = paired_tests(results)
        if paired is not None:
            tracker.log_text(paired.to_csv(), "paired_tests.csv")
            reference = paired["reference"].iloc[0]
            print(
                f"\npaired Wilcoxon signed-rank tests of per-fold {PRIMARY_METRIC} "
                f"against {reference}:"
            )
            columns = ["n_better", "n_folds", "median_diff", "p_value", "p_holm"]
            print(paired.loc[:, columns].to_string(float_format="{:.4f}".format))
        metric = config.model_set.metric
        model_set = compute_model_set(point_losses(results, metric), X, metric, config)
        if model_set is not None:
            tracker.log_text(model_set.table.to_csv(), "model_set.csv")
        if not weights.empty:
            _print_weights(weights)
            tracker.log_text(weights.to_csv(index=False), "combination_weights.csv")
        directory = report_directory(args, config, source)
        if directory is not None:
            metadata = report_metadata(config, dataset, source)
            if skipped:
                metadata["skipped_models"] = skipped
            if tuned:
                metadata["tuned_params"] = tuned
            if run_id is not None:
                metadata["mlflow_run_id"] = run_id
            paths = write_cv_report(results, directory, metadata, weights, model_set)
            log_reports(tracker, paths)
            print("\nwrote " + ", ".join(str(path) for path in paths))
    print_run(run_id, config)
    return 0


def add_evaluate(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales evaluate`` to the command line."""
    parser = commands.add_parser(
        "evaluate",
        parents=[options],
        help="compare models with expanding-window cross-validation",
    )
    parser.add_argument("--models", nargs="+", help="models to compare")
    parser.add_argument("--tuned", action="store_true", help=TUNED_HELP)
    parser.add_argument(
        "--smearing",
        action="store_true",
        help="also score smeared forecasts of every model (default when "
        "target.retransform is smearing)",
    )
    parser.set_defaults(handler=_evaluate)


def _holdout_scores(
    y_true: np.ndarray, y_pred: np.ndarray, censored: np.ndarray
) -> dict[str, dict[str, float]]:
    scores = {"all": regression_metrics(y_true, y_pred)}
    if (~censored).any():
        scores["uncensored"] = regression_metrics(y_true[~censored], y_pred[~censored])
    return scores


def _train(args: argparse.Namespace, config: Config) -> int:
    name = args.model or config.models.train
    tuned = tuned_params(args, config, [name])
    model = wrap_target(build_model(name, config, tuned.get(name)), config.target)
    tracker = make_tracker(config.tracking)
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    with tracker.run(f"train {name}", tags=run_tags("train", source, name)):
        run_id = tracker.run_id
        log_inputs(tracker, config, dataset)
        tracker.log_params(model_params(config, name, tuned.get(name)), "model")
        X_dev, y_dev = dataset.development()
        model.fit(X_dev, y_dev)
        if isinstance(model, SmearedTargetRegressor):
            tracker.log_metrics({"smearing_factor": model.smearing_factor_})
            print(
                f"\nsmearing factor {model.smearing_factor_:.4f} from "
                f"{model.n_smearing_} residuals"
            )
        X_test, y_test = dataset.holdout()
        y_pred = model.predict(X_test)
        scores = _holdout_scores(y_test, y_pred, dataset.censored[dataset.test_idx])
        log_holdout_scores(tracker, scores)
        print(f"\nholdout scores of {name} (sales in millions of units):")
        print(pd.DataFrame(scores).T.to_string(float_format="{:.4f}".format))

        output = Path(args.output or Path(config.output.model_dir) / f"{name}.joblib")
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = report_metadata(config, dataset, source)
        if name in tuned:
            metadata["tuned_params"] = tuned[name]
        if run_id is not None:
            metadata["mlflow_run_id"] = run_id
        artifact = {"model": model, "name": name, **metadata, "holdout_scores": scores}
        joblib.dump(artifact, output)
        print(f"\nsaved {output}")
        registered = config.tracking.registered_model
        version = tracker.log_model(
            model,
            X_dev,
            registered_model=registered,
            requirements=model_requirements(*required_modules(name, config)),
            tags={
                "model": name,
                "source": source,
                f"holdout_{PRIMARY_METRIC}": scores["all"][PRIMARY_METRIC],
            },
        )
        if version is not None:
            print(f"registered {registered} version {version}")
        directory = report_directory(args, config, source)
        if directory is not None:
            paths = write_holdout_report(name, scores, directory, metadata)
            log_reports(tracker, paths)
            print("wrote " + ", ".join(str(path) for path in paths))
    print_run(run_id, config)
    return 0


def add_train(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales train`` to the command line."""
    parser = commands.add_parser(
        "train",
        parents=[options],
        help="fit on the development years and score the holdout",
    )
    parser.add_argument("--model", help="model to fit (default: models.train)")
    parser.add_argument("--output", type=Path, help="path of the saved model")
    parser.add_argument("--tuned", action="store_true", help=TUNED_HELP)
    parser.set_defaults(handler=_train)


def _challenge_models(args: argparse.Namespace, config: Config) -> tuple[str, str]:
    settings = config.challenger
    champion = args.champion or settings.champion or config.models.train
    challenger = args.challenger or settings.challenger
    if champion == challenger:
        raise ValueError(
            f"the champion and the challenger must be different models, got {champion}"
        )
    for name in (champion, challenger):
        hint = missing_dependency(name, config)
        if hint is not None:
            raise ImportError(f"model {name!r} is unavailable: {hint}")
    return champion, challenger


def _holdout_subsets(censored: np.ndarray, groups: np.ndarray) -> dict[str, np.ndarray]:
    subsets = {"all": np.ones(len(censored), dtype=bool)}
    uncensored = ~censored
    if censored.any() and len(set(groups[uncensored])) >= 2:
        subsets["uncensored"] = uncensored
    elif censored.any():
        print("skipped the uncensored rows: fewer than two title groups")
    return subsets


def _challenge(args: argparse.Namespace, config: Config) -> int:
    champion, challenger = _challenge_models(args, config)
    settings = config.challenger
    n_resamples = args.n_resamples or settings.n_resamples
    tuned = tuned_params(args, config, [champion, challenger])
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    X_dev, y_dev = dataset.development()
    X_test, y_test = dataset.holdout()
    predictions = {}
    for name in (champion, challenger):
        model = wrap_target(build_model(name, config, tuned.get(name)), config.target)
        model.fit(X_dev, y_dev)
        predictions[name] = np.asarray(model.predict(X_test), dtype=np.float64)
    groups = X_test[GROUP_COLUMN].to_numpy(dtype=object)
    censored = dataset.censored[dataset.test_idx]
    comparisons: dict[str, BootstrapComparison] = {}
    for subset, mask in _holdout_subsets(censored, groups).items():
        comparison = paired_bootstrap(
            y_test[mask],
            predictions[champion][mask],
            predictions[challenger][mask],
            groups[mask],
            metrics=settings.metrics,
            n_resamples=n_resamples,
            level=settings.level,
            seed=config.seed,
        )
        comparisons[subset] = comparison
        print(
            f"\n{subset} holdout rows: {comparison.n_rows} rows, "
            f"{comparison.n_groups} titles; {challenger} minus {champion}, "
            f"{n_resamples} replicates:"
        )
        print(comparison.table.to_string(float_format="{:.4f}".format))
        print(f"verdict on {comparison.table.index[0]}: {comparison.verdict()}")
    directory = report_directory(args, config, source)
    if directory is not None:
        metadata = report_metadata(config, dataset, source)
        if tuned:
            metadata["tuned_params"] = tuned
        paths = write_challenge_report(
            champion, challenger, comparisons, directory, metadata
        )
        print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


def add_challenge(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales challenge`` to the command line."""
    parser = commands.add_parser(
        "challenge",
        parents=[options],
        help="compare a challenger with the champion on the holdout, with "
        "title-group bootstrap intervals",
    )
    parser.add_argument(
        "--champion",
        help="served model (default: challenger.champion, else models.train)",
    )
    parser.add_argument(
        "--challenger", help="candidate model (default: challenger.challenger)"
    )
    parser.add_argument(
        "--n-resamples",
        type=int,
        help="bootstrap replicates (default: challenger.n_resamples)",
    )
    parser.add_argument("--tuned", action="store_true", help=TUNED_HELP)
    parser.set_defaults(handler=_challenge)
