"""Commands that study the design of a model on the cross-validation folds.

``vgsales recency`` cross-validates the configured models with exponential
recency weights at every candidate half-life and with equal weights, on the
same expanding-window folds, and reports the half-life with the best fold
mean of ``recency.metric``. It never reads the holdout. A selected half-life
is applied by setting ``half_life`` in ``models.params`` of the model.

``vgsales ablation`` cross-validates one model (by default
``models.train``) with all configured features, without each feature group
of ``ablation.groups`` and without the groups of each variant, on the same
expanding-window folds, and reports the effect of every ablation on
``ablation.metric``. It never reads the holdout.

``vgsales seeds`` refits the seeded models of ``stability.models`` with
``stability.n_seeds`` consecutive seeds, on the expanding-window folds and on
all development years, and reports the spread of their fold scores and
holdout forecasts across seeds.

``vgsales monotone`` cross-validates the boosting models of
``monotone.models`` with and without the monotone constraints of
``monotone.constraints`` on the same expanding-window folds, and checks the
prediction paths of ``monotone.column`` on the validation rows. It never
reads the holdout.

``vgsales censoring`` censors the latest training years of every
expanding-window fold artificially and compares the treatments of incomplete
sales (complete, taken as final, left out, censored likelihood) with the
models of ``censoring.models`` at every half-life of ``censoring.half_lives``.
Development releases that are censored in the extract are left out, since
their final sales are unknown. It never reads the holdout.
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.base import BaseEstimator

from vgsales.cli.common import (
    TUNED_HELP,
    Commands,
    build_model,
    log_inputs,
    log_reports,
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
from vgsales.data.temporal import CENSORED
from vgsales.evaluation.ablation import (
    FULL,
    ablation_models,
    ablation_sets,
    ablation_table,
)
from vgsales.evaluation.censored_cv import (
    CensoringTreatmentComparison,
    compare_censoring_treatments,
)
from vgsales.evaluation.cv import compare_models
from vgsales.evaluation.monotonicity import compare_monotone, monotone_table
from vgsales.evaluation.recency import HalfLifeSelection, select_half_life
from vgsales.evaluation.reports import (
    write_ablation_report,
    write_censoring_report,
    write_monotone_report,
    write_recency_report,
    write_stability_report,
)
from vgsales.evaluation.stability import seed_sequence, stability_run, stability_table
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.censored import CENSORED_NAMES
from vgsales.models.registry import (
    HALF_LIFE,
    get_spec,
    is_available,
    missing_dependency,
    supports_recency_weights,
)
from vgsales.tracking import make_tracker


def _recency_models(
    args: argparse.Namespace, config: Config
) -> tuple[list[str], list[str]]:
    if args.models:
        names, skipped = list(args.models), []
    else:
        names = [n for n in config.recency.models if is_available(n, config)]
        skipped = [n for n in config.recency.models if n not in names]
        for name in skipped:
            print(f"skipped {name}: {missing_dependency(name, config)}")
        if not names:
            raise ValueError("none of the configured models is available")
    for name in names:
        if not supports_recency_weights(name, config):
            raise ValueError(f"model {name!r} does not accept sample weights")
    return names, skipped


def _print_recency(name: str, selection: HalfLifeSelection) -> None:
    metric = selection.metric
    table = selection.table.rename(index=lambda h: "equal" if np.isinf(h) else h)
    print(f"\nrecency weights of {name} (fold mean {metric}; equal = no weights):")
    print(table.to_string(float_format="{:.4f}".format))
    chosen = selection.best_half_life
    if chosen is None:
        print("selected: equal weights")
    else:
        print(f"selected: half-life {chosen:g} years")


def _recency(args: argparse.Namespace, config: Config) -> int:
    names, skipped = _recency_models(args, config)
    tuned = tuned_params(args, config, names)
    candidates = args.half_lives or config.recency.candidates
    tracker = make_tracker(config.tracking)
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    with tracker.run("recency", tags=run_tags("recency", source)):
        run_id = tracker.run_id
        log_inputs(tracker, config, dataset)
        X, y = dataset.development()
        cv = ExpandingWindowSplit.from_config(config.split, group_column=GROUP_COLUMN)
        selections = {}
        for name in names:
            # The search always starts from equal weights, whatever is configured.
            params = {**tuned.get(name, {}), HALF_LIFE: None}
            selection = select_half_life(
                build_model(name, config, params),
                X,
                y,
                cv,
                candidates,
                target_transform=config.target.transform,
                metric=config.recency.metric,
            )
            selections[name] = selection
            _print_recency(name, selection)
            tracker.log_text(selection.table.to_csv(), f"recency_{name}.csv")
        chosen = {
            name: selection.best_half_life for name, selection in selections.items()
        }
        tracker.log_params(chosen, prefix=HALF_LIFE)
        weighted = {name: h for name, h in chosen.items() if h is not None}
        if weighted:
            print("\nto apply, set in the configuration:")
            for name, half_life in weighted.items():
                print(f"  models.params.{name}.{HALF_LIFE}: {half_life:g}")
        directory = report_directory(args, config, source)
        if directory is not None:
            metadata = report_metadata(config, dataset, source)
            if skipped:
                metadata["skipped_models"] = skipped
            if tuned:
                metadata["tuned_params"] = tuned
            if run_id is not None:
                metadata["mlflow_run_id"] = run_id
            paths = write_recency_report(selections, directory, metadata)
            log_reports(tracker, paths)
            print("\nwrote " + ", ".join(str(path) for path in paths))
    print_run(run_id, config)
    return 0


def add_recency(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales recency`` to the command line."""
    parser = commands.add_parser(
        "recency",
        parents=[options],
        help="select the half-life of recency weights on the cross-validation folds",
    )
    parser.add_argument(
        "--models", nargs="+", help="models to weight (default: recency.models)"
    )
    parser.add_argument(
        "--half-lives",
        nargs="+",
        type=float,
        metavar="YEARS",
        help="candidate half-lives (default: recency.candidates)",
    )
    parser.add_argument("--tuned", action="store_true", help=TUNED_HELP)
    parser.set_defaults(handler=_recency)


def _ablation(args: argparse.Namespace, config: Config) -> int:
    settings = config.ablation
    name = args.model or settings.model or config.models.train
    tuned = tuned_params(args, config, [name])
    sets = ablation_sets(settings.groups, settings.variants)
    models = ablation_models(name, config, sets, tuned.get(name))
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    X, y = dataset.development()
    cv = ExpandingWindowSplit.from_config(config.split, group_column=GROUP_COLUMN)
    results = compare_models(models, X, y, cv, target_transform=config.target.transform)
    folds = results[FULL].per_fold
    print("\nfolds:")
    print(folds.loc[:, "fold":"n_purged"].to_string(index=False))
    table = ablation_table(results, sets, settings.metric)
    columns = ["mean", "delta_mean", "delta_std", "n_worse", "n_folds", "p_holm"]
    print(
        f"\nablations of {name} (fold mean {settings.metric}; delta = ablation "
        "minus full):"
    )
    print(table.loc[:, columns].to_string(float_format="{:.4f}".format))
    directory = report_directory(args, config, source)
    if directory is not None:
        metadata = report_metadata(config, dataset, source)
        if tuned:
            metadata["tuned_params"] = tuned
        paths = write_ablation_report(
            name, table, folds, settings.metric, directory, metadata
        )
        print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


def add_ablation(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales ablation`` to the command line."""
    parser = commands.add_parser(
        "ablation",
        parents=[options],
        help="cross-validate a model without each feature group",
    )
    parser.add_argument(
        "--model", help="model to ablate (default: ablation.model, else models.train)"
    )
    parser.add_argument("--tuned", action="store_true", help=TUNED_HELP)
    parser.set_defaults(handler=_ablation)


def _stability_models(
    args: argparse.Namespace, config: Config
) -> tuple[list[str], list[str]]:
    names = list(args.models or config.stability.models)
    for name in names:
        if not get_spec(name).seeded:
            raise ValueError(
                f"the fit of {name!r} does not depend on a seed; choose boosting "
                "or neural models"
            )
    if args.models:
        for name in names:
            hint = missing_dependency(name)
            if hint is not None:
                raise ImportError(f"model {name!r} is unavailable: {hint}")
        return names, []
    available = [name for name in names if is_available(name)]
    skipped = [name for name in names if name not in available]
    for name in skipped:
        print(f"skipped {name}: {missing_dependency(name)}")
    if not available:
        raise ValueError("none of the configured seeded models is available")
    return available, skipped


def _seeds(args: argparse.Namespace, config: Config) -> int:
    settings = config.stability
    names, skipped = _stability_models(args, config)
    seeds = seed_sequence(config.seed, args.n_seeds or settings.n_seeds)
    tuned = tuned_params(args, config, names)
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    X, y = dataset.development()
    X_test, y_test = dataset.holdout()
    folds = ExpandingWindowSplit.from_config(
        config.split, group_column=GROUP_COLUMN
    ).folds(X)
    runs = {}
    for name in names:

        def build(seed: int, name: str = name) -> BaseEstimator:
            return build_model(
                name, config, {**tuned.get(name, {}), "random_state": seed}
            )

        runs[name] = stability_run(
            build,
            X,
            y,
            X_test,
            y_test,
            folds,
            seeds,
            target_transform=config.target.transform,
        )
    table = stability_table(runs, settings.metric)
    print(f"\nseeds: {', '.join(str(seed) for seed in seeds)}")
    print(
        f"spread of {settings.metric} and of the holdout forecasts across seeds "
        "(forecast sd on the log(1 + sales) scale):"
    )
    print(table.to_string(float_format="{:.4f}".format))
    directory = report_directory(args, config, source)
    if directory is not None:
        metadata = report_metadata(config, dataset, source)
        if skipped:
            metadata["skipped_models"] = skipped
        if tuned:
            metadata["tuned_params"] = tuned
        paths = write_stability_report(runs, settings.metric, directory, metadata)
        print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


def add_seeds(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales seeds`` to the command line."""
    parser = commands.add_parser(
        "seeds",
        parents=[options],
        help="measure the spread of scores and forecasts across random seeds",
    )
    parser.add_argument(
        "--models", nargs="+", help="seeded models (default: stability.models)"
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        help="number of seeds from the global seed (default: stability.n_seeds)",
    )
    parser.add_argument("--tuned", action="store_true", help=TUNED_HELP)
    parser.set_defaults(handler=_seeds)


def _monotone_models(
    args: argparse.Namespace, config: Config
) -> tuple[list[str], list[str]]:
    names = list(args.models or config.monotone.models)
    for name in names:
        if get_spec(name).family != "boosting":
            raise ValueError(
                f"{name!r} takes no monotone constraints; choose boosting models"
            )
    if args.models:
        for name in names:
            hint = missing_dependency(name)
            if hint is not None:
                raise ImportError(f"model {name!r} is unavailable: {hint}")
        return names, []
    available = [name for name in names if is_available(name)]
    skipped = [name for name in names if name not in available]
    for name in skipped:
        print(f"skipped {name}: {missing_dependency(name)}")
    if not available:
        raise ValueError("none of the configured boosting models is available")
    return available, skipped


def _monotone(args: argparse.Namespace, config: Config) -> int:
    settings = config.monotone
    names, skipped = _monotone_models(args, config)
    tuned = tuned_params(args, config, names)
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    X, y = dataset.development()
    folds = ExpandingWindowSplit.from_config(
        config.split, group_column=GROUP_COLUMN
    ).folds(X)
    comparisons = {
        name: compare_monotone(
            build_model(name, config, tuned.get(name)),
            settings.constraints,
            X,
            y,
            folds,
            column=settings.column,
            fixed=settings.fixed,
            n_grid=settings.n_grid,
            target_transform=config.target.transform,
        )
        for name in names
    }
    table = monotone_table(comparisons, settings.metric)
    columns = ["mean", "pooled", "delta_mean", "n_better", "p_value"]
    columns += ["violating_rows", "mean_drop", "max_drop"]
    print(
        f"\n{settings.metric} without and with monotone constraints, and paths of "
        f"{settings.column} on the validation rows (drops on the modelling scale):"
    )
    print(table.loc[:, columns].to_string(float_format="{:.4f}".format))
    directory = report_directory(args, config, source)
    if directory is not None:
        metadata = report_metadata(config, dataset, source)
        if skipped:
            metadata["skipped_models"] = skipped
        if tuned:
            metadata["tuned_params"] = tuned
        paths = write_monotone_report(
            comparisons,
            settings.metric,
            settings.n_grid,
            directory,
            fixed=settings.fixed,
            metadata=metadata,
        )
        print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


def add_monotone(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales monotone`` to the command line."""
    parser = commands.add_parser(
        "monotone",
        parents=[options],
        help="compare boosting models with and without monotone constraints",
    )
    parser.add_argument(
        "--models", nargs="+", help="boosting models (default: monotone.models)"
    )
    parser.add_argument("--tuned", action="store_true", help=TUNED_HELP)
    parser.set_defaults(handler=_monotone)


def _censoring_models(
    args: argparse.Namespace, config: Config
) -> tuple[list[str], list[str]]:
    names = list(args.models or config.censoring.models)
    for name in names:
        if get_spec(name).family != "censored":
            raise ValueError(
                f"{name!r} does not read the censoring flags; "
                f"choose from {CENSORED_NAMES}"
            )
    if args.models:
        for name in names:
            hint = missing_dependency(name)
            if hint is not None:
                raise ImportError(f"model {name!r} is unavailable: {hint}")
        return names, []
    available = [name for name in names if is_available(name)]
    skipped = [name for name in names if name not in available]
    for name in skipped:
        print(f"skipped {name}: {missing_dependency(name)}")
    if not available:
        raise ValueError("none of the configured censored models is available")
    return available, skipped


def _print_censoring(name: str, comparison: CensoringTreatmentComparison) -> None:
    metric = comparison.metric
    columns = [f"{metric}_mean", f"{metric}_pooled", "mean_error_log", "in_set"]
    print(
        f"\n{name}, half-life {comparison.half_life:g} years (share at the edge "
        f"of the window {comparison.edge_share:.1%}):"
    )
    print(comparison.summary().loc[:, columns].to_string(float_format="{:.4f}".format))


def _censoring(args: argparse.Namespace, config: Config) -> int:
    settings = config.censoring
    window = config.data.censoring_window_years
    if window < 1:
        raise ValueError("vgsales censoring needs data.censoring_window_years >= 1")
    names, skipped = _censoring_models(args, config)
    half_lives = list(dict.fromkeys(args.half_lives or settings.half_lives))
    tuned = tuned_params(args, config, names)
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    X, y = dataset.development()
    dates = dataset.release_dates.iloc[dataset.dev_idx]
    final = ~X[CENSORED].to_numpy(dtype=bool)
    if not final.all():
        print(
            f"left out {int((~final).sum())} development releases inside the "
            "censoring window, whose final sales are unknown"
        )
        X, y, dates = X.loc[final], y[final], dates.loc[final]
    folds = ExpandingWindowSplit.from_config(
        config.split, group_column=GROUP_COLUMN
    ).folds(X)
    print(
        f"\ntreatments of the training releases within {window} years of the "
        f"snapshot of each fold, compared by {settings.metric}:"
    )
    comparisons: dict[str, dict[float, CensoringTreatmentComparison]] = {}
    for name in names:
        comparisons[name] = {}
        for half_life in half_lives:
            comparison = compare_censoring_treatments(
                build_model(name, config, tuned.get(name)),
                X,
                y,
                folds,
                release_dates=dates,
                groups=X[GROUP_COLUMN],
                window_years=window,
                half_life=half_life,
                target_transform=config.target.transform,
                metric=settings.metric,
                set_alpha=config.model_set.alpha,
                n_resamples=config.model_set.n_resamples,
                seed=config.seed,
            )
            comparisons[name][half_life] = comparison
            _print_censoring(name, comparison)
    directory = report_directory(args, config, source)
    if directory is not None:
        metadata = report_metadata(config, dataset, source)
        if skipped:
            metadata["skipped_models"] = skipped
        if tuned:
            metadata["tuned_params"] = tuned
        paths = write_censoring_report(comparisons, directory, metadata)
        print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


def add_censoring(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales censoring`` to the command line."""
    parser = commands.add_parser(
        "censoring",
        parents=[options],
        help="compare the treatments of incomplete sales on censored folds",
    )
    parser.add_argument(
        "--models", nargs="+", help="censored models (default: censoring.models)"
    )
    parser.add_argument(
        "--half-lives",
        nargs="+",
        type=float,
        help="half-lives of the sales rate in years (default: censoring.half_lives)",
    )
    parser.add_argument("--tuned", action="store_true", help=TUNED_HELP)
    parser.set_defaults(handler=_censoring)
