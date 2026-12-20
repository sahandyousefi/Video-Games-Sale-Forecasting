"""Commands that build, update and serve the model bundle.

``vgsales bundle`` builds the serving bundle of one model: the point model
fitted on the earlier development years, with split conformal, Mondrian or
normalized conformal intervals (``intervals.bundle_method``, or
``--interval-method``) calibrated on the latest
``intervals.calibration_years``. It scores the bundle once on the holdout,
with the coverage of its intervals by release year, the bounds on their miss
rate that hold whatever the right-censored releases go on to sell, and the
backtests of the misses in order of release month, and saves it for the
prediction service.
``vgsales bundle --update-level`` fits nothing: it loads a saved bundle
(``--bundle``), takes the uncensored releases of the release years after its
fitting years and its latest update, applies the adaptive conformal update
of its working level one year at a time with step size
``intervals.bundle_gamma`` (or ``--gamma``), saves the bundle and reports
the levels.

``vgsales serve`` answers HTTP requests for forecasts and intervals from a
saved bundle (:mod:`vgsales.serving.api`); it needs the serve extras. With
``--forecast-log`` it appends every forecast, with its request and the
identity of the bundle, to a JSON lines file
(:mod:`vgsales.serving.forecast_log`).
"""

from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd

from vgsales.cli.common import (
    TUNED_HELP,
    Commands,
    add_config_argument,
    log_inputs,
    log_reports,
    model_params,
    print_backtests,
    print_header,
    print_miss_bounds,
    print_run,
    read_dataset,
    report_directory,
    report_metadata,
    run_tags,
    tuned_params,
)
from vgsales.config import BUNDLE_INTERVAL_METHODS, Config
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.evaluation.backtest import release_order
from vgsales.evaluation.censoring import miss_bounds_table
from vgsales.evaluation.coverage import coverage_by
from vgsales.evaluation.reconciliation import subset_backtests, subset_scores
from vgsales.evaluation.reports import write_bundle_report, write_level_report
from vgsales.serving.bundle import ModelBundle, fit_bundle
from vgsales.tracking import log_holdout_scores, make_tracker


def _print_bundle(bundle: ModelBundle) -> None:
    first_year = bundle.features.release_years[0]
    cal_start, cal_end = bundle.calibration_years
    print(
        f"\nbundle of {bundle.model_name}: point model fitted on {bundle.n_train} "
        f"rows ({first_year}-{cal_start - 1}), calibrated on "
        f"{bundle.n_calibration} rows ({cal_start}-{cal_end})"
    )
    level = f"central {1 - bundle.alpha:.0%} intervals"
    details = bundle.interval_details()
    if bundle.interval_method == "mondrian":
        print(
            f"mondrian intervals by {', '.join(details['by'])}: "
            f"{details['n_calibrated']} of {details['n_categories']} categories "
            f"with their own quantile, pooled quantile {bundle.quantile:.4f} on "
            f"the {bundle.transform} scale, for {level}"
        )
    elif bundle.interval_method == "normalized":
        print(
            f"normalized intervals with scale model {details['scale_model']} "
            f"({details['scale_link']} link): "
            f"quantile {bundle.quantile:.4f} of the normalized scores, scale "
            f"floor {details['scale_floor_value']:.4f}, for {level}"
        )
    else:
        print(
            f"conformal quantile {bundle.quantile:.4f} on the {bundle.transform} "
            f"scale for {level}"
        )


def _default_bundle(config: Config, name: str | None = None) -> Path:
    name = name or config.models.train
    return Path(config.output.model_dir) / f"{name}_bundle.joblib"


def _last_level_year(bundle: ModelBundle) -> int:
    last = bundle.features.release_years[1]
    if bundle.level_history:
        last = max(last, bundle.level_history[-1].release_year)
    return last


def _update_level(args: argparse.Namespace, config: Config) -> int:
    if args.interval_method is not None or args.tuned:
        raise ValueError(
            "--interval-method and --tuned apply when a bundle is fitted, not "
            "with --update-level"
        )
    gamma = config.intervals.bundle_gamma if args.gamma is None else args.gamma
    if not 0.0 < gamma < math.inf:
        raise ValueError(f"--gamma must be a positive step size, got {gamma}")
    path = args.bundle or _default_bundle(config, args.model)
    bundle = ModelBundle.load(path)
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    last = _last_level_year(bundle)
    years = dataset.features[RELEASE_YEAR].to_numpy()
    later = years > last
    kept = later & ~dataset.censored
    print(
        f"\nlevel updates of {bundle.model_name} from {path}: releases after "
        f"{last}, {int(kept.sum())} used and {int((later & dataset.censored).sum())} "
        "right-censored left out"
    )
    if not kept.any():
        raise ValueError(f"no uncensored release after {last} to update the level")
    start = len(bundle.level_history)
    for year in np.unique(years[kept]):
        rows = kept & (years == year)
        bundle = bundle.update_level(
            dataset.features.loc[rows], dataset.target[rows], gamma
        )
    table = pd.DataFrame([step.to_dict() for step in bundle.level_history[start:]])
    columns = ["n", "level", "miscoverage", "next_level", "quantile", "capped"]
    print(f"\nworking level by release year (step size {gamma:g}):")
    print(
        table.set_index("release_year")
        .loc[:, columns]
        .to_string(float_format="{:.4f}".format)
    )
    bound = bundle.level_bound()
    print(
        f"\nworking level {bundle.level:.4f} for nominal miscoverage "
        f"{bundle.alpha:g}, after {len(bundle.level_history)} updates"
    )
    if bound is not None:
        mean = np.mean([step.miscoverage for step in bundle.level_history])
        print(
            f"mean miscoverage {mean:.4f}; bound on its deviation from "
            f"{bundle.alpha:g}: {bound:.4f}"
        )
    saved = bundle.save(args.output or path)
    print(f"\nsaved {saved}")
    directory = report_directory(args, config, source)
    if directory is not None:
        metadata = {
            **report_metadata(config, dataset, source),
            "bundle_path": str(saved),
        }
        paths = write_level_report(bundle.summary(), directory, metadata)
        print("wrote " + ", ".join(str(path) for path in paths))
    return 0


def _bundle(args: argparse.Namespace, config: Config) -> int:
    if args.update_level:
        return _update_level(args, config)
    if args.bundle is not None or args.gamma is not None:
        raise ValueError("--bundle and --gamma apply with --update-level")
    name = args.model or config.models.train
    tuned = tuned_params(args, config, [name])
    tracker = make_tracker(config.tracking)
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    with tracker.run(f"bundle {name}", tags=run_tags("bundle", source, name)):
        run_id = tracker.run_id
        log_inputs(tracker, config, dataset)
        tracker.log_params(model_params(config, name, tuned.get(name)), "model")
        metadata = report_metadata(config, dataset, source)
        if name in tuned:
            metadata["tuned_params"] = tuned[name]
        X_dev, y_dev = dataset.development()
        bundle = fit_bundle(
            name,
            config,
            X_dev,
            y_dev,
            dataset.reference,
            params=tuned.get(name),
            metadata=metadata,
            method=args.interval_method,
        )
        _print_bundle(bundle)
        tracker.log_params({"interval_method": bundle.interval_method})
        tracker.log_metrics({"quantile": bundle.quantile})

        X_test, y_test = dataset.holdout()
        predictions = bundle.predict_features(X_test)
        censored = dataset.censored[dataset.test_idx]
        scores = subset_scores(y_test, predictions, censored, bundle.alpha)
        log_holdout_scores(tracker, scores)
        columns = ["coverage", "below", "above", "width_log", "interval_score_log"]
        columns += ["rmsle", "mae_log"]
        print("\nholdout scores (sales in millions of units):")
        table = pd.DataFrame(scores).T.loc[:, columns]
        print(table.to_string(float_format="{:.4f}".format))
        intervals = predictions.loc[:, ["lower", "upper"]].assign(y_true=y_test)
        by_year = coverage_by(intervals, X_test[RELEASE_YEAR], bundle.alpha)
        print("\nholdout coverage by release year (Wilson 95% interval):")
        columns = ["n", "coverage", "coverage_low", "coverage_high"]
        print(by_year.loc[:, columns].to_string(float_format="{:.3f}".format))
        bounds = miss_bounds_table(
            intervals, censored, X_test[RELEASE_YEAR], bundle.alpha
        )
        print_miss_bounds(bounds, bundle.alpha, "holdout")
        backtests = subset_backtests(
            y_test,
            predictions,
            censored,
            release_order(X_test),
            bundle.alpha,
            config.seed,
        )
        print_backtests(backtests, "holdout backtests of the interval misses")

        saved = bundle.save(args.output or _default_bundle(config, name))
        tracker.log_artifact(saved, "bundle")
        print(f"\nsaved {saved}")
        directory = report_directory(args, config, source)
        if directory is not None:
            metadata["bundle_path"] = str(saved)
            if run_id is not None:
                metadata["mlflow_run_id"] = run_id
            summary = bundle.summary()
            paths = write_bundle_report(
                summary, scores, by_year, directory, metadata, backtests, bounds
            )
            log_reports(tracker, paths)
            print("wrote " + ", ".join(str(path) for path in paths))
    print_run(run_id, config)
    return 0


def add_bundle(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales bundle`` to the command line."""
    parser = commands.add_parser(
        "bundle",
        parents=[options],
        help="fit and save the serving bundle with conformal intervals, scored "
        "on the holdout, or update the interval level of a saved bundle",
    )
    parser.add_argument("--model", help="point model (default: models.train)")
    parser.add_argument(
        "--interval-method",
        choices=BUNDLE_INTERVAL_METHODS,
        help="interval method of the bundle (default: intervals.bundle_method)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="path of the saved bundle (with --update-level: default the "
        "updated bundle's own path)",
    )
    parser.add_argument("--tuned", action="store_true", help=TUNED_HELP)
    parser.add_argument(
        "--update-level",
        action="store_true",
        help="instead of fitting, update the working level of a saved bundle "
        "from the uncensored releases after its fitting years and latest update",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        help="bundle to update (default: the bundle of --model or models.train "
        "in output.model_dir)",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        help="step size of the update (default: intervals.bundle_gamma)",
    )
    parser.set_defaults(handler=_bundle)


def _serve(args: argparse.Namespace, config: Config) -> int:
    for module in ("fastapi", "uvicorn"):
        if importlib.util.find_spec(module) is None:
            raise ImportError(
                'the service needs FastAPI and uvicorn: pip install "vgsales[serve]"'
            )
    import uvicorn

    from vgsales.serving.api import create_app

    default = Path(config.output.model_dir) / f"{config.models.train}_bundle.joblib"
    path = args.bundle or default
    bundle = ModelBundle.load(path)
    app = create_app(bundle, args.forecast_log)
    print(f"serving {bundle.model_name} from {path} on http://{args.host}:{args.port}")
    if args.forecast_log is not None:
        print(f"logging forecasts to {args.forecast_log}")
    level = "info" if args.verbose else "warning"
    uvicorn.run(app, host=args.host, port=args.port, log_level=level)
    return 0


def add_serve(commands: Commands, _options: argparse.ArgumentParser) -> None:
    """Add ``vgsales serve`` to the command line."""
    parser = commands.add_parser("serve", help="serve a model bundle over HTTP")
    add_config_argument(parser)
    parser.add_argument(
        "--bundle",
        type=Path,
        help="bundle to serve (default: the bundle of models.train in "
        "output.model_dir)",
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="interface (default: %(default)s)"
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="port (default: %(default)s)"
    )
    parser.add_argument(
        "--forecast-log",
        type=Path,
        metavar="PATH",
        help="append every forecast to this JSON lines file (default: no log)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log requests")
    parser.set_defaults(handler=_serve)
