"""Command that compares the prediction interval methods.

``vgsales intervals`` compares the configured prediction interval methods
on the same expanding-window folds, reports their coverage, width and
interval score with the model confidence set of the methods by that score,
and their coverage by release year, by genre, by console generation and by
equal-size bins of the point forecast, with a test of equal coverage across
these bins, the Kupiec and Christoffersen backtests of the out-of-fold misses
in order of release month, and a reliability figure of up to three methods
when matplotlib is installed. For weighted conformal
intervals it also reports the effective calibration size and the share of
unbounded rows of each fold. Over the last ``intervals.adaptive_years``
development years it compares adaptive conformal intervals, whose level is
updated after each year, with split conformal intervals on the same yearly
fits. With ``--scale-links`` it also refits the normalized intervals and the
conformal predictive distribution with both links of their scale model
(``intervals.scale_link``) and compares the two on the folds. Like
``evaluate``, it never reads the holdout.
"""

from __future__ import annotations

import argparse
import importlib.util
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from vgsales.cli.common import (
    Commands,
    compute_model_set,
    print_backtests,
    print_header,
    read_dataset,
    report_directory,
    report_metadata,
)
from vgsales.config import Config
from vgsales.data.platforms import platform_generation
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.evaluation.adaptive import (
    AdaptiveConformalResult,
    adaptive_summary,
    adaptive_table,
    compare_adaptive,
    conformal_steps,
)
from vgsales.evaluation.backtest import backtest_table, release_order
from vgsales.evaluation.coverage import (
    FORECAST_BIN,
    MAX_FIGURE_METHODS,
    METHOD_COLUMN,
    coverage_by_forecast,
    coverage_homogeneity,
    coverage_table,
    plot_coverage_reliability,
)
from vgsales.evaluation.interval_cv import (
    compare_intervals,
    distribution_pit_table,
    grid_pit_table,
    interval_comparison_table,
    pit_table,
    weighted_grid_table,
)
from vgsales.evaluation.model_set import interval_losses
from vgsales.evaluation.reports import (
    adaptive_pivot,
    coverage_pivot,
    diagnostic_sections,
    pit_summary,
    write_interval_report,
)
from vgsales.evaluation.scale_links import (
    SCALE_LINK_METHODS,
    ScaleLinkComparison,
    compare_scale_links,
)
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.intervals import interval_dependency, make_interval_model
from vgsales.models.registry import make_model, missing_dependency

INTERVAL_SUMMARY = (
    "coverage",
    "below",
    "above",
    "width_log",
    "interval_score_log",
    "interval_score",
    "crps3_log",
    "crps_log",
    "crps_grid_log",
    "rmsle",
)
COVERAGE_FIGURE = Path("figures") / "interval_coverage.png"


def _interval_models(
    args: argparse.Namespace, config: Config
) -> tuple[dict[str, BaseEstimator], list[str]]:
    if args.methods:
        names, skipped = list(args.methods), []
    else:
        methods = config.intervals.methods
        names = [m for m in methods if interval_dependency(m, config) is None]
        skipped = [m for m in methods if m not in names]
        for name in skipped:
            print(f"skipped {name}: {interval_dependency(name, config)}")
        if not names:
            raise ValueError("none of the configured interval methods is available")
    return {name: make_interval_model(name, config) for name in names}, skipped


def _coverage_figure(
    by_year: pd.DataFrame, by_genre: pd.DataFrame, alpha: float, directory: Path
) -> Path | None:
    if importlib.util.find_spec("matplotlib") is None:
        print('\nskipped the reliability figure: pip install "vgsales[viz]"')
        return None
    n_methods = by_year[METHOD_COLUMN].nunique()
    if n_methods > MAX_FIGURE_METHODS:
        print(
            f"\nskipped the reliability figure: it shows at most "
            f"{MAX_FIGURE_METHODS} methods, got {n_methods}"
        )
        return None
    path = directory / COVERAGE_FIGURE
    path.parent.mkdir(parents=True, exist_ok=True)
    plot_coverage_reliability(by_year, by_genre, alpha, path=path)
    return path


def _adaptive_intervals(
    config: Config, X: pd.DataFrame, y: pd.Series
) -> dict[str, AdaptiveConformalResult] | None:
    settings = config.intervals
    if settings.adaptive_years is None:
        return None
    hint = missing_dependency(settings.point_model, config)
    if hint is not None:
        print(f"\nskipped the adaptive conformal evaluation: {hint}")
        return None
    cv = ExpandingWindowSplit(
        n_splits=settings.adaptive_years,
        min_train_years=config.split.min_train_years,
        gap_years=config.split.gap_years,
        group_column=GROUP_COLUMN,
    )
    try:
        steps = conformal_steps(
            make_model(settings.point_model, config),
            X,
            y,
            cv,
            alpha=settings.alpha,
            calibration_years=settings.calibration_years,
            target_transform=config.target.transform,
        )
    except ValueError as error:
        raise ValueError(
            f"intervals.adaptive_years={settings.adaptive_years}: {error}"
        ) from error
    results = compare_adaptive(steps, settings.alpha, settings.adaptive_gammas)
    columns = ["mean_coverage", "pooled_coverage", "deviation", "bound"]
    columns += ["rms_deviation", "mean_width_log", "n_unbounded", "final_level"]
    print(
        f"\nadaptive and split conformal intervals around {settings.point_model} "
        f"over the last {len(steps)} development years:"
    )
    summary = adaptive_summary(results).loc[:, columns]
    print(summary.to_string(float_format="{:.4f}".format))
    print("\nadaptive conformal coverage by release year:")
    table = adaptive_pivot(adaptive_table(results))
    print(table.to_string(float_format="{:.3f}".format))
    return results


def _scale_link_models(config: Config) -> dict[str, BaseEstimator]:
    """Methods whose scale model has a link; raises when a library is missing."""
    names = list(SCALE_LINK_METHODS)
    if not config.intervals.conformal_distribution_scaled:
        names.remove("conformal_distribution")
    return {name: make_interval_model(name, config) for name in names}


def _scale_links(
    models: Mapping[str, BaseEstimator],
    config: Config,
    X: pd.DataFrame,
    y: np.ndarray,
    cv: ExpandingWindowSplit,
) -> ScaleLinkComparison:
    result = compare_scale_links(
        models,
        X,
        y,
        cv,
        groups=X[GROUP_COLUMN],
        alpha=config.intervals.alpha,
        target_transform=config.target.transform,
        n_levels=config.intervals.n_levels,
        n_bins=config.intervals.forecast_bins,
        set_alpha=config.model_set.alpha,
        n_resamples=config.model_set.n_resamples,
        seed=config.seed,
    )
    print("\nlinks of the scale model (pooled scores, fold means of the shares):")
    print(result.summary().to_string(float_format="{:.4f}".format))
    print("\nlog link minus identity link by fold:")
    print(result.paired_tests().to_string(float_format="{:.4f}".format))
    return result


def _intervals(args: argparse.Namespace, config: Config) -> int:
    models, skipped = _interval_models(args, config)
    link_models = _scale_link_models(config) if args.scale_links else None
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    X, y = dataset.development()
    cv = ExpandingWindowSplit.from_config(config.split, group_column=GROUP_COLUMN)
    alpha = config.intervals.alpha
    results = compare_intervals(
        models,
        X,
        y,
        cv,
        alpha=alpha,
        target_transform=config.target.transform,
        n_levels=config.intervals.n_levels,
    )
    folds = next(iter(results.values())).per_fold
    print("\nfolds:")
    print(folds.loc[:, "fold":"n_purged"].to_string(index=False))
    table = interval_comparison_table(results)
    columns = ["coverage_mean", "coverage_std"]
    columns += [f"{metric}_pooled" for metric in INTERVAL_SUMMARY]
    table = table.loc[:, [c for c in columns if c in table.columns]]
    print(
        f"\ncross-validated central {1 - alpha:.0%} intervals "
        "(sales in millions of units):"
    )
    print(table.to_string(float_format="{:.4f}".format))
    model_set = compute_model_set(
        interval_losses(results), X, "interval_score_log", config
    )
    by_year = coverage_table(results, X[RELEASE_YEAR])
    by_genre = coverage_table(results, X["genre"])
    by_generation = coverage_table(results, platform_generation(X["console"]))
    print("\ncoverage by release year:")
    print(coverage_pivot(by_year, RELEASE_YEAR).to_string(float_format="{:.3f}".format))
    by_forecast = coverage_by_forecast(results, config.intervals.forecast_bins)
    print("\ncoverage by bin of the point forecast (lowest first):")
    wide = coverage_pivot(by_forecast, FORECAST_BIN)
    print(wide.to_string(float_format="{:.3f}".format))
    print("\nchi-square test of equal coverage across forecast bins:")
    tests = coverage_homogeneity(by_forecast, alpha)
    print(tests.to_string(float_format="{:.3f}".format))
    backtests = backtest_table(results, release_order(X), seed=config.seed)
    print_backtests(
        backtests, "backtests of the out-of-fold misses in order of release month"
    )
    print("\nPIT shares of the pooled out-of-fold rows:")
    print(pit_summary(pit_table(results)).to_string(float_format="{:.3f}".format))
    distribution = distribution_pit_table(results)
    if distribution is not None:
        summary = pit_summary(distribution, statistic="ks")
        print("\ncontinuous PIT shares of the predictive distributions:")
        print(summary.to_string(float_format="{:.3f}".format))
    grid = grid_pit_table(results)
    if grid is not None:
        n_bins = config.intervals.n_levels + 1
        print(f"\nPIT shares on the quantile grid ({n_bins} bins, lowest first):")
        print(pit_summary(grid).T.to_string(float_format="{:.3f}".format))
        weighted = weighted_grid_table(results)
        if weighted is not None:
            print("\nquantile-weighted CRPS on the grid, by part of the distribution:")
            print(weighted.T.to_string(float_format="{:.4f}".format))
    for heading, _, rows in diagnostic_sections(results):
        print(f"\n{heading.lower()} by fold:")
        print(rows.to_string(index=False, float_format="{:.3f}".format))
    links = None
    if link_models is not None:
        links = _scale_links(link_models, config, X, y, cv)
    adaptive = _adaptive_intervals(config, X, y)
    directory = report_directory(args, config, source)
    if directory is not None:
        directory = Path(directory)
        metadata = report_metadata(config, dataset, source)
        if skipped:
            metadata["skipped_models"] = skipped
        figure = _coverage_figure(by_year, by_genre, alpha, directory)
        if figure is not None:
            metadata["figure"] = COVERAGE_FIGURE.as_posix()
        paths = write_interval_report(
            results,
            by_year,
            by_genre,
            directory,
            metadata,
            by_generation,
            adaptive,
            by_forecast,
            backtests,
            model_set,
            links,
        )
        written = [*paths, figure] if figure is not None else list(paths)
        print("\nwrote " + ", ".join(str(path) for path in written))
    return 0


def add_intervals(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales intervals`` to the command line."""
    parser = commands.add_parser(
        "intervals",
        parents=[options],
        help="compare prediction interval methods with expanding-window "
        "cross-validation",
    )
    parser.add_argument(
        "--methods", nargs="+", help="interval methods (default: intervals.methods)"
    )
    parser.add_argument(
        "--scale-links",
        action="store_true",
        help="also compare the identity and log links of the scale model of the "
        "normalized and conformal_distribution methods",
    )
    parser.set_defaults(handler=_intervals)
