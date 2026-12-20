"""Commands that evaluate the uses of the predictive distributions.

``vgsales slate`` forecasts the total sales of the releases of each
validation year of the expanding-window folds from the Gaussian predictive
distributions of the ``gaussian`` interval method, with independent releases
and with a year effect shared by the releases of one year, whose variance is
estimated on the training years of each fold. It scores the coverage,
interval score, CRPS and PIT of the totals and never reads the holdout.

``vgsales decisions`` sets a production quantity for every validation
release of the expanding-window folds at the critical fractile
:math:`c_u / (c_u + c_o)` of each predictive distribution of
``decisions.methods``, and scores the quantities by their realized
newsvendor cost against the point forecast of ``intervals.point_model``,
with and without a markup estimated on the latest training years. It adds
the Murphy diagrams of the rules at each fractile, with the shares of
``decisions.n_thresholds`` thresholds at which each rule scores below the
point forecast and a check of dominance, and draws them when matplotlib is
installed. It never reads the holdout.

``vgsales events`` forecasts the probability that every validation release
of the expanding-window folds sells more than each volume in
``events.thresholds``, from each predictive distribution of
``events.methods``. It scores the probabilities by the Brier score, its
decomposition into miscalibration, discrimination and uncertainty and the
skill against the event frequency of the training years, and draws the
reliability diagrams when matplotlib is installed. For the conformal predictive
distribution it compares the generalized Pareto tail of the calibration scores
with the exponential one on the validation years. It never reads the holdout.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

from sklearn.base import BaseEstimator

from vgsales.cli.common import (
    Commands,
    print_header,
    read_dataset,
    report_directory,
    report_metadata,
)
from vgsales.config import DECISION_METHODS, Config
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.evaluation.decisions import POINT, DecisionEvaluation, evaluate_decisions
from vgsales.evaluation.event_cv import (
    MAX_RELIABILITY_METHODS,
    EventEvaluation,
    evaluate_events,
    plot_reliability_diagrams,
)
from vgsales.evaluation.murphy import MAX_FIGURE_FORECASTS, plot_murphy_diagrams
from vgsales.evaluation.reports import (
    write_decision_report,
    write_event_report,
    write_slate_report,
)
from vgsales.evaluation.slate import evaluate_slates
from vgsales.evaluation.tails import TailEvaluation
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.intervals import interval_dependency, make_interval_model
from vgsales.models.registry import make_model, missing_dependency

MURPHY_FIGURE = Path("figures") / "murphy_diagrams.png"
RELIABILITY_FIGURE = Path("figures") / "event_reliability.png"


def _slate(args: argparse.Namespace, config: Config) -> int:
    if config.target.transform != "log1p":
        raise ValueError("slate forecasts need target.transform: log1p")
    hint = interval_dependency("gaussian", config)
    if hint is not None:
        raise ImportError(f"the gaussian interval method is unavailable: {hint}")
    settings = config.slate
    estimator = make_interval_model("gaussian", config)
    point = make_model(config.intervals.point_model, config)
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    X, y = dataset.development()
    cv = ExpandingWindowSplit.from_config(config.split, group_column=GROUP_COLUMN)
    alpha = config.intervals.alpha
    n_draws = args.n_draws or settings.n_draws
    result = evaluate_slates(
        estimator,
        point,
        X,
        y,
        cv,
        alpha=alpha,
        year_effect_years=settings.year_effect_years,
        min_train_years=settings.min_train_years,
        gap_years=config.split.gap_years,
        group_column=GROUP_COLUMN,
        n_draws=n_draws,
        seed=config.seed,
    )
    print("\nyear effect by fold (log(1 + sales) scale):")
    print(result.year_effects.to_string(index=False, float_format="{:.4f}".format))
    columns = ["release_year", "method", "n_releases", "observed", "median"]
    columns += ["lower", "upper", "pit"]
    print(f"\nslate totals in millions of units, central {1 - alpha:.0%} intervals:")
    table = result.per_slate.loc[:, columns]
    print(table.to_string(index=False, float_format="{:.3f}".format))
    print(f"\nslate scores over {result.folds.shape[0]} folds ({n_draws} draws):")
    print(result.summary().to_string(float_format="{:.3f}".format))
    print("\nyear effect minus independent, signed-rank tests:")
    print(result.paired_tests().to_string(float_format="{:.4f}".format))
    directory = report_directory(args, config, source)
    if directory is not None:
        metadata = report_metadata(config, dataset, source)
        paths = write_slate_report(result, directory, metadata)
        print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


def add_slate(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales slate`` to the command line."""
    parser = commands.add_parser(
        "slate",
        parents=[options],
        help="forecast the total sales of each validation year with and without "
        "a shared year effect",
    )
    parser.add_argument(
        "--n-draws",
        type=int,
        help="Monte Carlo draws of each total (default: slate.n_draws)",
    )
    parser.set_defaults(handler=_slate)


def _distribution_models(
    args: argparse.Namespace, config: Config, methods: tuple[str, ...]
) -> tuple[dict[str, BaseEstimator], list[str]]:
    """Interval models of ``--methods``, or of the available configured ``methods``."""
    if args.methods:
        unknown = sorted(set(args.methods) - set(DECISION_METHODS))
        if unknown:
            raise ValueError(
                f"methods {unknown} give no predictive distribution; choose from "
                f"{DECISION_METHODS}"
            )
        names, skipped = list(dict.fromkeys(args.methods)), []
    else:
        names = [m for m in methods if interval_dependency(m, config) is None]
        skipped = [m for m in methods if m not in names]
        for name in skipped:
            print(f"skipped {name}: {interval_dependency(name, config)}")
        if not names:
            raise ValueError("none of the configured distributions is available")
    return {name: make_interval_model(name, config) for name in names}, skipped


def _murphy_figure(result: DecisionEvaluation, directory: Path) -> Path | None:
    if importlib.util.find_spec("matplotlib") is None:
        print('\nskipped the Murphy diagrams: pip install "vgsales[viz]"')
        return None
    n_rules = len(result.rules) - 1
    if n_rules > MAX_FIGURE_FORECASTS:
        print(
            f"\nskipped the Murphy diagrams: they show at most "
            f"{MAX_FIGURE_FORECASTS} rules besides point, got {n_rules}"
        )
        return None
    path = directory / MURPHY_FIGURE
    path.parent.mkdir(parents=True, exist_ok=True)
    plot_murphy_diagrams(result.murphy_curves(), reference=POINT, path=path)
    return path


def _decisions(args: argparse.Namespace, config: Config) -> int:
    if config.target.transform != "log1p":
        raise ValueError("decision costs need target.transform: log1p")
    settings, intervals = config.decisions, config.intervals
    hint = missing_dependency(intervals.point_model, config)
    if hint is not None:
        raise ImportError(
            f"point model {intervals.point_model!r} is unavailable: {hint}"
        )
    distributions, skipped = _distribution_models(args, config, settings.methods)
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    X, y = dataset.development()
    cv = ExpandingWindowSplit.from_config(config.split, group_column=GROUP_COLUMN)
    result = evaluate_decisions(
        distributions,
        make_model(intervals.point_model, config),
        X,
        y,
        cv,
        underage_costs=settings.underage_costs,
        overage_cost=settings.overage_cost,
        calibration_years=intervals.calibration_years,
        n_thresholds=settings.n_thresholds,
    )
    print(
        f"\nnewsvendor cost per release, overage cost {settings.overage_cost:g} "
        "per million units:"
    )
    print(result.summary().to_string(float_format="{:.4f}".format))
    print("\nrule minus point, signed-rank tests of the fold mean costs:")
    print(result.paired_tests().to_string(float_format="{:.4f}".format))
    print(
        f"\nMurphy diagrams against point, shares of {settings.n_thresholds} "
        "thresholds:"
    )
    print(result.murphy_summary().to_string(float_format="{:.3f}".format))
    directory = report_directory(args, config, source)
    if directory is not None:
        directory = Path(directory)
        metadata = report_metadata(config, dataset, source)
        if skipped:
            metadata["skipped_models"] = skipped
        figure = _murphy_figure(result, directory)
        if figure is not None:
            metadata["figure"] = MURPHY_FIGURE.as_posix()
        paths = write_decision_report(result, directory, metadata)
        written = [*paths, figure] if figure is not None else list(paths)
        print("\nwrote " + ", ".join(str(path) for path in written))
    return 0


def add_decisions(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales decisions`` to the command line."""
    parser = commands.add_parser(
        "decisions",
        parents=[options],
        help="score production quantities at the critical fractile by their "
        "newsvendor cost on the cross-validation folds",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        help="predictive distributions (default: decisions.methods)",
    )
    parser.set_defaults(handler=_decisions)


def _reliability_figure(
    result: EventEvaluation, config: Config, directory: Path
) -> Path | None:
    if importlib.util.find_spec("matplotlib") is None:
        print('\nskipped the reliability diagrams: pip install "vgsales[viz]"')
        return None
    n_methods = len(result.methods) - 1
    if n_methods > MAX_RELIABILITY_METHODS:
        print(
            f"\nskipped the reliability diagrams: they show at most "
            f"{MAX_RELIABILITY_METHODS} distributions, got {n_methods}"
        )
        return None
    path = directory / RELIABILITY_FIGURE
    path.parent.mkdir(parents=True, exist_ok=True)
    plot_reliability_diagrams(
        result,
        level=config.events.band_level,
        n_resamples=config.events.n_resamples,
        seed=config.seed,
        path=path,
    )
    return path


def _print_tails(method: str, tails: TailEvaluation) -> None:
    columns = ["fold", "n", "n_exceedances", "shape", "shape_low", "shape_high"]
    fits = tails.fits().loc[:, [*columns, "p_exponential", "floored_share"]]
    print(f"\ngeneralized Pareto tail of the scores of {method}, by fold:")
    print(fits.to_string(index=False, float_format="{:.3f}".format))
    print("\nvalidation scores above the tail quantiles, all folds:")
    print(tails.quantile_backtests().to_string(float_format="{:.4f}".format))
    print("\nevents beyond the largest calibration score, by tail model:")
    print(tails.events_beyond_maximum().to_string(float_format="{:.3f}".format))


def _events(args: argparse.Namespace, config: Config) -> int:
    if config.target.transform != "log1p":
        raise ValueError("event forecasts need target.transform: log1p")
    settings = config.events
    distributions, skipped = _distribution_models(args, config, settings.methods)
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
    X, y = dataset.development()
    cv = ExpandingWindowSplit.from_config(config.split, group_column=GROUP_COLUMN)
    result = evaluate_events(distributions, X, y, cv, thresholds=settings.thresholds)
    print("\nprobability of sales above each threshold (millions of units):")
    print(result.summary().to_string(float_format="{:.4f}".format))
    print("\nmethod minus climatology, signed-rank tests of the fold Brier scores:")
    print(result.paired_tests().to_string(float_format="{:.4f}".format))
    for method, tails in result.tails.items():
        _print_tails(method, tails)
    directory = report_directory(args, config, source)
    if directory is not None:
        directory = Path(directory)
        metadata = report_metadata(config, dataset, source)
        if skipped:
            metadata["skipped_models"] = skipped
        figure = _reliability_figure(result, config, directory)
        if figure is not None:
            metadata["figure"] = RELIABILITY_FIGURE.as_posix()
        paths = write_event_report(result, directory, metadata)
        written = [*paths, figure] if figure is not None else list(paths)
        print("\nwrote " + ", ".join(str(path) for path in written))
    return 0


def add_events(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales events`` to the command line."""
    parser = commands.add_parser(
        "events",
        parents=[options],
        help="score the probability that a release exceeds given sales volumes on "
        "the cross-validation folds",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        help="predictive distributions (default: events.methods)",
    )
    parser.set_defaults(handler=_events)
