"""Command-line entry point.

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

``vgsales seeds`` refits the seeded models of ``stability.models`` with
``stability.n_seeds`` consecutive seeds, on the expanding-window folds and on
all development years, and reports the spread of their fold scores and
holdout forecasts across seeds.

``vgsales monotone`` cross-validates the boosting models of
``monotone.models`` with and without the monotone constraints of
``monotone.constraints`` on the same expanding-window folds, and checks the
prediction paths of ``monotone.column`` on the validation rows. It never
reads the holdout.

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

``vgsales series`` aggregates the tracked titles into monthly series by
segment and compares the configured series forecasters from rolling origins.
The GRU is skipped with a note when PyTorch is not installed.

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

``vgsales simulate`` reads no extract. It runs the Monte Carlo coverage
simulation of :mod:`vgsales.evaluation.simulation` with the ``simulation``
settings and the conformal settings of ``intervals``, and compares the
coverage of split, Mondrian, normalized and adaptive conformal intervals
with their finite-sample theory, on exchangeable data and under a shift of
the residual scale. Its report goes to ``--report-dir``, by default the
``simulation`` subdirectory of ``output.report_dir``, which keeps it out of
the index of the pipeline reports.

``vgsales explain`` fits the configured boosting models on all development
years and writes their TreeSHAP importance by input column. For the first
model it adds local explanations of single titles and, when matplotlib is
installed, dependence plots of the most important ordered columns, next to
the importance and summary figures of every model. The rows explained are
development rows. The holdout is read only with ``--holdout``, which adds
the permutation importance of the first model on the holdout and compares
its ranking with the SHAP ranking.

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

``vgsales tune`` searches the hyperparameters of one model with Optuna on the
same expanding-window folds and saves the best configuration to
``output.tuned_dir``. ``evaluate`` and ``train`` apply the saved parameters
with ``--tuned``; models without a tuned file keep their configured values.
Because the folds that select the parameters are the folds that
``evaluate`` scores, the cross-validation scores of a tuned model are
optimistically biased. The holdout score of ``train --tuned`` is not.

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

All other commands read the extract from ``data.raw_path`` unless ``--data`` or
``--synthetic`` is given, and write JSON and markdown reports to
``output.report_dir``. Every report, saved model and bundle records the
SHA-256 fingerprints of the extract and of the configuration, and the
Python and library versions of the run with their fingerprint
(:mod:`vgsales.provenance`). Scores computed on synthetic data describe the
generator, not the market; they are labelled as such and written only to an
explicit ``--report-dir``. For the same reason, parameters tuned on synthetic
data are saved only to an explicit ``--output-dir``.

When the ``tracking`` section enables MLflow, ``evaluate`` logs a parent run
with one nested run per model, ``tune`` and ``bundle`` log one run each, and
``train`` logs its run with the holdout scores and the fitted model, which it
registers as a new version of ``tracking.registered_model``. Every run is
tagged with the command and the data source, so that runs on synthetic data
can be filtered out, and with the fingerprints of the extract, the
configuration and the environment.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import math
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from vgsales import __version__
from vgsales.config import (
    BUNDLE_INTERVAL_METHODS,
    DECISION_METHODS,
    DEFAULT_CONFIG_PATH,
    Config,
    ExplainConfig,
    load_config,
)
from vgsales.data.grouping import title_key
from vgsales.data.loading import load_raw
from vgsales.data.platforms import platform_generation
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.dataset import (
    Dataset,
    SeriesData,
    load_dataset,
    prepare_dataset,
    prepare_series,
)
from vgsales.evaluation.ablation import (
    FULL,
    ablation_models,
    ablation_sets,
    ablation_table,
)
from vgsales.evaluation.adaptive import (
    AdaptiveConformalResult,
    adaptive_summary,
    adaptive_table,
    compare_adaptive,
    conformal_steps,
)
from vgsales.evaluation.backtest import (
    BACKTEST_COLUMNS,
    backtest_table,
    release_order,
)
from vgsales.evaluation.bootstrap import BootstrapComparison, paired_bootstrap
from vgsales.evaluation.censoring import miss_bounds_table
from vgsales.evaluation.combination import WeightRecorder, weight_matrix
from vgsales.evaluation.coverage import (
    FORECAST_BIN,
    MAX_FIGURE_METHODS,
    METHOD_COLUMN,
    coverage_by,
    coverage_by_forecast,
    coverage_homogeneity,
    coverage_table,
    plot_coverage_reliability,
)
from vgsales.evaluation.cv import compare_models, comparison_table
from vgsales.evaluation.decisions import (
    POINT,
    DecisionEvaluation,
    evaluate_decisions,
)
from vgsales.evaluation.event_cv import (
    MAX_RELIABILITY_METHODS,
    EventEvaluation,
    evaluate_events,
    plot_reliability_diagrams,
)
from vgsales.evaluation.interval_cv import (
    compare_intervals,
    distribution_pit_table,
    grid_pit_table,
    interval_comparison_table,
    pit_table,
    weighted_grid_table,
)
from vgsales.evaluation.metrics import PRIMARY_METRIC, regression_metrics
from vgsales.evaluation.model_set import (
    ModelConfidenceSet,
    interval_losses,
    model_confidence_set,
    point_losses,
)
from vgsales.evaluation.monotonicity import compare_monotone, monotone_table
from vgsales.evaluation.murphy import MAX_FIGURE_FORECASTS, plot_murphy_diagrams
from vgsales.evaluation.recency import HalfLifeSelection, select_half_life
from vgsales.evaluation.reconciliation import (
    reconcile,
    subset_backtests,
    subset_scores,
)
from vgsales.evaluation.report_index import collect_reports, write_index
from vgsales.evaluation.reports import (
    SIMULATION_SOURCE,
    SYNTHETIC,
    adaptive_pivot,
    coverage_pivot,
    diagnostic_sections,
    paired_tests,
    pit_summary,
    write_ablation_report,
    write_bundle_report,
    write_challenge_report,
    write_cv_report,
    write_decision_report,
    write_drift_report,
    write_event_report,
    write_holdout_report,
    write_interval_report,
    write_level_report,
    write_monotone_report,
    write_recency_report,
    write_reconciliation_report,
    write_series_report,
    write_shap_report,
    write_simulation_report,
    write_slate_report,
    write_stability_report,
    write_tuning_report,
)
from vgsales.evaluation.retransform import (
    compare_with_smearing,
    model_name,
    retransformation_table,
)
from vgsales.evaluation.rolling import (
    paired_origin_tests,
    rolling_origin_evaluation,
    rolling_origins,
)
from vgsales.evaluation.scale_links import (
    SCALE_LINK_METHODS,
    ScaleLinkComparison,
    compare_scale_links,
)
from vgsales.evaluation.simulation import ALL_ROWS, simulate_coverage
from vgsales.evaluation.slate import evaluate_slates
from vgsales.evaluation.stability import seed_sequence, stability_run, stability_table
from vgsales.evaluation.tails import TailEvaluation
from vgsales.explain.local import (
    LocalExplanation,
    explain_row,
    ordered_columns,
    plot_local_explanation,
    plot_shap_dependence,
    spread_rows,
)
from vgsales.explain.permutation import (
    PermutationResult,
    column_groups,
    compare_rankings,
    grouped_shap_importance,
    permutation_importance,
    rank_correlation,
)
from vgsales.explain.tree_shap import (
    ShapExplanation,
    explain_trees,
    importance_table,
    plot_shap_importance,
    plot_shap_summary,
)
from vgsales.features.prerelease import FRANCHISE_COLUMN, GROUP_COLUMN
from vgsales.models.forecasting import SeriesForecaster, make_forecaster
from vgsales.models.intervals import interval_dependency, make_interval_model
from vgsales.models.registry import (
    HALF_LIFE,
    SEEDED_FAMILIES,
    get_spec,
    is_available,
    make_model,
    missing_dependency,
    required_modules,
    supports_recency_weights,
)
from vgsales.models.target import (
    SmearedTargetRegressor,
    with_target_transform,
    wrap_target,
)
from vgsales.monitoring.report import (
    STATUSES,
    DriftReport,
    DriftSettings,
    drift_report,
)
from vgsales.provenance import (
    DATA,
    environment,
    environment_digest,
    file_digest,
    installed_versions,
    pin_violations,
    provenance,
    read_pins,
    short,
)
from vgsales.serving.bundle import ModelBundle, fit_bundle
from vgsales.serving.forecast_log import read_forecast_log
from vgsales.tracking import (
    Tracker,
    log_cv_result,
    log_holdout_scores,
    log_tuning_result,
    make_tracker,
    model_requirements,
)
from vgsales.tuning.search import TuningResult, quiet_optuna, tune
from vgsales.tuning.spaces import get_space
from vgsales.tuning.store import save_tuned, tuned_overrides, tuned_path

SUMMARY_METRICS = ("rmsle", "mae_log", "r2_log", "rmse", "mae")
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
MURPHY_FIGURE = Path("figures") / "murphy_diagrams.png"
RELIABILITY_FIGURE = Path("figures") / "event_reliability.png"
FIGURE_DIR = Path("figures")
SIMULATION_DIR = "simulation"
DRIFT_FAILURE = 3
LOCAL_TERMS = 8


def build_model(
    name: str, config: Config, tuned: Mapping[str, Any] | None = None
) -> BaseEstimator:
    """Build the unfitted model ``name``.

    Parameters in ``tuned`` replace the configured ones.
    """
    return make_model(name, config, **dict(tuned or {}))


def _tuned_params(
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
    tuned = _tuned_params(args, config, names)
    models = {name: build_model(name, config, tuned.get(name)) for name in names}
    return models, skipped, tuned


def _dataset(args: argparse.Namespace, config: Config) -> tuple[Dataset, str]:
    if args.synthetic is not None:
        raw = make_synthetic(SyntheticSpec(n_titles=args.synthetic), seed=config.seed)
        return prepare_dataset(raw, config), SYNTHETIC
    path = Path(args.data or config.data.raw_path)
    return load_dataset(config, path), str(path)


def _report_dir(args: argparse.Namespace, config: Config, source: str) -> Path | None:
    if args.report_dir is not None:
        return args.report_dir
    if source == SYNTHETIC:
        return None
    return Path(config.output.report_dir)


def _metadata(config: Config, dataset: Dataset, source: str) -> dict[str, Any]:
    return {
        "source": source,
        "version": __version__,
        "config": config.to_dict(),
        **provenance(dataset.fingerprint, config),
        "dataset": dataset.summary(),
    }


def _print_header(dataset: Dataset, source: str) -> None:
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


def _run_tags(command: str, source: str, model: str | None = None) -> dict[str, str]:
    tags = {"command": command, "source": source, "version": __version__}
    if model is not None:
        tags["model"] = model
    return tags


def _log_inputs(tracker: Tracker, config: Config, dataset: Dataset) -> None:
    tracker.log_params(config.to_dict())
    tracker.log_params(dataset.summary(), prefix="dataset")
    digests = provenance(dataset.fingerprint, config)["fingerprints"]
    tracker.set_tags(
        {f"{key}_sha256": digest for key, digest in digests.items() if digest}
    )


def _model_params(
    config: Config, name: str, tuned: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    return {**config.models.params_for(name), **dict(tuned or {})}


def _log_reports(tracker: Tracker, paths: Iterable[Path]) -> None:
    for path in paths:
        tracker.log_artifact(path, "reports")


def _print_run(run_id: str | None, config: Config) -> None:
    if run_id is not None:
        experiment = config.tracking.experiment
        print(f"\nMLflow run {run_id} in experiment {experiment}")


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


def _model_set(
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
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
    with tracker.run("evaluate", tags=_run_tags("evaluate", source)):
        run_id = tracker.run_id
        _log_inputs(tracker, config, dataset)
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
            tags = _run_tags("evaluate", source, label)
            with tracker.run(f"cv {label}", tags=tags, nested=True):
                params = _model_params(config, name, tuned.get(name))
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
        model_set = _model_set(point_losses(results, metric), X, metric, config)
        if model_set is not None:
            tracker.log_text(model_set.table.to_csv(), "model_set.csv")
        if not weights.empty:
            _print_weights(weights)
            tracker.log_text(weights.to_csv(index=False), "combination_weights.csv")
        directory = _report_dir(args, config, source)
        if directory is not None:
            metadata = _metadata(config, dataset, source)
            if skipped:
                metadata["skipped_models"] = skipped
            if tuned:
                metadata["tuned_params"] = tuned
            if run_id is not None:
                metadata["mlflow_run_id"] = run_id
            paths = write_cv_report(results, directory, metadata, weights, model_set)
            _log_reports(tracker, paths)
            print("\nwrote " + ", ".join(str(path) for path in paths))
    _print_run(run_id, config)
    return 0


def _holdout_scores(
    y_true: np.ndarray, y_pred: np.ndarray, censored: np.ndarray
) -> dict[str, dict[str, float]]:
    scores = {"all": regression_metrics(y_true, y_pred)}
    if (~censored).any():
        scores["uncensored"] = regression_metrics(y_true[~censored], y_pred[~censored])
    return scores


def _train(args: argparse.Namespace, config: Config) -> int:
    name = args.model or config.models.train
    tuned = _tuned_params(args, config, [name])
    model = wrap_target(build_model(name, config, tuned.get(name)), config.target)
    tracker = make_tracker(config.tracking)
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
    with tracker.run(f"train {name}", tags=_run_tags("train", source, name)):
        run_id = tracker.run_id
        _log_inputs(tracker, config, dataset)
        tracker.log_params(_model_params(config, name, tuned.get(name)), "model")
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
        metadata = _metadata(config, dataset, source)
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
        directory = _report_dir(args, config, source)
        if directory is not None:
            paths = write_holdout_report(name, scores, directory, metadata)
            _log_reports(tracker, paths)
            print("wrote " + ", ".join(str(path) for path in paths))
    _print_run(run_id, config)
    return 0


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
    tuned = _tuned_params(args, config, [champion, challenger])
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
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
    directory = _report_dir(args, config, source)
    if directory is not None:
        metadata = _metadata(config, dataset, source)
        if tuned:
            metadata["tuned_params"] = tuned
        paths = write_challenge_report(
            champion, challenger, comparisons, directory, metadata
        )
        print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


def _print_backtests(table: pd.DataFrame, heading: str) -> None:
    print(f"\n{heading}:")
    columns = table.loc[:, list(BACKTEST_COLUMNS)]
    print(columns.to_string(float_format="{:.3f}".format))


def _print_miss_bounds(table: pd.DataFrame, alpha: float, rows: str) -> None:
    print(
        f"\nbounds on the {rows} miss rate, recorded sales of censored releases "
        f"as lower bounds (nominal {alpha:g}):"
    )
    columns = ["n", "n_censored", "settled", "open", "recorded"]
    columns += ["miss_low", "miss_high", "limit_low", "limit_high", "p_value"]
    print(table.loc[:, columns].to_string(float_format="{:.3f}".format))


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
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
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
    directory = _report_dir(args, config, source)
    if directory is not None:
        metadata = {**_metadata(config, dataset, source), "bundle_path": str(saved)}
        paths = write_level_report(bundle.summary(), directory, metadata)
        print("wrote " + ", ".join(str(path) for path in paths))
    return 0


def _bundle(args: argparse.Namespace, config: Config) -> int:
    if args.update_level:
        return _update_level(args, config)
    if args.bundle is not None or args.gamma is not None:
        raise ValueError("--bundle and --gamma apply with --update-level")
    name = args.model or config.models.train
    tuned = _tuned_params(args, config, [name])
    tracker = make_tracker(config.tracking)
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
    with tracker.run(f"bundle {name}", tags=_run_tags("bundle", source, name)):
        run_id = tracker.run_id
        _log_inputs(tracker, config, dataset)
        tracker.log_params(_model_params(config, name, tuned.get(name)), "model")
        metadata = _metadata(config, dataset, source)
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
        _print_miss_bounds(bounds, bundle.alpha, "holdout")
        backtests = subset_backtests(
            y_test,
            predictions,
            censored,
            release_order(X_test),
            bundle.alpha,
            config.seed,
        )
        _print_backtests(backtests, "holdout backtests of the interval misses")

        saved = bundle.save(args.output or _default_bundle(config, name))
        tracker.log_artifact(saved, "bundle")
        print(f"\nsaved {saved}")
        directory = _report_dir(args, config, source)
        if directory is not None:
            metadata["bundle_path"] = str(saved)
            if run_id is not None:
                metadata["mlflow_run_id"] = run_id
            summary = bundle.summary()
            paths = write_bundle_report(
                summary, scores, by_year, directory, metadata, backtests, bounds
            )
            _log_reports(tracker, paths)
            print("wrote " + ", ".join(str(path) for path in paths))
    _print_run(run_id, config)
    return 0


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
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
    bundle, bundle_path = _drift_bundle(args, config)
    if bundle is None:
        if args.batch is not None:
            raise ValueError("--batch needs a bundle to compute the request features")
        print("no bundle: prediction drift is skipped (see `vgsales bundle`)")
    else:
        _check_bundle_data(bundle, dataset, source)
    X_ref, _ = dataset.development()
    if args.batch is not None:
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
    directory = _report_dir(args, config, source)
    if directory is not None:
        metadata = _metadata(config, dataset, source)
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


def _reconcile(args: argparse.Namespace, config: Config) -> int:
    log, n_invalid = read_forecast_log(args.log)
    dataset, source = _dataset(args, config)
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
        _print_miss_bounds(result.bounds(), result.alpha, "served")
        backtests = result.backtests(config.seed)
        if backtests is not None:
            _print_backtests(backtests, "backtests of the interval misses")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.rows.to_csv(args.output, index=False)
        print(f"\nsaved {args.output}")
    directory = _report_dir(args, config, source)
    if directory is not None:
        metadata = _metadata(config, dataset, source)
        metadata |= {"forecast_log": str(args.log), "n_invalid": n_invalid}
        metadata["fingerprints"]["forecast_log"] = file_digest(args.log)
        paths = write_reconciliation_report(result, directory, metadata, config.seed)
        print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


def _series_data(args: argparse.Namespace, config: Config) -> tuple[SeriesData, str]:
    if args.synthetic is not None:
        raw = make_synthetic(SyntheticSpec(n_titles=args.synthetic), seed=config.seed)
        return prepare_series(raw, config), SYNTHETIC
    path = Path(args.data or config.data.raw_path)
    series = prepare_series(load_raw(path), config, fingerprint=file_digest(path))
    return series, str(path)


def _forecasters(
    args: argparse.Namespace, config: Config
) -> tuple[dict[str, SeriesForecaster], list[str]]:
    series = config.series
    names = list(args.models or series.models)
    skipped = []
    if "gru" in names and importlib.util.find_spec("torch") is None:
        if args.models:
            raise ImportError('the GRU needs PyTorch: pip install "vgsales[dl]"')
        names.remove("gru")
        skipped.append("gru")
        print('skipped gru: PyTorch is not installed (pip install "vgsales[dl]")')
    forecasters = {}
    for name in names:
        params = series.params_for(name)
        if name == "gru":
            params.setdefault("random_state", config.seed)
        forecasters[name] = make_forecaster(name, series.horizon, **params)
    return forecasters, skipped


def _series(args: argparse.Namespace, config: Config) -> int:
    forecasters, skipped = _forecasters(args, config)
    data, source = _series_data(args, config)
    summary = data.summary()
    print(f"vgsales {__version__}; source: {source}")
    if source == SYNTHETIC:
        print("synthetic data: scores describe the generator, not the market")
    print(
        f"series: {summary['n_segments']} segments, {summary['first_month']} to "
        f"{summary['last_month']} ({summary['n_months']} months, "
        f"{summary['n_titles']} tracked titles)"
    )
    series = config.series
    origins = rolling_origins(
        data.sales.index,
        series.horizon,
        series.n_origins,
        series.origin_step,
        series.min_history,
    )
    result = rolling_origin_evaluation(
        data.sales, forecasters, origins, series.horizon, series.season
    )
    reference = series.reference if series.reference in forecasters else None
    reference = reference or next(iter(forecasters))
    print(
        f"\nrolling origins: {', '.join(o.strftime('%Y-%m') for o in origins)}; "
        f"horizon {series.horizon} months"
    )
    print(f"\nscores (skill against {reference}):")
    table = result.summary(reference).sort_values("rmsle")
    print(table.to_string(float_format="{:.4f}".format))
    if len(forecasters) > 1 and len(origins) > 1:
        paired = paired_origin_tests(result, reference)
        print(f"\npaired signed-rank tests of per-origin rmsle against {reference}:")
        columns = ["n_better", "n_origins", "median_diff", "p_value", "p_holm"]
        print(paired.loc[:, columns].to_string(float_format="{:.4f}".format))
    directory = _report_dir(args, config, source)
    if directory is not None:
        metadata = {
            "source": source,
            "version": __version__,
            "config": config.to_dict(),
            **provenance(data.fingerprint, config),
            "series": summary,
        }
        if skipped:
            metadata["skipped_models"] = skipped
        paths = write_series_report(result, directory, reference, metadata)
        print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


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
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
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
    model_set = _model_set(interval_losses(results), X, "interval_score_log", config)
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
    _print_backtests(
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
        print("\nquantile-weighted CRPS on the grid, by part of the distribution:")
        weighted = weighted_grid_table(results)
        print(weighted.T.to_string(float_format="{:.4f}".format))
    for heading, _, rows in diagnostic_sections(results):
        print(f"\n{heading.lower()} by fold:")
        print(rows.to_string(index=False, float_format="{:.3f}".format))
    links = None
    if link_models is not None:
        links = _scale_links(link_models, config, X, y, cv)
    adaptive = _adaptive_intervals(config, X, y)
    directory = _report_dir(args, config, source)
    if directory is not None:
        directory = Path(directory)
        metadata = _metadata(config, dataset, source)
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


def _slate(args: argparse.Namespace, config: Config) -> int:
    if config.target.transform != "log1p":
        raise ValueError("slate forecasts need target.transform: log1p")
    hint = interval_dependency("gaussian", config)
    if hint is not None:
        raise ImportError(f"the gaussian interval method is unavailable: {hint}")
    settings = config.slate
    estimator = make_interval_model("gaussian", config)
    point = make_model(config.intervals.point_model, config)
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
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
    directory = _report_dir(args, config, source)
    if directory is not None:
        metadata = _metadata(config, dataset, source)
        paths = write_slate_report(result, directory, metadata)
        print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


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
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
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
    directory = _report_dir(args, config, source)
    if directory is not None:
        directory = Path(directory)
        metadata = _metadata(config, dataset, source)
        if skipped:
            metadata["skipped_models"] = skipped
        figure = _murphy_figure(result, directory)
        if figure is not None:
            metadata["figure"] = MURPHY_FIGURE.as_posix()
        paths = write_decision_report(result, directory, metadata)
        written = [*paths, figure] if figure is not None else list(paths)
        print("\nwrote " + ", ".join(str(path) for path in written))
    return 0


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
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
    X, y = dataset.development()
    cv = ExpandingWindowSplit.from_config(config.split, group_column=GROUP_COLUMN)
    result = evaluate_events(distributions, X, y, cv, thresholds=settings.thresholds)
    print("\nprobability of sales above each threshold (millions of units):")
    print(result.summary().to_string(float_format="{:.4f}".format))
    print("\nmethod minus climatology, signed-rank tests of the fold Brier scores:")
    print(result.paired_tests().to_string(float_format="{:.4f}".format))
    for method, tails in result.tails.items():
        _print_tails(method, tails)
    directory = _report_dir(args, config, source)
    if directory is not None:
        directory = Path(directory)
        metadata = _metadata(config, dataset, source)
        if skipped:
            metadata["skipped_models"] = skipped
        figure = _reliability_figure(result, config, directory)
        if figure is not None:
            metadata["figure"] = RELIABILITY_FIGURE.as_posix()
        paths = write_event_report(result, directory, metadata)
        written = [*paths, figure] if figure is not None else list(paths)
        print("\nwrote " + ", ".join(str(path) for path in written))
    return 0


def _simulate(args: argparse.Namespace, config: Config) -> int:
    settings, intervals = config.simulation, config.intervals
    n_replications = args.n_replications or settings.n_replications
    print(f"vgsales {__version__}; coverage simulation, no extract is read")
    print(
        f"{n_replications} replications, alpha={intervals.alpha}, "
        f"calibration years: {intervals.calibration_years}, seed {config.seed}"
    )
    result = simulate_coverage(
        settings.design(),
        alpha=intervals.alpha,
        calibration_years=intervals.calibration_years,
        n_replications=n_replications,
        gammas=intervals.adaptive_gammas,
        min_group_size=intervals.min_group_size,
        scale_folds=intervals.scale_folds,
        scale_floor=intervals.scale_floor,
        scale_link=intervals.scale_link,
        n_levels=intervals.n_levels,
        seed=config.seed,
    )
    columns = ["coverage", "low", "high", "sd", "expected", "expected_sd", "width"]
    static = result.static_summary()
    overall = static.xs(ALL_ROWS, level="group").loc[:, columns]
    print("\ncoverage of all test rows (log scale widths):")
    print(overall.to_string(float_format="{:.4f}".format))
    print("\ncoverage by group:")
    groups = static.drop(index=ALL_ROWS, level="group")
    print(
        groups.loc[:, ["coverage", "expected", "pooled_share", "width"]].to_string(
            float_format="{:.4f}".format
        )
    )
    print("\nPIT shares of the conformal predictive distribution:")
    print(result.pit_summary().to_string(float_format="{:.4f}".format))
    columns = ["gamma", "coverage", "expected", "deviation", "bound"]
    columns += ["within_bound", "rms_deviation"]
    print("\nsplit and adaptive conformal intervals over the forecast years:")
    print(
        result.sequential_summary()
        .loc[:, columns]
        .to_string(float_format="{:.4f}".format)
    )
    directory = args.report_dir or Path(config.output.report_dir) / SIMULATION_DIR
    metadata = {
        "source": SIMULATION_SOURCE,
        "version": __version__,
        "config": config.to_dict(),
        **provenance(None, config),
    }
    paths = write_simulation_report(result, directory, metadata)
    print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


def _explain_models(
    args: argparse.Namespace, config: Config
) -> tuple[list[str], list[str]]:
    names = list(args.models or config.explain.models)
    for name in names:
        if get_spec(name).family != "boosting":
            raise ValueError(f"TreeSHAP explains boosting models only, got {name!r}")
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


def _local_rows(
    X: pd.DataFrame, explanation: ShapExplanation, settings: ExplainConfig
) -> tuple[list[Any], str]:
    if settings.titles:
        keys = title_key(pd.Series(list(settings.titles), dtype=object))
        present = set(X[GROUP_COLUMN].dropna())
        for title, key in zip(settings.titles, keys, strict=True):
            if key not in present:
                print(f"title {title!r} is not among the development rows")
        rows = list(X.index[X[GROUP_COLUMN].isin(set(keys.dropna()))])
        return rows, "the development rows of the titles in explain.titles"
    predictions = pd.Series(explanation.predictions(), index=explanation.values.index)
    rows = spread_rows(predictions, settings.n_local)
    return rows, (
        f"{len(rows)} explained development rows at evenly spaced ranks of the "
        "prediction, from highest to lowest"
    )


def _local_explanations(
    model: BaseEstimator,
    explanation: ShapExplanation,
    X: pd.DataFrame,
    config: Config,
) -> tuple[list[LocalExplanation], str]:
    rows, selection = _local_rows(X, explanation, config.explain)
    if not rows:
        return [], selection
    values = explain_trees(model, X.loc[rows], max_rows=None)
    local = [
        explain_row(values, X, row, top=LOCAL_TERMS, transform=config.target.transform)
        for row in rows
    ]
    return local, selection


def _slug(name: str) -> str:
    return re.sub(r"[^\w-]+", "_", name).strip("_")


def _shap_figures(
    explanations: Mapping[str, ShapExplanation],
    local: Sequence[LocalExplanation],
    settings: ExplainConfig,
    directory: Path,
) -> dict[str, Any]:
    if importlib.util.find_spec("matplotlib") is None:
        print('skipped the SHAP figures: pip install "vgsales[explain]"')
        return {}
    (directory / FIGURE_DIR).mkdir(parents=True, exist_ok=True)
    figures = {}
    for name, explanation in explanations.items():
        importance = FIGURE_DIR / f"shap_importance_{name}.png"
        summary = FIGURE_DIR / f"shap_summary_{name}.png"
        plot_shap_importance(
            explanation,
            top=settings.top,
            title=f"Global SHAP importance: {name}",
            path=directory / importance,
        )
        plot_shap_summary(
            explanation,
            top=settings.top,
            title=f"SHAP values by row: {name}",
            path=directory / summary,
        )
        figures[name] = {
            "importance": importance.as_posix(),
            "summary": summary.as_posix(),
        }
    out: dict[str, Any] = {"figures": figures}
    primary, explanation = next(iter(explanations.items()))
    dependence = {}
    for column in ordered_columns(explanation, settings.dependence):
        path = FIGURE_DIR / f"shap_dependence_{primary}_{_slug(column)}.png"
        colour = RELEASE_YEAR
        if column == RELEASE_YEAR or RELEASE_YEAR not in explanation.data.columns:
            colour = None
        plot_shap_dependence(
            explanation,
            column,
            color_by=colour,
            random_state=0,
            title=f"Dependence on {column}: {primary}",
            path=directory / path,
        )
        dependence[column] = path.as_posix()
    if dependence:
        out["dependence_figures"] = dependence
    local_paths = []
    for position, item in enumerate(local, start=1):
        path = FIGURE_DIR / f"shap_local_{primary}_{position}.png"
        plot_local_explanation(item, path=directory / path)
        local_paths.append(path.as_posix())
    if local_paths:
        out["local_figures"] = local_paths
    return out


def _figure_paths(figures: Mapping[str, Any]) -> list[str]:
    paths = [p for item in figures.get("figures", {}).values() for p in item.values()]
    paths += list(figures.get("dependence_figures", {}).values())
    paths += list(figures.get("local_figures", []))
    return paths


def _print_local(local: Sequence[LocalExplanation], name: str, selection: str) -> None:
    print(f"\nlocal explanations of {name} for {selection}:")
    for item in local:
        print(f"\n{item.label}: predicted {item.predicted_sales():.4f} million units")
        print(item.contributions.to_string(float_format="{:+.4f}".format))


def _holdout_permutation(
    model: BaseEstimator,
    explanation: ShapExplanation,
    dataset: Dataset,
    name: str,
    config: Config,
) -> PermutationResult:
    X_test, y_test = dataset.holdout()
    features = config.features
    configured = {*features.categorical, *features.high_cardinality, *features.numeric}
    result = permutation_importance(
        model,
        X_test,
        y_test,
        groups=column_groups([c for c in X_test.columns if c in configured]),
        n_repeats=config.explain.n_repeats,
        random_state=config.seed,
    )
    shap = grouped_shap_importance(explanation, result.groups)
    table = compare_rankings(result.importance()["importance"], shap)
    print(
        f"\npermutation importance of {name} on {len(X_test)} holdout rows "
        f"({result.metric} {result.baseline:.4f} before permutation, "
        f"{config.explain.n_repeats} repeats) and grouped SHAP importance:"
    )
    shown = table.copy()
    for column in ("permutation_rank", "shap_rank"):
        shown[column] = shown[column].map("{:g}".format)
    print(shown.to_string(float_format="{:.4f}".format))
    print(f"Spearman rank correlation: {rank_correlation(table):.3f}")
    return result


def _explain(args: argparse.Namespace, config: Config) -> int:
    names, skipped = _explain_models(args, config)
    if importlib.util.find_spec("shap") is None:
        raise ImportError(
            'SHAP values need the shap package: pip install "vgsales[explain]"'
        )
    tuned = _tuned_params(args, config, names)
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
    X, y = dataset.development()
    settings = config.explain
    models, explanations = {}, {}
    for name in names:
        model = with_target_transform(
            build_model(name, config, tuned.get(name)), config.target.transform
        )
        models[name] = model.fit(X, y)
        explanations[name] = explain_trees(
            model, X, max_rows=settings.max_rows, random_state=config.seed
        )
    primary = names[0]
    local, selection = _local_explanations(
        models[primary], explanations[primary], X, config
    )
    n_rows = len(explanations[primary].values)
    print(
        f"\nmean |SHAP value| by input column on {n_rows} of {len(X)} development "
        "rows (log(1 + sales) scale):"
    )
    print(importance_table(explanations).to_string(float_format="{:.4f}".format))
    if local:
        _print_local(local, primary, selection)
    permutation = None
    if args.holdout:
        permutation = _holdout_permutation(
            models[primary], explanations[primary], dataset, primary, config
        )
    directory = _report_dir(args, config, source)
    if directory is not None:
        directory = Path(directory)
        metadata = _metadata(config, dataset, source)
        metadata["explained_rows"] = {
            "n_rows": n_rows,
            "n_available": len(X),
            "seed": config.seed,
        }
        if skipped:
            metadata["skipped_models"] = skipped
        if tuned:
            metadata["tuned_params"] = tuned
        metadata["local_model"] = primary
        metadata["local_selection"] = selection
        figures = _shap_figures(explanations, local, settings, directory)
        metadata.update(figures)
        paths = write_shap_report(
            explanations,
            directory,
            metadata,
            top=settings.top,
            local=local,
            permutation=permutation,
        )
        written = [str(path) for path in paths]
        written += [str(directory / path) for path in _figure_paths(figures)]
        print("\nwrote " + ", ".join(written))
    return 0


def _ablation(args: argparse.Namespace, config: Config) -> int:
    settings = config.ablation
    name = args.model or settings.model or config.models.train
    tuned = _tuned_params(args, config, [name])
    sets = ablation_sets(settings.groups, settings.variants)
    models = ablation_models(name, config, sets, tuned.get(name))
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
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
    directory = _report_dir(args, config, source)
    if directory is not None:
        metadata = _metadata(config, dataset, source)
        if tuned:
            metadata["tuned_params"] = tuned
        paths = write_ablation_report(
            name, table, folds, settings.metric, directory, metadata
        )
        print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


def _stability_models(
    args: argparse.Namespace, config: Config
) -> tuple[list[str], list[str]]:
    names = list(args.models or config.stability.models)
    for name in names:
        if get_spec(name).family not in SEEDED_FAMILIES:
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
    tuned = _tuned_params(args, config, names)
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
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
    directory = _report_dir(args, config, source)
    if directory is not None:
        metadata = _metadata(config, dataset, source)
        if skipped:
            metadata["skipped_models"] = skipped
        if tuned:
            metadata["tuned_params"] = tuned
        paths = write_stability_report(runs, settings.metric, directory, metadata)
        print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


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
    tuned = _tuned_params(args, config, names)
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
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
    directory = _report_dir(args, config, source)
    if directory is not None:
        metadata = _metadata(config, dataset, source)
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
    tuned = _tuned_params(args, config, names)
    candidates = args.half_lives or config.recency.candidates
    tracker = make_tracker(config.tracking)
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
    with tracker.run("recency", tags=_run_tags("recency", source)):
        run_id = tracker.run_id
        _log_inputs(tracker, config, dataset)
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
        directory = _report_dir(args, config, source)
        if directory is not None:
            metadata = _metadata(config, dataset, source)
            if skipped:
                metadata["skipped_models"] = skipped
            if tuned:
                metadata["tuned_params"] = tuned
            if run_id is not None:
                metadata["mlflow_run_id"] = run_id
            paths = write_recency_report(selections, directory, metadata)
            _log_reports(tracker, paths)
            print("\nwrote " + ", ".join(str(path) for path in paths))
    _print_run(run_id, config)
    return 0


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
    dataset, source = _dataset(args, config)
    _print_header(dataset, source)
    with tracker.run(f"tune {name}", tags=_run_tags("tune", source, name)):
        run_id = tracker.run_id
        _log_inputs(tracker, config, dataset)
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
        report_dir = _report_dir(args, config, source)
        if report_dir is not None:
            metadata = _metadata(config, dataset, source)
            if run_id is not None:
                metadata["mlflow_run_id"] = run_id
            paths = write_tuning_report(result, report_dir, metadata)
            _log_reports(tracker, paths)
            print("wrote " + ", ".join(str(path) for path in paths))
    _print_run(run_id, config)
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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vgsales",
        description="Pre-release forecasting of video game unit sales.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="YAML configuration (default: configs/default.yaml)",
    )
    source = common.add_mutually_exclusive_group()
    source.add_argument(
        "--data", type=Path, help="CSV extract (default: data.raw_path)"
    )
    source.add_argument(
        "--synthetic",
        type=int,
        metavar="N_TITLES",
        help="use the synthetic generator with this many titles",
    )
    common.add_argument(
        "--report-dir",
        type=Path,
        help="directory for JSON and markdown reports (default: output.report_dir; "
        "synthetic runs write reports only when this is set)",
    )
    common.add_argument("-v", "--verbose", action="store_true", help="log progress")

    tuned_help = "apply tuned parameters from output.tuned_dir where they exist"
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser(
        "evaluate",
        parents=[common],
        help="compare models with expanding-window cross-validation",
    )
    evaluate.add_argument("--models", nargs="+", help="models to compare")
    evaluate.add_argument("--tuned", action="store_true", help=tuned_help)
    evaluate.add_argument(
        "--smearing",
        action="store_true",
        help="also score smeared forecasts of every model (default when "
        "target.retransform is smearing)",
    )
    evaluate.set_defaults(handler=_evaluate)

    train = commands.add_parser(
        "train",
        parents=[common],
        help="fit on the development years and score the holdout",
    )
    train.add_argument("--model", help="model to fit (default: models.train)")
    train.add_argument("--output", type=Path, help="path of the saved model")
    train.add_argument("--tuned", action="store_true", help=tuned_help)
    train.set_defaults(handler=_train)

    challenge = commands.add_parser(
        "challenge",
        parents=[common],
        help="compare a challenger with the champion on the holdout, with "
        "title-group bootstrap intervals",
    )
    challenge.add_argument(
        "--champion",
        help="served model (default: challenger.champion, else models.train)",
    )
    challenge.add_argument(
        "--challenger", help="candidate model (default: challenger.challenger)"
    )
    challenge.add_argument(
        "--n-resamples",
        type=int,
        help="bootstrap replicates (default: challenger.n_resamples)",
    )
    challenge.add_argument("--tuned", action="store_true", help=tuned_help)
    challenge.set_defaults(handler=_challenge)

    bundle = commands.add_parser(
        "bundle",
        parents=[common],
        help="fit and save the serving bundle with conformal intervals, scored "
        "on the holdout, or update the interval level of a saved bundle",
    )
    bundle.add_argument("--model", help="point model (default: models.train)")
    bundle.add_argument(
        "--interval-method",
        choices=BUNDLE_INTERVAL_METHODS,
        help="interval method of the bundle (default: intervals.bundle_method)",
    )
    bundle.add_argument(
        "--output",
        type=Path,
        help="path of the saved bundle (with --update-level: default the "
        "updated bundle's own path)",
    )
    bundle.add_argument("--tuned", action="store_true", help=tuned_help)
    bundle.add_argument(
        "--update-level",
        action="store_true",
        help="instead of fitting, update the working level of a saved bundle "
        "from the uncensored releases after its fitting years and latest update",
    )
    bundle.add_argument(
        "--bundle",
        type=Path,
        help="bundle to update (default: the bundle of --model or models.train "
        "in output.model_dir)",
    )
    bundle.add_argument(
        "--gamma",
        type=float,
        help="step size of the update (default: intervals.bundle_gamma)",
    )
    bundle.set_defaults(handler=_bundle)

    serve = commands.add_parser("serve", help="serve a model bundle over HTTP")
    serve.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="YAML configuration (default: configs/default.yaml)",
    )
    serve.add_argument(
        "--bundle",
        type=Path,
        help="bundle to serve (default: the bundle of models.train in "
        "output.model_dir)",
    )
    serve.add_argument(
        "--host", default="127.0.0.1", help="interface (default: %(default)s)"
    )
    serve.add_argument(
        "--port", type=int, default=8000, help="port (default: %(default)s)"
    )
    serve.add_argument(
        "--forecast-log",
        type=Path,
        metavar="PATH",
        help="append every forecast to this JSON lines file (default: no log)",
    )
    serve.add_argument("-v", "--verbose", action="store_true", help="log requests")
    serve.set_defaults(handler=_serve)

    drift = commands.add_parser(
        "drift",
        parents=[common],
        help="compare the inputs and predictions of a batch with the development years",
    )
    drift.add_argument(
        "--bundle",
        type=Path,
        help="serving bundle for the predictions and the request features "
        "(default: the bundle of models.train in output.model_dir, if present)",
    )
    drift.add_argument(
        "--batch",
        type=Path,
        help="CSV of request rows to compare (default: the holdout years)",
    )
    drift.add_argument(
        "--fail-on",
        choices=STATUSES[1:],
        help=f"exit with status {DRIFT_FAILURE} when a column reaches this level",
    )
    drift.set_defaults(handler=_drift)

    outcomes = commands.add_parser(
        "reconcile",
        parents=[common],
        help="score the forecasts of a service log with the sales of a later extract",
    )
    outcomes.add_argument(
        "--log",
        type=Path,
        required=True,
        help="forecast log written by `vgsales serve --forecast-log`",
    )
    outcomes.add_argument(
        "--include-late",
        action="store_true",
        help="also score forecasts made after the release date",
    )
    outcomes.add_argument(
        "--output",
        type=Path,
        help="CSV of every logged forecast with its status and outcome",
    )
    outcomes.set_defaults(handler=_reconcile)

    series = commands.add_parser(
        "series",
        parents=[common],
        help="compare monthly series forecasters from rolling origins",
    )
    series.add_argument(
        "--models", nargs="+", help="forecasters to compare (default: series.models)"
    )
    series.set_defaults(handler=_series)

    intervals = commands.add_parser(
        "intervals",
        parents=[common],
        help="compare prediction interval methods with expanding-window "
        "cross-validation",
    )
    intervals.add_argument(
        "--methods", nargs="+", help="interval methods (default: intervals.methods)"
    )
    intervals.add_argument(
        "--scale-links",
        action="store_true",
        help="also compare the identity and log links of the scale model of the "
        "normalized and conformal_distribution methods",
    )
    intervals.set_defaults(handler=_intervals)

    slate = commands.add_parser(
        "slate",
        parents=[common],
        help="forecast the total sales of each validation year with and without "
        "a shared year effect",
    )
    slate.add_argument(
        "--n-draws",
        type=int,
        help="Monte Carlo draws of each total (default: slate.n_draws)",
    )
    slate.set_defaults(handler=_slate)

    decisions = commands.add_parser(
        "decisions",
        parents=[common],
        help="score production quantities at the critical fractile by their "
        "newsvendor cost on the cross-validation folds",
    )
    decisions.add_argument(
        "--methods",
        nargs="+",
        help="predictive distributions (default: decisions.methods)",
    )
    decisions.set_defaults(handler=_decisions)

    events = commands.add_parser(
        "events",
        parents=[common],
        help="score the probability that a release exceeds given sales volumes on "
        "the cross-validation folds",
    )
    events.add_argument(
        "--methods",
        nargs="+",
        help="predictive distributions (default: events.methods)",
    )
    events.set_defaults(handler=_events)

    simulate = commands.add_parser(
        "simulate",
        help="simulate the coverage of the conformal methods on data with a "
        "known generating process",
    )
    simulate.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="YAML configuration (default: configs/default.yaml)",
    )
    simulate.add_argument(
        "--n-replications",
        type=int,
        help="replications (default: simulation.n_replications)",
    )
    simulate.add_argument(
        "--report-dir",
        type=Path,
        help="directory of the report (default: the simulation subdirectory of "
        "output.report_dir)",
    )
    simulate.add_argument("-v", "--verbose", action="store_true", help="log progress")
    simulate.set_defaults(handler=_simulate)

    explain = commands.add_parser(
        "explain",
        parents=[common],
        help="fit the boosting models on the development years and write "
        "their TreeSHAP importance",
    )
    explain.add_argument(
        "--models", nargs="+", help="boosting models (default: explain.models)"
    )
    explain.add_argument("--tuned", action="store_true", help=tuned_help)
    explain.add_argument(
        "--holdout",
        action="store_true",
        help="also compute permutation importance on the holdout",
    )
    explain.set_defaults(handler=_explain)

    recency = commands.add_parser(
        "recency",
        parents=[common],
        help="select the half-life of recency weights on the cross-validation folds",
    )
    recency.add_argument(
        "--models", nargs="+", help="models to weight (default: recency.models)"
    )
    recency.add_argument(
        "--half-lives",
        nargs="+",
        type=float,
        metavar="YEARS",
        help="candidate half-lives (default: recency.candidates)",
    )
    recency.add_argument("--tuned", action="store_true", help=tuned_help)
    recency.set_defaults(handler=_recency)

    ablation = commands.add_parser(
        "ablation",
        parents=[common],
        help="cross-validate a model without each feature group",
    )
    ablation.add_argument(
        "--model", help="model to ablate (default: ablation.model, else models.train)"
    )
    ablation.add_argument("--tuned", action="store_true", help=tuned_help)
    ablation.set_defaults(handler=_ablation)

    seeds = commands.add_parser(
        "seeds",
        parents=[common],
        help="measure the spread of scores and forecasts across random seeds",
    )
    seeds.add_argument(
        "--models", nargs="+", help="seeded models (default: stability.models)"
    )
    seeds.add_argument(
        "--n-seeds",
        type=int,
        help="number of seeds from the global seed (default: stability.n_seeds)",
    )
    seeds.add_argument("--tuned", action="store_true", help=tuned_help)
    seeds.set_defaults(handler=_seeds)

    monotone = commands.add_parser(
        "monotone",
        parents=[common],
        help="compare boosting models with and without monotone constraints",
    )
    monotone.add_argument(
        "--models", nargs="+", help="boosting models (default: monotone.models)"
    )
    monotone.add_argument("--tuned", action="store_true", help=tuned_help)
    monotone.set_defaults(handler=_monotone)

    index = commands.add_parser(
        "index", help="write an index of the reports in the report directory"
    )
    index.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="YAML configuration (default: configs/default.yaml)",
    )
    index.add_argument(
        "--report-dir",
        type=Path,
        help="directory of the reports (default: output.report_dir)",
    )
    index.add_argument("-v", "--verbose", action="store_true", help="log progress")
    index.set_defaults(handler=_index)

    versions = commands.add_parser(
        "environment", help="print the recorded library versions and check pins"
    )
    versions.add_argument(
        "--constraints",
        type=Path,
        metavar="FILE",
        help="constraints file with name==version entries; exit with status 1 "
        "when an installed version departs from its pin or has none",
    )
    versions.add_argument("-v", "--verbose", action="store_true", help="log progress")
    versions.set_defaults(handler=_environment, config=None)

    search = commands.add_parser(
        "tune",
        parents=[common],
        help="search hyperparameters with Optuna on the cross-validation folds",
    )
    search.add_argument("--model", required=True, help="model to tune")
    search.add_argument(
        "--n-trials", type=int, help="number of trials (default: tuning.n_trials)"
    )
    search.add_argument(
        "--timeout", type=float, help="time budget in seconds (default: tuning.timeout)"
    )
    search.add_argument(
        "--output-dir",
        type=Path,
        help="directory of the tuned parameters (default: output.tuned_dir; "
        "synthetic runs save parameters only when this is set)",
    )
    search.set_defaults(handler=_tune)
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


if __name__ == "__main__":
    sys.exit(main())
