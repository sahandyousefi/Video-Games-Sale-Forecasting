"""JSON and markdown reports of cross-validation, holdout and series scores.

Every report carries the metadata needed to reproduce it: the package
version, the data source, the configuration, the SHA-256 fingerprints of the
extract and of the configuration, the Python and library versions of the run
with their fingerprint (:mod:`vgsales.provenance`) and the sizes and year
ranges of the development and holdout sets. JSON files hold all metrics at full
precision, with undefined values (for example the spread of a single fold)
written as ``null``. Markdown files hold the tables meant for reading. When
two or more models are compared on two or more folds, the cross-validation
report adds paired Wilcoxon signed-rank tests of the per-fold primary metric
against the best model (:mod:`vgsales.evaluation.significance`). The series
report holds the rolling-origin scores of the monthly forecasters
(:mod:`vgsales.evaluation.rolling`). The tuning report holds the best
configuration of a hyperparameter search, its per-fold scores and the trial
table (:mod:`vgsales.tuning.search`). The recency report holds the
cross-validated scores of each candidate half-life of the recency weights and
the selected half-life of each model (:mod:`vgsales.evaluation.recency`). The
interval report holds the
cross-validated interval scores of each method, their coverage by release
year, by genre and by console generation (:mod:`vgsales.evaluation.interval_cv`,
:mod:`vgsales.evaluation.coverage`), the per-fold diagnostics of the
weighted and normalized conformal intervals, the Kupiec and Christoffersen
backtests of the out-of-fold misses (:mod:`vgsales.evaluation.backtest`), and
the year-by-year coverage of adaptive and split conformal intervals
(:mod:`vgsales.evaluation.adaptive`).
The SHAP report holds the global TreeSHAP
importance of the boosting models fitted on the development years
(:mod:`vgsales.explain.tree_shap`), with dependence plots and local
explanations of single rows (:mod:`vgsales.explain.local`) and, when
requested, permutation importance on the holdout
(:mod:`vgsales.explain.permutation`). The bundle report holds the calibration
of a serving bundle and its point and interval scores on the holdout, with
backtests of its interval misses (:mod:`vgsales.serving.bundle`). The drift
report compares the inputs and predictions of a batch with a reference window
(:mod:`vgsales.monitoring.report`).
The challenge report holds the holdout scores of a champion and a challenger
with title-group bootstrap intervals of their differences
(:mod:`vgsales.evaluation.bootstrap`). The ablation report holds the
cross-validated effect of removing each feature group from a model
(:mod:`vgsales.evaluation.ablation`). The seed stability report holds the
spread of fold scores and holdout forecasts of the seeded models across
seeds (:mod:`vgsales.evaluation.stability`). The monotone report compares
constrained and unconstrained fits of the boosting models on the folds,
with the monotonicity of their prediction paths
(:mod:`vgsales.evaluation.monotonicity`). The slate report holds the
forecasts of the total sales of each validation year with and without a
shared year effect, and their scores (:mod:`vgsales.evaluation.slate`). The
simulation report holds the Monte Carlo coverage of the conformal methods on
simulated data next to its finite-sample expectation
(:mod:`vgsales.evaluation.simulation`). The decision report holds the
realized newsvendor costs of production quantities set from the predictive
distributions and from the point forecast, with the Murphy diagrams of the
quantity rules (:mod:`vgsales.evaluation.decisions`,
:mod:`vgsales.evaluation.murphy`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd

from vgsales.config import IDENTITY_LINK, LOG_LINK
from vgsales.evaluation.adaptive import (
    SPLIT_METHOD,
    AdaptiveConformalResult,
    adaptive_summary,
    adaptive_table,
)
from vgsales.evaluation.bootstrap import (
    CHALLENGER,
    CHAMPION,
    BootstrapComparison,
)
from vgsales.evaluation.combination import weight_matrix
from vgsales.evaluation.coverage import (
    FORECAST_BIN,
    METHOD_COLUMN,
    coverage_homogeneity,
)
from vgsales.evaluation.cv import FOLD_KEYS, CVResult, comparison_table
from vgsales.evaluation.decisions import POINT_RULES, DecisionEvaluation
from vgsales.evaluation.event_cv import CLIMATOLOGY, EventEvaluation
from vgsales.evaluation.interval_cv import (
    IntervalCVResult,
    distribution_pit_table,
    grid_pit_table,
    interval_comparison_table,
    pit_table,
    weighted_grid_table,
)
from vgsales.evaluation.metrics import GREATER_IS_BETTER, PRIMARY_METRIC
from vgsales.evaluation.model_set import ModelConfidenceSet
from vgsales.evaluation.monotonicity import (
    UNCONSTRAINED,
    MonotoneComparison,
    monotone_table,
)
from vgsales.evaluation.reconciliation import (
    ABSENT,
    AMBIGUOUS,
    IN_SAMPLE,
    LATE,
    SCORED,
    SUPERSEDED,
    UNTRACKED,
    Reconciliation,
)
from vgsales.evaluation.retransform import has_smearing, retransformation_table
from vgsales.evaluation.rolling import RollingResult, paired_origin_tests
from vgsales.evaluation.scale_links import ScaleLinkComparison
from vgsales.evaluation.significance import paired_comparison
from vgsales.evaluation.simulation import (
    ALL_ROWS,
    EXCHANGEABLE,
    SCALE_SHIFT,
    CoverageSimulation,
)
from vgsales.evaluation.slate import SLATE_METHODS, SlateEvaluation
from vgsales.evaluation.stability import StabilityRun, stability_table
from vgsales.evaluation.tails import CONSTANT, TailEvaluation
from vgsales.explain.permutation import (
    compare_rankings,
    grouped_shap_importance,
    rank_correlation,
)
from vgsales.explain.tree_shap import importance_table
from vgsales.models.intervals import METHOD_SUMMARIES, SCALE_MODEL_METHODS
from vgsales.models.quantile_average import WEIGHT_PREFIX
from vgsales.models.tail import EXPONENTIAL, PARETO
from vgsales.monitoring.report import PREDICTION, DriftReport
from vgsales.provenance import CONFIG, DATA, ENVIRONMENT, SHORT_LENGTH, short

if TYPE_CHECKING:
    from vgsales.evaluation.recency import HalfLifeSelection
    from vgsales.explain.local import LocalExplanation
    from vgsales.explain.permutation import PermutationResult
    from vgsales.explain.tree_shap import ShapExplanation
    from vgsales.tuning.search import TuningResult

CV_JSON = "cv_metrics.json"
CV_MARKDOWN = "cv_comparison.md"
SERIES_JSON = "series_metrics.json"
SERIES_MARKDOWN = "series_comparison.md"
INTERVALS_JSON = "interval_metrics.json"
INTERVALS_MARKDOWN = "interval_comparison.md"
SHAP_JSON = "shap_importance.json"
SHAP_MARKDOWN = "shap_importance.md"
DRIFT_JSON = "drift_report.json"
DRIFT_MARKDOWN = "drift_report.md"
RECONCILIATION_JSON = "reconciliation.json"
RECONCILIATION_MARKDOWN = "reconciliation.md"
RECENCY_JSON = "recency_selection.json"
RECENCY_MARKDOWN = "recency_selection.md"
MONOTONE_JSON = "monotone_comparison.json"
MONOTONE_MARKDOWN = "monotone_comparison.md"
TOP_TRIALS = 10
SYNTHETIC = "synthetic"

_POOLED_COLUMNS = ("rmsle", "mae_log", "r2_log", "rmse", "mae")
_LABELS = {
    "rmsle": "RMSLE",
    "mae_log": "MAE log",
    "medae_log": "MedAE log",
    "r2_log": "R^2 log",
    "rmse": "RMSE",
    "mae": "MAE",
    "medae": "MedAE",
    "r2": "R^2",
    "mase": "MASE",
    "skill": "Skill",
    "interval_score_log": "Interval score log",
}


def to_jsonable(value: Any) -> Any:
    """Convert numpy, pandas and non-finite values to strict JSON types."""
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [to_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path | pd.Timestamp):
        return str(value)
    return value


def markdown_table(
    frame: pd.DataFrame, float_format: str = "{:.4f}", index: bool = True
) -> str:
    """Render a frame as a GitHub-flavoured markdown table.

    Parameters
    ----------
    frame : pandas.DataFrame
        Table to render.
    float_format : str, default "{:.4f}"
        Format applied to float cells; missing values are rendered as ``n/a``.
    index : bool, default True
        Include the index as the first column.

    Returns
    -------
    str
        Markdown table without a trailing newline.
    """
    table = frame.reset_index() if index else frame

    def cell(value: Any) -> str:
        if isinstance(value, float | np.floating):
            return "n/a" if np.isnan(value) else float_format.format(value)
        return str(value).replace("|", "\\|")

    header = [str(column) for column in table.columns]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for row in table.itertuples(index=False):
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fingerprint_line(metadata: Mapping[str, Any]) -> str | None:
    """Return the report line with the short data and configuration digests.

    Returns
    -------
    str or None
        Markdown list item with the first :data:`vgsales.provenance.SHORT_LENGTH`
        digits of the data and configuration digests, and of the environment,
        batch and forecast log digests when present; None when ``metadata``
        holds no fingerprints.
    """
    digests = metadata.get("fingerprints")
    if not digests:
        return None
    parts = [
        f"data `{short(digests.get(DATA))}`",
        f"configuration `{short(digests.get(CONFIG))}`",
    ]
    if digests.get(ENVIRONMENT):
        parts.append(f"environment `{short(digests[ENVIRONMENT])}`")
    for key, label in (("batch", "batch"), ("forecast_log", "forecast log")):
        if digests.get(key):
            parts.append(f"{label} `{short(digests[key])}`")
    return f"- Fingerprints (SHA-256, first {SHORT_LENGTH} digits): " + ", ".join(parts)


def environment_line(metadata: Mapping[str, Any]) -> str | None:
    """Return the report line with the Python and library versions of the run.

    Returns
    -------
    str or None
        Markdown list item, or None when ``metadata`` holds no environment.
    """
    record = metadata.get(ENVIRONMENT)
    if not record:
        return None
    line = (
        f"- Environment: Python {record.get('python', 'unknown')} on "
        f"{record.get('platform', 'unknown')}"
    )
    libraries = record.get("libraries") or {}
    if libraries:
        line += "; " + ", ".join(f"{name} {v}" for name, v in libraries.items())
    return line


def _header_lines(metadata: Mapping[str, Any]) -> list[str]:
    source = metadata.get("source", "unknown")
    lines = [f"- Source: {source}"]
    if source == SYNTHETIC:
        lines.append(
            "- The data are synthetic. Scores describe the generator and carry "
            "no information about the market."
        )
    lines.append(
        f"- Package version {metadata.get('version', 'unknown')}, "
        f"generated {metadata.get('created', _now())}"
    )
    for line in (fingerprint_line(metadata), environment_line(metadata)):
        if line:
            lines.append(line)
    return lines


def _source_lines(metadata: Mapping[str, Any], scores: bool = True) -> list[str]:
    lines = _header_lines(metadata)
    dataset = metadata.get("dataset")
    if dataset:
        dev, test = dataset["development"], dataset["holdout"]
        lines.append(
            f"- Development: {dev['n_rows']} rows released "
            f"{dev['first_year']} to {dev['last_year']}; holdout: "
            f"{test['n_rows']} rows released {test['first_year']} to "
            f"{test['last_year']}, of which {test['n_censored']} right-censored"
        )
    skipped = metadata.get("skipped_models")
    if skipped:
        lines.append(
            "- Configured but not evaluated (optional library not installed): "
            + ", ".join(skipped)
        )
    transform = metadata.get("config", {}).get("target", {}).get("transform")
    if transform and scores:
        lines.append(
            f"- Models are fitted on the {transform} scale of total sales; all "
            "metrics score back-transformed predictions in millions of units"
        )
    elif transform:
        lines.append(f"- Models are fitted on the {transform} scale of total sales")
    return lines


def _year_range(start: pd.Series, end: pd.Series) -> list[str]:
    return [str(a) if a == b else f"{a}-{b}" for a, b in zip(start, end, strict=True)]


def _fold_table(folds: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fold": folds["fold"],
            "training years": _year_range(folds["train_start"], folds["train_end"]),
            "validation years": _year_range(folds["val_start"], folds["val_end"]),
            "n_train": folds["n_train"],
            "n_val": folds["n_val"],
            "n_purged": folds["n_purged"],
        }
    )


def _score_table(results: Mapping[str, CVResult]) -> pd.DataFrame:
    table = comparison_table(dict(results))
    out = pd.DataFrame(index=table.index)
    mean, std = table[f"{PRIMARY_METRIC}_mean"], table[f"{PRIMARY_METRIC}_std"]
    label = _LABELS[PRIMARY_METRIC]
    out[f"{label} mean (sd)"] = [
        f"{m:.4f} (n/a)" if np.isnan(s) else f"{m:.4f} ({s:.4f})"
        for m, s in zip(mean, std, strict=True)
    ]
    for metric in _POOLED_COLUMNS:
        column = f"{metric}_pooled"
        if column in table.columns:
            out[f"{_LABELS[metric]} pooled"] = table[column]
    return out


def paired_tests(results: Mapping[str, CVResult]) -> pd.DataFrame | None:
    """Paired tests of the primary metric against the best model.

    Returns
    -------
    pandas.DataFrame or None
        Output of :func:`vgsales.evaluation.significance.paired_comparison`,
        or None when fewer than two models or two folds are available.
    """
    if len(results) < 2:
        return None
    first = next(iter(results.values()))
    if len(first.per_fold) < 2 or PRIMARY_METRIC not in first.metrics:
        return None
    return paired_comparison(results, PRIMARY_METRIC)


def _paired_section(table: pd.DataFrame) -> list[str]:
    label = _LABELS[PRIMARY_METRIC]
    reference = table["reference"].iloc[0]
    n_folds = int(table["n_folds"].iloc[0])
    out = pd.DataFrame(index=table.index)
    out["folds better"] = [
        f"{better}/{n}"
        for better, n in zip(table["n_better"], table["n_folds"], strict=True)
    ]
    out["median difference"] = table["median_diff"]
    out["W+"] = [f"{w:g}" for w in table["statistic"]]
    out["p"] = table["p_value"]
    out["p (Holm)"] = table["p_holm"]
    text = (
        f"The {label} of each fold is paired with that of {reference}, the "
        f"model with the best pooled {label}. Folds better counts the "
        f"validation years on which a model scores better than {reference}; "
        "the median difference is taken over folds, model minus reference. "
        "p is the two-sided Wilcoxon signed-rank p-value and p (Holm) adjusts "
        f"it for the {len(table)} comparisons. With {n_folds} folds the "
        f"smallest attainable p-value is {2.0 ** (1 - n_folds):.4f}. The folds "
        "share training years, so the p-values describe how consistently the "
        "ranking holds across validation years rather than the significance "
        "of a difference in generalization error."
    )
    return ["## Paired comparison", text, markdown_table(out)]


_LOSS_NAMES: Final = {
    "rmsle": "squared log error",
    "mae_log": "absolute log error",
    "rmse": "squared error",
    "mae": "absolute error",
    "interval_score_log": "interval score on the log scale",
}


def _model_set_section(result: ModelConfidenceSet, subject: str) -> list[str]:
    """Section on a model confidence set; ``subject`` names what is compared."""
    table = result.table
    squared = result.metric in ("rmsle", "rmse")
    label = _LABELS.get(result.metric, result.metric)
    pooled = np.sqrt(table["mean_loss"]) if squared else table["mean_loss"]
    last = table["step"] == len(table)
    out = pd.DataFrame(index=table.index.rename(subject.removesuffix("s")))
    out[f"{label} pooled"] = pooled
    out["step"] = [
        "last" if is_last else str(step)
        for step, is_last in zip(table["step"], last, strict=True)
    ]
    out["t"] = table["statistic"]
    out["p (step)"] = table["step_p_value"]
    out["p (set)"] = table["p_value"]
    out["in set"] = ["yes" if member else "no" for member in table["in_set"]]
    level = f"{1.0 - result.alpha:.0%}"
    loss = _LOSS_NAMES.get(result.metric, result.metric)
    text = (
        f"The model confidence set (Hansen et al., 2011) holds the {subject} "
        "that the data do not separate from the best one: it contains the best "
        f"with {level} confidence. The loss of a release is the {loss}. "
        "Each step tests whether the remaining entries have equal expected "
        "loss and removes the one with the largest standardized mean loss "
        "relative to their average (t). The steps run to the last entry; p "
        "(step) is the p-value of the test at which an entry is removed and p "
        "(set) the largest p-value up to that step, so an entry belongs to the "
        f"set when p (set) is at least {result.alpha:g}. The p-values come "
        f"from {result.n_resamples} bootstrap replicates of the "
        f"{result.n_groups} title groups of the {result.n_rows} out-of-fold "
        "rows. They describe the sampling of titles within the validation "
        "years, not changes of the ranking from year to year."
    )
    return [
        "## Model confidence set",
        text,
        f"{level} set: {', '.join(result.members)}.",
        markdown_table(out),
    ]


def model_set_record(result: ModelConfidenceSet) -> dict[str, Any]:
    """Collect a model confidence set in a JSON-ready dict."""
    record = {
        "metric": result.metric,
        "alpha": result.alpha,
        "n_rows": result.n_rows,
        "n_groups": result.n_groups,
        "n_resamples": result.n_resamples,
        "members": list(result.members),
        "table": result.table.to_dict(orient="index"),
    }
    return to_jsonable(record)


def cv_markdown(
    results: Mapping[str, CVResult],
    metadata: Mapping[str, Any] | None = None,
    weights: pd.DataFrame | None = None,
    model_set: ModelConfidenceSet | None = None,
) -> str:
    """Render the cross-validation comparison as a markdown document.

    Parameters
    ----------
    results : mapping of str to CVResult
        Results keyed by model name, all computed on the same folds.
    metadata : mapping, optional
        Keys ``source``, ``version``, ``created``, ``config`` and
        ``dataset`` as written by the command line.
    weights : pandas.DataFrame, optional
        Weights of the stacked combinations by fold, from
        :meth:`vgsales.evaluation.combination.WeightRecorder.table`.
    model_set : ModelConfidenceSet, optional
        Model confidence set of the pooled out-of-fold forecasts.

    Returns
    -------
    str
        Markdown document.
    """
    if not results:
        raise ValueError("results must not be empty")
    metadata = metadata or {}
    first = next(iter(results.values()))
    better = ", ".join(_LABELS[m] for m in sorted(GREATER_IS_BETTER))
    sections = [
        "# Cross-validation comparison",
        "\n".join(_source_lines(metadata)),
        "## Folds",
        "Expanding window over release years. Training rows whose title has "
        "rows in the validation block are purged.",
        markdown_table(_fold_table(first.per_fold), index=False),
        "## Scores",
        f"{_LABELS[PRIMARY_METRIC]} is given as the mean and sample standard "
        "deviation across folds. Pooled columns are computed once on the "
        "out-of-fold predictions of all folds. Models are sorted by pooled "
        f"{_LABELS[PRIMARY_METRIC]}. Lower is better except for {better}.",
        markdown_table(_score_table(results)),
    ]
    paired = paired_tests(results)
    if paired is not None:
        sections += _paired_section(paired)
    if model_set is not None:
        sections += _model_set_section(model_set, "models")
    if has_smearing(results):
        sections += _retransformation_section(results)
    if weights is not None and not weights.empty:
        sections += _weight_section(weights)
    return "\n\n".join(sections) + "\n"


def _weight_section(weights: pd.DataFrame) -> list[str]:
    sections = [
        "## Stacked combination weights",
        "In every fold the weights are fitted on out-of-fold forecasts of the "
        "inner years, the latest years of the training window, and the "
        "components are then refitted on the whole window. The rmse columns "
        "give the RMSE on the log scale over the inner rows. The combination "
        "is fitted on these rows, so its inner RMSE is optimistic; its "
        "accuracy is the fold score above. Missing inner scores mean that the "
        "window was too short for the inner folds and equal weights were used.",
    ]
    for model in dict.fromkeys(weights["model"]):
        sections += [f"### {model}", markdown_table(weight_matrix(weights, model))]
    return sections


def _retransformation_section(results: Mapping[str, CVResult]) -> list[str]:
    table = retransformation_table(results)
    out = pd.DataFrame(index=table.index.rename("model"))
    out["RMSLE pooled"] = table["rmsle_pooled"]
    out["RMSE pooled"] = table["rmse_pooled"]
    out["Mean error"] = table["mean_error"]
    out["Forecast / observed units"] = table["total_ratio"]
    out["Smearing factor (fold mean)"] = table["smearing_factor_mean"]
    return [
        "## Retransformation",
        "Rows marked +smearing multiply 1 + y by the smearing factor of Duan "
        "(1983), estimated in each fold from out-of-sample residuals of the "
        "latest training years; the other rows use exp(z) - 1. Both come from "
        "the same fitted models. Mean error and the ratio of forecast to "
        "observed units are computed on the pooled out-of-fold predictions, "
        "in millions of units.",
        markdown_table(out),
    ]


def cv_record(
    results: Mapping[str, CVResult],
    metadata: Mapping[str, Any] | None = None,
    weights: pd.DataFrame | None = None,
    model_set: ModelConfidenceSet | None = None,
) -> dict[str, Any]:
    """Collect metadata, per-fold scores and aggregates in a JSON-ready dict.

    ``weights`` and ``model_set`` are as for :func:`cv_markdown` and are
    stored under ``combination_weights``, by row, and ``model_set``.
    """
    models = {
        name: {
            "summary": result.summary().to_dict(orient="index"),
            "per_fold": result.per_fold.to_dict(orient="records"),
        }
        for name, result in results.items()
    }
    record: dict[str, Any] = {"metadata": dict(metadata or {}), "models": models}
    paired = paired_tests(results)
    if paired is not None:
        record["paired_tests"] = {
            "metric": PRIMARY_METRIC,
            "test": "wilcoxon_signed_rank",
            "tests": paired.to_dict(orient="index"),
        }
    if model_set is not None:
        record["model_set"] = model_set_record(model_set)
    if has_smearing(results):
        record["retransformation"] = retransformation_table(results).to_dict(
            orient="index"
        )
    if weights is not None and not weights.empty:
        record["combination_weights"] = weights.to_dict(orient="records")
    return to_jsonable(record)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _dump(record: Mapping[str, Any]) -> str:
    return json.dumps(record, indent=2, allow_nan=False) + "\n"


def write_cv_report(
    results: Mapping[str, CVResult],
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
    weights: pd.DataFrame | None = None,
    model_set: ModelConfidenceSet | None = None,
) -> tuple[Path, Path]:
    """Write ``cv_metrics.json`` and ``cv_comparison.md`` to ``directory``.

    ``weights`` and ``model_set`` are as for :func:`cv_markdown`.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    record = cv_record(results, metadata, weights, model_set)
    json_path = _write(directory / CV_JSON, _dump(record))
    markdown = cv_markdown(results, metadata, weights, model_set)
    md_path = _write(directory / CV_MARKDOWN, markdown)
    return json_path, md_path


def write_holdout_report(
    name: str,
    scores: Mapping[str, Mapping[str, float]],
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``holdout_<name>.json`` and ``holdout_<name>.md`` to ``directory``.

    Parameters
    ----------
    name : str
        Model name.
    scores : mapping
        Metric dictionaries keyed by row subset, for example ``all`` and
        ``uncensored``.
    directory : str or Path
        Output directory, created if needed.
    metadata : mapping, optional
        As for :func:`cv_markdown`.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    record = to_jsonable({"metadata": metadata, "model": name, "scores": scores})
    table = pd.DataFrame(scores).T.rename(columns=_LABELS)
    table.index.name = "rows"
    markdown = "\n\n".join(
        [
            f"# Holdout scores: {name}",
            "\n".join(_source_lines(metadata)),
            "The model is fitted once on all development years and scored on "
            "the holdout of the latest release years. Uncensored rows exclude "
            "releases inside the censoring window, whose sales are still "
            "accumulating.",
            markdown_table(table),
        ]
    )
    json_path = _write(directory / f"holdout_{name}.json", _dump(record))
    md_path = _write(directory / f"holdout_{name}.md", markdown + "\n")
    return json_path, md_path


def ablation_stem(model: str) -> str:
    """Return the file stem of the ablation report of ``model``."""
    return f"ablation_{model}"


def _ablation_effects(table: pd.DataFrame, metric: str) -> pd.DataFrame:
    label = _LABELS.get(metric, metric)

    def mean_sd(mean: pd.Series, std: pd.Series) -> list[str]:
        return [
            f"{m:.4f} (n/a)" if np.isnan(sd) else f"{m:.4f} ({sd:.4f})"
            for m, sd in zip(mean, std, strict=True)
        ]

    out = pd.DataFrame(index=table.index)
    out["removed columns"] = [r or "none" for r in table["removed"]]
    out[f"{label} mean (sd)"] = mean_sd(table["mean"], table["std"])
    out["Effect mean (sd)"] = mean_sd(table["delta_mean"], table["delta_std"])
    out["Effect pooled"] = table["delta_pooled"].to_numpy()
    out["Folds worse"] = [
        f"{w}/{n}" for w, n in zip(table["n_worse"], table["n_folds"], strict=True)
    ]
    out["p (Holm)"] = ["n/a" if np.isnan(p) else f"{p:.3f}" for p in table["p_holm"]]
    return out


def ablation_markdown(
    model: str,
    table: pd.DataFrame,
    folds: pd.DataFrame,
    metric: str,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render a feature group ablation as a markdown document.

    Parameters
    ----------
    model : str
        Model name.
    table : pandas.DataFrame
        Output of :func:`vgsales.evaluation.ablation.ablation_table`.
    folds : pandas.DataFrame
        Per-fold table of one result, for the fold layout.
    metric : str
        Metric of ``table``.
    metadata : mapping, optional
        As for :func:`cv_markdown`.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    label = _LABELS.get(metric, metric)
    better = "lower" if metric not in GREATER_IS_BETTER else "higher"
    n_folds = len(folds)
    sections = [
        f"# Feature group ablation: {model}",
        "\n".join(_source_lines(metadata)),
        "## Design",
        f"{model} is cross-validated on the expanding-window folds of the "
        "development years with all configured features (full), without each "
        "feature group, and without the groups of each variant. Every "
        "ablation refits the whole pipeline, encoders included, on the same "
        f"folds. The effect of an ablation is its {label} minus the {label} "
        f"of the full model on each fold; {better} is better, so a "
        f"{'positive' if better == 'lower' else 'negative'} effect means that "
        "the removed columns improve the forecast. Folds worse counts the "
        "folds on which the ablation scores worse than the full model. The "
        "holdout is not used.",
        "## Folds",
        markdown_table(_fold_table(folds), index=False),
        "## Effects",
        "Ablations are sorted by decreasing mean effect. The p-values are "
        "two-sided Wilcoxon signed-rank tests of the per-fold differences "
        "with Holm's adjustment; with "
        f"{n_folds} folds the smallest attainable p-value is "
        f"{2.0 ** (1 - n_folds):.4f}, so they describe the consistency of an "
        "effect across validation years rather than its significance.",
        markdown_table(_ablation_effects(table, metric)),
        "## Interpretation",
        "The effect of a group is conditional on the other groups being "
        "present. Correlated groups can stand in for each other, so the "
        "effects do not add up, and a small effect does not mean that a "
        "group carries no information. A variant that removes inputs known "
        "only around release, such as launch_day, estimates the accuracy of "
        "a forecast made before those inputs exist.",
    ]
    return "\n\n".join(sections) + "\n"


def write_ablation_report(
    model: str,
    table: pd.DataFrame,
    folds: pd.DataFrame,
    metric: str,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``ablation_<model>.json`` and ``ablation_<model>.md``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    record = to_jsonable(
        {
            "metadata": metadata,
            "model": model,
            "metric": metric,
            "folds": folds.loc[:, list(FOLD_KEYS)].to_dict(orient="records"),
            "ablations": table.to_dict(orient="index"),
        }
    )
    stem = ablation_stem(model)
    json_path = _write(directory / f"{stem}.json", _dump(record))
    markdown = ablation_markdown(model, table, folds, metric, metadata)
    md_path = _write(directory / f"{stem}.md", markdown)
    return json_path, md_path


STABILITY_JSON: Final = "seed_stability.json"
STABILITY_MARKDOWN: Final = "seed_stability.md"


def _stability_markdown_table(table: pd.DataFrame, metric: str) -> pd.DataFrame:
    label = _LABELS.get(metric, metric)
    columns = {
        "seed_mean": f"{label} fold mean",
        "seed_sd": "Seed sd",
        "fold_seed_sd": "Fold seed sd",
        "fold_sd": "Fold sd",
        "holdout_mean": f"Holdout {label}",
        "holdout_sd": "Holdout seed sd",
        "mean_sd_log": "Forecast sd mean",
        "p90_sd_log": "Forecast sd P90",
        "max_sd_log": "Forecast sd max",
    }
    out = pd.DataFrame(index=table.index)
    for column, title in columns.items():
        out[title] = [f"{value:.4f}" for value in table[column]]
    return out


def stability_markdown(
    runs: Mapping[str, StabilityRun],
    metric: str,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render the seed stability check as a markdown document.

    Parameters
    ----------
    runs : mapping of str to StabilityRun
        Runs keyed by model name, on the same folds and seeds.
    metric : str
        Metric of the summary table.
    metadata : mapping, optional
        As for :func:`cv_markdown`.

    Returns
    -------
    str
        Markdown document.
    """
    if not runs:
        raise ValueError("runs must not be empty")
    metadata = metadata or {}
    first = next(iter(runs.values()))
    seeds = ", ".join(str(seed) for seed in first.cv.seeds)
    folds = next(iter(first.cv.results.values())).per_fold
    label = _LABELS.get(metric, metric)
    sections = [
        "# Seed stability",
        "\n".join(_source_lines(metadata)),
        "## Design",
        f"Each model is cross-validated on the expanding-window folds of the "
        f"development years with the seeds {seeds}, and fitted on all "
        "development years with the same seeds to forecast the holdout. Only "
        "the randomness inside the fit changes: row and column subsampling, "
        "random permutations and initialisation. Folds, preprocessing and data "
        "are the same for every seed, so the spread is a lower bound on the "
        "uncertainty of a score, not a confidence interval. The holdout is "
        "read to measure the spread of the forecasts, not to select a model.",
        "## Folds",
        markdown_table(_fold_table(folds), index=False),
        "## Spread across seeds",
        f"{label} fold mean is the fold mean of {label} averaged over the "
        "seeds. Seed sd is the standard deviation across seeds of the fold "
        "mean, the quantity that `vgsales evaluate` compares between models; "
        "a difference between two models smaller than their seed sd is within "
        "the seed noise. Fold seed sd is the standard deviation across seeds "
        "of a single fold's score, averaged over folds, and Fold sd the "
        "standard deviation across folds of the seed-averaged scores, the "
        f"variation between blocks of release years. Holdout {label} is the "
        "mean over seeds of the holdout score, with its standard deviation "
        "across seeds. The forecast sd of a holdout row is the standard "
        "deviation of its forecasts across seeds on the log(1 + sales) scale, "
        "where 0.05 is about 5% of the forecast; the columns give its mean, "
        "90th percentile and maximum over the holdout rows.",
        markdown_table(
            _stability_markdown_table(stability_table(runs, metric), metric)
        ),
        "## Interpretation",
        "A seed sd of zero means that the fit does not depend on the seed "
        "under the configured parameters. A seed sd that is large relative to the "
        "differences between models in the cross-validation report means "
        "that the ranking of those models can change with the seed; averaging "
        "the forecasts of several seeds reduces this noise at the cost of "
        "proportionally longer fits.",
    ]
    return "\n\n".join(sections) + "\n"


def write_stability_report(
    runs: Mapping[str, StabilityRun],
    metric: str,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``seed_stability.json`` and ``seed_stability.md``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    first = next(iter(runs.values()))
    folds = next(iter(first.cv.results.values())).per_fold
    models = {
        name: {
            "summary": run.cv.summary().to_dict(orient="index"),
            "fold_scores": run.cv.scores().to_dict(orient="records"),
            "holdout_scores": run.holdout.reset_index().to_dict(orient="records"),
            "forecast_spread": run.spread,
        }
        for name, run in runs.items()
    }
    record = to_jsonable(
        {
            "metadata": metadata,
            "seeds": list(first.cv.seeds),
            "metric": metric,
            "folds": folds.loc[:, list(FOLD_KEYS)].to_dict(orient="records"),
            "table": stability_table(runs, metric).to_dict(orient="index"),
            "models": models,
        }
    )
    json_path = _write(directory / STABILITY_JSON, _dump(record))
    md_path = _write(
        directory / STABILITY_MARKDOWN, stability_markdown(runs, metric, metadata)
    )
    return json_path, md_path


_SUBSET_TITLES = {
    "all": "All holdout rows",
    "uncensored": "Uncensored holdout rows",
}


def challenge_stem(champion: str, challenger: str) -> str:
    """Return the file stem of the challenge report of two models."""
    return f"challenge_{champion}_vs_{challenger}"


def _bootstrap_table(comparison: BootstrapComparison) -> pd.DataFrame:
    table = comparison.table
    out = pd.DataFrame(index=pd.Index([_LABELS.get(m, m) for m in table.index]))
    out.index.name = "metric"
    out["Champion"] = table["champion"].to_numpy()
    out["Challenger"] = table["challenger"].to_numpy()
    out["Difference"] = table["difference"].to_numpy()
    out["SE"] = table["std_error"].to_numpy()
    out[f"{comparison.level:.0%} interval"] = [
        "n/a" if np.isnan(lo) else f"[{lo:.4f}, {hi:.4f}]"
        for lo, hi in zip(table["lower"], table["upper"], strict=True)
    ]
    out["Challenger better"] = [
        "n/a" if np.isnan(v) else f"{v:.3f}" for v in table["share_better"]
    ]
    return out


def _verdict_sentence(
    comparison: BootstrapComparison, champion: str, challenger: str
) -> str:
    metric = comparison.table.index[0]
    label = _LABELS.get(metric, metric)
    level = f"{comparison.level:.0%}"
    verdict = comparison.verdict()
    if verdict == CHALLENGER:
        return (
            f"On {label}, the {level} interval of the difference lies entirely on "
            f"the side of the challenger: {challenger} is better than {champion} "
            "on these holdout titles."
        )
    if verdict == CHAMPION:
        return (
            f"On {label}, the {level} interval of the difference lies entirely on "
            f"the side of the champion: {champion} is better than {challenger} "
            "on these holdout titles."
        )
    return (
        f"On {label}, the {level} interval of the difference contains zero: the "
        f"holdout does not separate {challenger} from {champion}."
    )


def _directions(monotone: Mapping[str, int]) -> str:
    return ", ".join(
        f"{column} {'non-decreasing' if d == 1 else 'non-increasing'}"
        for column, d in monotone.items()
    )


def _monotone_markdown_table(table: pd.DataFrame, metric: str) -> pd.DataFrame:
    label = _LABELS.get(metric, metric)
    rows = table.reset_index()

    def number(value: float, digits: int = 4) -> str:
        return "n/a" if np.isnan(value) else f"{value:.{digits}f}"

    out = pd.DataFrame(
        {
            "Model": rows["model"],
            "Variant": rows["variant"],
            f"{label} mean (sd)": [
                f"{number(m)} ({number(s)})"
                for m, s in zip(rows["mean"], rows["std"], strict=True)
            ],
            f"{label} pooled": [number(v) for v in rows["pooled"]],
            "Delta mean": [number(v) for v in rows["delta_mean"]],
            "Better folds": [
                "" if np.isnan(b) else f"{int(b)} of {int(n)}"
                for b, n in zip(rows["n_better"], rows["n_folds"], strict=True)
            ],
            "p": [number(v) for v in rows["p_value"]],
            "Violating rows": [number(v, 3) for v in rows["violating_rows"]],
            "Mean drop": [number(v) for v in rows["mean_drop"]],
            "Max drop": [number(v) for v in rows["max_drop"]],
        }
    )
    return out


def monotone_markdown(
    comparisons: Mapping[str, MonotoneComparison],
    metric: str,
    n_grid: int,
    fixed: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render constrained against unconstrained fits as a markdown document.

    Parameters
    ----------
    comparisons : mapping of str to MonotoneComparison
        Comparisons keyed by model name, on the same folds and constraints.
    metric : str
        Metric of the comparison.
    n_grid : int
        Number of quantile levels of the path grids.
    fixed : mapping, optional
        Columns held fixed along the paths.
    metadata : mapping, optional
        As for :func:`cv_markdown`.

    Returns
    -------
    str
        Markdown document.
    """
    if not comparisons:
        raise ValueError("comparisons must not be empty")
    metadata = metadata or {}
    first = next(iter(comparisons.values()))
    folds = first.results[UNCONSTRAINED].per_fold
    label = _LABELS.get(metric, metric)
    held = ", ".join(f"{column} at {value}" for column, value in (fixed or {}).items())
    held = f", with {held}" if held else ""
    n_folds = len(folds)
    sections = [
        "# Monotone constraints",
        "\n".join(_source_lines(metadata)),
        "## Design",
        "Each model is cross-validated on the expanding-window folds of the "
        "development years twice: without monotone constraints and with the "
        f"constraints {_directions(first.monotone)}. Both fits use the same "
        "folds, preprocessing and seed. On the validation rows of every fold, "
        f"the prediction path of each release is computed over {n_grid} "
        f"quantiles of the training values of {first.column}{held}, on the "
        "modelling scale. The holdout is not read.",
        "## Folds",
        markdown_table(_fold_table(folds), index=False),
        "## Comparison",
        f"Delta mean is the fold mean of the constrained minus the "
        f"unconstrained {label}; Better folds counts the folds on which the "
        f"constrained fit scores better, and p is the two-sided Wilcoxon "
        f"signed-rank test of the per-fold differences. With {n_folds} folds "
        f"the smallest attainable p-value is {2.0 ** (1 - n_folds):.4f}. "
        "Violating rows is the share of validation releases whose path moves "
        "against the constraint at least once, averaged over folds. Mean drop "
        "is the total movement against the constraint along a path, averaged "
        "over releases and folds, and Max drop the largest single step over "
        "all folds, both on the log(1 + sales) scale, where 0.05 is about 5% "
        "of 1 + sales.",
        markdown_table(
            _monotone_markdown_table(monotone_table(comparisons, metric), metric),
            index=False,
        ),
        "## Interpretation",
        "A constrained fit has no violations on the grid by construction. A "
        "share of violating rows in the unconstrained fit with a delta close "
        "to zero favours the constraint: it removes behaviour that contradicts "
        "the prior at no measurable cost in accuracy. A clear loss of accuracy "
        "under the constraint indicates that the relation is not monotone in "
        "the data, or that the constrained input interacts with others. Paths "
        "vary one input at a time and are checked on the grid only.",
    ]
    return "\n\n".join(sections) + "\n"


def write_monotone_report(
    comparisons: Mapping[str, MonotoneComparison],
    metric: str,
    n_grid: int,
    directory: str | Path,
    fixed: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``monotone_comparison.json`` and ``monotone_comparison.md``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    first = next(iter(comparisons.values()))
    folds = first.results[UNCONSTRAINED].per_fold
    models = {
        name: {
            "table": comparison.table(metric).to_dict(orient="index"),
            "fold_scores": {
                variant: result.per_fold.to_dict(orient="records")
                for variant, result in comparison.results.items()
            },
            "violations": comparison.violations.to_dict(orient="records"),
        }
        for name, comparison in comparisons.items()
    }
    record = to_jsonable(
        {
            "metadata": metadata,
            "constraints": first.monotone,
            "column": first.column,
            "fixed": dict(fixed or {}),
            "n_grid": n_grid,
            "metric": metric,
            "folds": folds.loc[:, list(FOLD_KEYS)].to_dict(orient="records"),
            "models": models,
        }
    )
    json_path = _write(directory / MONOTONE_JSON, _dump(record))
    markdown = monotone_markdown(comparisons, metric, n_grid, fixed, metadata)
    md_path = _write(directory / MONOTONE_MARKDOWN, markdown)
    return json_path, md_path


def challenge_markdown(
    champion: str,
    challenger: str,
    comparisons: Mapping[str, BootstrapComparison],
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render a champion and challenger comparison as a markdown document.

    Parameters
    ----------
    champion, challenger : str
        Model names.
    comparisons : mapping of str to BootstrapComparison
        Bootstrap results keyed by row subset, for example ``all`` and
        ``uncensored``.
    metadata : mapping, optional
        As for :func:`cv_markdown`, with ``seed`` for the resampling.

    Returns
    -------
    str
        Markdown document.
    """
    if not comparisons:
        raise ValueError("comparisons must not be empty")
    metadata = metadata or {}
    first = next(iter(comparisons.values()))
    seed = metadata.get("config", {}).get("seed")
    seed_text = f" with seed {seed}" if seed is not None else ""
    sections = [
        f"# Champion and challenger: {champion} vs {challenger}",
        "\n".join(_source_lines(metadata)),
        "## Design",
        f"The champion {champion} and the challenger {challenger} are fitted "
        "once on all development years and scored on the holdout of the latest "
        "release years. Differences are challenger minus champion, so a "
        "negative difference of an error metric favours the challenger. Each "
        f"of {first.n_resamples} bootstrap replicates{seed_text} draws the "
        "title groups of the holdout with replacement and scores both models "
        "on the same rows, which keeps the comparison paired and the ports of "
        "one title together. Intervals are percentile intervals at the "
        f"{first.level:.0%} level; SE is the bootstrap standard error and "
        "Challenger better the share of replicates in which the challenger "
        "has the better score.",
    ]
    for subset, comparison in comparisons.items():
        title = _SUBSET_TITLES.get(subset, subset)
        sections += [
            f"## {title}",
            f"{comparison.n_rows} rows in {comparison.n_groups} title groups.",
            markdown_table(_bootstrap_table(comparison)),
            _verdict_sentence(comparison, champion, challenger),
        ]
    sections += [
        "## Limitations",
        "The holdout is one block of release years. The intervals describe the "
        "sampling variation of titles within those years, not the variation "
        "from one block of years to the next, and the percentile interval can "
        "undercover when the holdout holds few titles.",
    ]
    return "\n\n".join(sections) + "\n"


def challenge_record(
    champion: str,
    challenger: str,
    comparisons: Mapping[str, BootstrapComparison],
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect metadata and bootstrap results in a JSON-ready dict."""
    subsets = {
        subset: {
            "n_rows": comparison.n_rows,
            "n_groups": comparison.n_groups,
            "n_resamples": comparison.n_resamples,
            "level": comparison.level,
            "verdict": comparison.verdict(),
            "metrics": comparison.table.to_dict(orient="index"),
        }
        for subset, comparison in comparisons.items()
    }
    record = {
        "metadata": dict(metadata or {}),
        "champion": champion,
        "challenger": challenger,
        "subsets": subsets,
    }
    return to_jsonable(record)


def write_challenge_report(
    champion: str,
    challenger: str,
    comparisons: Mapping[str, BootstrapComparison],
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write the JSON and markdown challenge reports to ``directory``.

    The files are named after :func:`challenge_stem`.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    stem = challenge_stem(champion, challenger)
    record = challenge_record(champion, challenger, comparisons, metadata)
    json_path = _write(directory / f"{stem}.json", _dump(record))
    markdown = challenge_markdown(champion, challenger, comparisons, metadata)
    md_path = _write(directory / f"{stem}.md", markdown)
    return json_path, md_path


def _series_source_lines(metadata: Mapping[str, Any]) -> list[str]:
    lines = _header_lines(metadata)
    series = metadata.get("series")
    if series:
        lines.append(
            f"- Series: {series['n_segments']} segments, monthly from "
            f"{series['first_month']} to {series['last_month']} "
            f"({series['n_months']} months, {series['n_titles']} tracked titles); "
            f"the last month precedes the censoring window of the "
            f"{series['snapshot']} snapshot"
        )
    skipped = metadata.get("skipped_models")
    if skipped:
        lines.append(
            "- Configured but not evaluated (optional library not installed): "
            + ", ".join(skipped)
        )
    return lines


def _series_paired(result: RollingResult, reference: str) -> pd.DataFrame | None:
    if len(result.models) < 2 or len(result.origins) < 2:
        return None
    return paired_origin_tests(result, reference)


def series_markdown(
    result: RollingResult,
    reference: str,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render the rolling-origin comparison as a markdown document.

    Parameters
    ----------
    result : RollingResult
        Output of :func:`vgsales.evaluation.rolling.rolling_origin_evaluation`.
    reference : str
        Model against which skill and paired tests are computed.
    metadata : mapping, optional
        Keys ``source``, ``version``, ``created``, ``series`` and
        ``skipped_models`` as written by the command line.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    origins = ", ".join(origin.strftime("%Y-%m") for origin in result.origins)
    summary = result.summary(reference).sort_values("rmsle")
    summary = summary.rename(columns=_LABELS)
    by_step = result.by_step()
    by_step.index.name = "step"
    sections = [
        "# Rolling-origin comparison of series forecasters",
        "\n".join(_series_source_lines(metadata)),
        "## Design",
        f"Every forecaster is refitted on the months up to each origin ({origins}) "
        f"and forecasts the next {result.horizon} months, which are then "
        "compared with the observed monthly sales. RMSLE and MAE log are "
        "computed on log(1 + sales), MAE in millions of units. MASE scales "
        "each absolute log error by the in-sample mean absolute error of the "
        "seasonal naive forecast on the history of its origin. Skill is "
        f"1 - RMSLE / RMSLE of {reference}. Lower is better except for skill.",
        "## Scores",
        markdown_table(summary),
        "## RMSLE by forecast step",
        markdown_table(by_step),
    ]
    paired = _series_paired(result, reference)
    if paired is not None:
        out = pd.DataFrame(index=paired.index.rename("model"))
        out["origins better"] = [
            f"{better}/{n}"
            for better, n in zip(paired["n_better"], paired["n_origins"], strict=True)
        ]
        out["median difference"] = paired["median_diff"]
        out["W+"] = [f"{w:g}" for w in paired["statistic"]]
        out["p"] = paired["p_value"]
        out["p (Holm)"] = paired["p_holm"]
        sections += [
            "## Paired comparison over origins",
            f"The RMSLE of each origin is paired with that of {reference}. "
            "p is the two-sided Wilcoxon signed-rank p-value and p (Holm) "
            f"adjusts it for the {len(out)} comparisons. With "
            f"{len(result.origins)} origins the smallest attainable p-value is "
            f"{2.0 ** (1 - len(result.origins)):.4f}. Successive origins share "
            "history and their forecast months can overlap, so the test checks "
            "the consistency of the ranking across origins.",
            markdown_table(out),
        ]
    return "\n\n".join(sections) + "\n"


def series_record(
    result: RollingResult,
    reference: str,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect metadata and rolling-origin scores in a JSON-ready dict."""
    by_origin = result.scores(("origin",)).reset_index()
    by_origin["origin"] = by_origin["origin"].dt.strftime("%Y-%m")
    record: dict[str, Any] = {
        "metadata": dict(metadata or {}),
        "origins": [origin.strftime("%Y-%m") for origin in result.origins],
        "horizon": result.horizon,
        "reference": reference,
        "summary": result.summary(reference).to_dict(orient="index"),
        "by_step": result.scores(("step",)).reset_index().to_dict(orient="records"),
        "by_origin": by_origin.to_dict(orient="records"),
    }
    paired = _series_paired(result, reference)
    if paired is not None:
        record["paired_tests"] = {
            "metric": "rmsle",
            "test": "wilcoxon_signed_rank",
            "tests": paired.to_dict(orient="index"),
        }
    return to_jsonable(record)


def write_series_report(
    result: RollingResult,
    directory: str | Path,
    reference: str,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``series_metrics.json`` and ``series_comparison.md`` to ``directory``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    record = series_record(result, reference, metadata)
    json_path = _write(directory / SERIES_JSON, _dump(record))
    md_path = _write(
        directory / SERIES_MARKDOWN, series_markdown(result, reference, metadata)
    )
    return json_path, md_path


def tuning_record(
    result: TuningResult, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Collect the best configuration of a search and its provenance.

    Parameters
    ----------
    result : TuningResult
        Outcome of :func:`vgsales.tuning.search.tune`.
    metadata : mapping, optional
        Provenance such as ``source`` and ``version``.

    Returns
    -------
    dict
        Keys ``model``, ``params`` (sampled parameters of the best trial),
        ``objective``, ``search`` and ``metadata``, as plain Python types.
    """
    return to_jsonable(
        {
            "model": result.name,
            "params": result.best_params,
            "objective": {
                "metric": result.metric,
                "direction": result.direction,
                "value": result.best_value,
                "fold_scores": list(result.best_fold_scores),
                "n_folds": result.n_folds,
            },
            "search": {
                "n_trials": result.n_trials(),
                "n_complete": result.n_trials("complete"),
                "n_pruned": result.n_trials("pruned"),
                "seed": result.seed,
                "fixed_params": result.fixed_params,
            },
            "metadata": dict(metadata or {}),
        }
    )


def _format_param(value: Any) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def tuning_markdown(
    result: TuningResult, metadata: Mapping[str, Any] | None = None
) -> str:
    """Render a hyperparameter search as a markdown document.

    Parameters
    ----------
    result : TuningResult
        Outcome of :func:`vgsales.tuning.search.tune`.
    metadata : mapping, optional
        As for :func:`cv_markdown`.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    label = _LABELS.get(result.metric, result.metric)
    best = "lowest" if result.direction == "minimize" else "highest"
    folds = _fold_table(result.folds)
    folds[label] = list(result.best_fold_scores)
    params = pd.DataFrame(
        {"value": [_format_param(value) for value in result.best_params.values()]},
        index=pd.Index(list(result.best_params), name="parameter"),
    )
    complete = result.trials[result.trials["state"] == "complete"]
    top = complete.sort_values("value", ascending=result.direction == "minimize")
    top = top.drop(columns=["state", "partial_value", "n_folds"]).head(TOP_TRIALS)
    fixed = ", ".join(f"{k}={v}" for k, v in result.fixed_params.items()) or "none"
    sections = [
        f"# Hyperparameter search: {result.name}",
        "\n".join(_source_lines(metadata)),
        f"The tree-structured Parzen estimator proposed {result.n_trials()} "
        f"configurations (sampler seed {result.seed}). Completed: "
        f"{result.n_trials('complete')}; pruned by the median rule: "
        f"{result.n_trials('pruned')}. The "
        f"objective is the mean {label} over {result.n_folds} expanding-window "
        "folds of the development years; the holdout is not used. Parameters "
        f"held fixed: {fixed}. The best fold mean is optimistically biased as an "
        "estimate of the error of the selected configuration, because the same "
        "folds selected it.",
        "## Best configuration",
        f"Fold mean {label}: {result.best_value:.4f}.",
        markdown_table(params),
        markdown_table(folds, index=False),
        f"## Completed trials ({best} {label} first, at most {TOP_TRIALS})",
        markdown_table(top, index=False),
    ]
    return "\n\n".join(sections) + "\n"


def write_tuning_report(
    result: TuningResult,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``tuning_<name>.json`` and ``tuning_<name>.md`` to ``directory``.

    The JSON file holds the record of :func:`tuning_record` and every trial.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    record = tuning_record(result, metadata)
    record["trials"] = to_jsonable(result.trials.to_dict(orient="records"))
    json_path = _write(directory / f"tuning_{result.name}.json", _dump(record))
    md_path = _write(
        directory / f"tuning_{result.name}.md", tuning_markdown(result, metadata)
    )
    return json_path, md_path


def _half_life_label(half_life: float | None) -> str:
    if half_life is None or math.isinf(half_life):
        return "equal weights"
    return f"{half_life:g} years"


def recency_record(
    selections: Mapping[str, HalfLifeSelection],
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect the half-life selection of every model and its provenance.

    Parameters
    ----------
    selections : mapping of str to HalfLifeSelection
        Selections keyed by model name, computed on the same folds.
    metadata : mapping, optional
        Provenance such as ``source`` and ``version``.

    Returns
    -------
    dict
        Keys ``folds``, ``models`` (for each model the selection metric, the
        selected half-life, null for equal weights, and one row per
        candidate with ``half_life`` null for equal weights) and
        ``metadata``, as plain Python types.
    """
    models = {}
    folds: list[dict[str, Any]] = []
    for name, selection in selections.items():
        table = selection.table.reset_index()
        table["half_life"] = [
            None if math.isinf(h) else h for h in table["half_life"].astype(float)
        ]
        models[name] = {
            "metric": selection.metric,
            "selected_half_life": selection.best_half_life,
            "candidates": table.to_dict(orient="records"),
        }
        if not folds:
            first = next(iter(selection.results.values())).per_fold
            folds = first.loc[:, "fold":"n_purged"].to_dict(orient="records")
    return to_jsonable(
        {"folds": folds, "models": models, "metadata": dict(metadata or {})}
    )


def _recency_table(selection: HalfLifeSelection) -> pd.DataFrame:
    table = selection.table
    metric = selection.metric
    label = _LABELS.get(metric, metric)
    mean, std = table[f"{metric}_mean"], table[f"{metric}_std"]
    return pd.DataFrame(
        {
            "half-life": [_half_life_label(h) for h in table.index],
            f"{label} mean (sd)": [
                f"{m:.4f} (n/a)" if np.isnan(sd) else f"{m:.4f} ({sd:.4f})"
                for m, sd in zip(mean, std, strict=True)
            ],
            f"{label} pooled": table[f"{metric}_pooled"].to_numpy(),
            "folds better": [
                f"{b} of {n}"
                for b, n in zip(table["n_better"], table["n_folds"], strict=True)
            ],
            "ESS share": table["ess_share"].to_numpy(),
        }
    )


def recency_markdown(
    selections: Mapping[str, HalfLifeSelection],
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render the half-life selection of every model as a markdown document.

    Parameters
    ----------
    selections : mapping of str to HalfLifeSelection
        Selections keyed by model name, computed on the same folds.
    metadata : mapping, optional
        As for :func:`cv_markdown`.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    first = next(iter(selections.values()))
    folds = next(iter(first.results.values())).per_fold
    label = _LABELS.get(first.metric, first.metric)
    best = "highest" if first.metric in GREATER_IS_BETTER else "lowest"
    sections = [
        "# Recency weights",
        "\n".join(_source_lines(metadata)),
        "Each model is cross-validated on the expanding-window folds of the "
        "development years with weights $w_i \\propto 2^{-(T - t_i)/h}$, where "
        "$t_i$ is the release year of training row $i$, $T$ the latest training "
        "release year of the fold and $h$ the half-life, and with equal weights "
        f"($h = \\infty$). The selected half-life has the {best} fold mean "
        f"{label}; ties and the absence of an improvement keep equal weights. "
        "Folds better counts the folds on which a half-life beats equal weights. "
        "ESS share is the Kish effective sample size of the training weights "
        "as a share of the training rows, averaged over the folds. The same "
        "folds select and score the half-life, so the score of the selected "
        "half-life is optimistically biased; the holdout is not used.",
        "## Folds",
        markdown_table(_fold_table(folds), index=False),
    ]
    summary = []
    for name, selection in selections.items():
        chosen = selection.best_half_life
        setting = (
            "no change to the configuration"
            if chosen is None
            else f"`models.params.{name}.half_life: {chosen:g}`"
        )
        sections += [
            f"## {name}",
            markdown_table(_recency_table(selection), index=False),
            f"Selected: {_half_life_label(chosen)} ({setting}).",
        ]
        summary.append({"model": name, "selected": _half_life_label(chosen)})
    sections += [
        "## Selected half-lives",
        markdown_table(pd.DataFrame(summary), index=False),
    ]
    return "\n\n".join(sections) + "\n"


def write_recency_report(
    selections: Mapping[str, HalfLifeSelection],
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``recency_selection.json`` and ``recency_selection.md``.

    The JSON file also holds the per-fold scores of every candidate.

    Raises
    ------
    ValueError
        If ``selections`` is empty.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    if not selections:
        raise ValueError("selections must not be empty")
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    record = recency_record(selections, metadata)
    for name, selection in selections.items():
        record["models"][name]["per_fold"] = {
            _half_life_label(h): to_jsonable(
                result.per_fold.loc[:, ["fold", *result.metrics]].to_dict(
                    orient="records"
                )
            )
            for h, result in selection.results.items()
        }
    json_path = _write(directory / RECENCY_JSON, _dump(record))
    md_path = _write(
        directory / RECENCY_MARKDOWN, recency_markdown(selections, metadata)
    )
    return json_path, md_path


_INTERVAL_COLUMNS = (
    ("coverage", "Coverage"),
    ("below", "Below"),
    ("above", "Above"),
    ("width_log", "Width log"),
    ("interval_score_log", "Interval score log"),
    ("interval_score", "Interval score"),
    ("crps3_log", "CRPS3 log"),
    ("crps3", "CRPS3"),
    ("crps_log", "CRPS log"),
    ("crps_grid_log", "CRPS grid log"),
    ("crps_grid", "CRPS grid"),
    ("rmsle", "RMSLE"),
)


def _interval_score_table(results: Mapping[str, IntervalCVResult]) -> pd.DataFrame:
    table = interval_comparison_table(results)
    out = pd.DataFrame(index=table.index)
    mean, std = table["coverage_mean"], table["coverage_std"]
    out["Coverage mean (sd)"] = [
        f"{m:.4f} (n/a)" if np.isnan(s) else f"{m:.4f} ({s:.4f})"
        for m, s in zip(mean, std, strict=True)
    ]
    for metric, label in _INTERVAL_COLUMNS:
        column = f"{metric}_pooled"
        if column in table.columns:
            out[f"{label} pooled"] = table[column]
    return out


_DIAGNOSTIC_COLUMNS = {
    "n_calibration": ("Calibration rows", "{:.0f}"),
    "calibration_ess": ("Effective size", "{:.1f}"),
    "unbounded_share": ("Unbounded share", "{:.3f}"),
    "scale_spread": ("Scale P90/P10", "{:.2f}"),
    "floored_share": ("Floored share", "{:.3f}"),
    "top_floored_share": ("Floored share of top scores", "{:.3f}"),
    "scale_factor": ("Scale factor", "{:.3f}"),
    "tail_ratio": ("Tail ratio", "{:.3f}"),
    "degrees_of_freedom": ("Degrees of freedom", "{:.1f}"),
    "pit_ks": ("PIT KS distance", "{:.3f}"),
    "lower_level": ("Level of lower bound", "{:.3f}"),
    "upper_level": ("Level of upper bound", "{:.3f}"),
    "best_epoch": ("Epochs", "{:.0f}"),
    "validation_nll": ("Validation NLL", "{:.3f}"),
    "effective_components": ("Effective components", "{:.2f}"),
    "quartile_skewness": ("Quartile skewness", "{:.3f}"),
    "median_offset": ("Median offset", "{:.3f}"),
}

DIAGNOSTIC_SECTIONS: Final = {
    "weighted": (
        "Calibration weights",
        "Diagnostics of the weighted conformal intervals, with the validation "
        "rows of each fold as the forecast batch. The effective size is the "
        "Kish effective sample size of the calibration weights, (sum w)^2 / "
        "sum w^2; a value far below the number of calibration rows means that "
        "the weighted quantile rests on few rows. The unbounded share is the "
        "share of validation rows whose weighted quantile is infinite; these "
        "rows receive the largest calibration score, and the coverage "
        "guarantee does not apply to them.",
    ),
    "normalized": (
        "Interval scale",
        "Diagnostics of the normalized conformal intervals, with the "
        "validation rows of each fold as the forecast batch. Scale P90/P10 is "
        "the ratio of the 90th to the 10th percentile of the fitted residual "
        "scale over the validation rows, which is also the ratio of the "
        "interval widths on the log(1 + sales) scale; 1 means a constant "
        "width, as for the split conformal interval. The floored share is the "
        "share of validation rows whose scale is at the floor, scale_floor "
        "times the mean absolute training residual; these rows receive the "
        "narrowest interval. The floored share of top scores is the same share "
        "among the largest tenth of the calibration scores. When it is high, "
        "the conformal quantile rests on residuals divided by the floor, and "
        "the log link of the scale model (intervals.scale_link) avoids it.",
    ),
    "gaussian": (
        "Predictive scale",
        "Diagnostics of the Gaussian predictive distributions, with the "
        "validation rows of each fold as the forecast batch. Scale P90/P10 and "
        "the floored shares describe the fitted residual scale as for the "
        "normalized intervals. The scale factor multiplies the fitted scale to "
        "give the standard deviation; it is the root mean square of the "
        "standardized residuals of the calibration years and lies near 1.25 "
        "when the residuals are Gaussian with a stable spread. The tail ratio "
        "divides the conformal quantile of the absolute standardized "
        "calibration residuals by the Gaussian half-width; above 1 the "
        "residuals have heavier tails than the Gaussian at the nominal level.",
    ),
    "student_t": (
        "Predictive tails",
        "Diagnostics of the Student-t predictive distributions, with the "
        "validation rows of each fold as the forecast batch. Scale P90/P10, "
        "the floored shares and the scale factor are as for the Gaussian "
        "distributions; the scale factor and the degrees of freedom are "
        "estimated together by maximum likelihood on the calibration years. "
        "Few degrees of freedom mean heavy tails; at the upper bound of 200 "
        "the distribution is close to the Gaussian. The tail ratio divides the "
        "conformal quantile of the absolute standardized calibration residuals "
        "by the t half-width; near 1 the fitted tails match the residuals at "
        "the nominal level.",
    ),
    "recalibrated": (
        "Recalibration map",
        "Diagnostics of the recalibrated distributions, with the validation "
        "rows of each fold as the forecast batch. The scale and tail columns "
        "describe the base distribution as above. The PIT KS distance is the "
        "Kolmogorov-Smirnov distance of the PIT values of the calibration "
        "years under the base distribution from the uniform, which the map "
        "removes on those years. The levels of the lower and upper bounds are "
        "the levels of the base distribution at which the bounds of the "
        "central interval are read; without recalibration they are alpha/2 "
        "and 1 - alpha/2, and an asymmetric shift indicates a skewed residual "
        "distribution.",
    ),
    "mlp_mixture": (
        "Mixture components",
        "Diagnostics of the mixture density network, with the validation rows "
        "of each fold as the forecast batch. Epochs is the number of epochs "
        "selected on the latest training years, and the validation NLL the "
        "negative log-likelihood per release of log(1 + sales) on those years "
        "at that epoch. Effective components is the mean over the validation "
        "rows of 1 / sum pi_m^2, between 1 when one component carries the "
        "whole weight and the number of components when the weights are "
        "equal. Quartile skewness is the mean of (Q(3/4) + Q(1/4) - 2 Q(1/2)) "
        "/ (Q(3/4) - Q(1/4)) of the predictive distributions on the log scale; "
        "it is zero for a symmetric distribution such as the Gaussian or the "
        "Student-t, and positive when the right tail is longer.",
    ),
    "conformal_distribution": (
        "Conformal predictive distribution",
        "Diagnostics of the conformal predictive distributions, with the "
        "validation rows of each fold as the forecast batch. Calibration rows "
        "is the number of signed residuals that form the distribution. The "
        "median offset is the conformal median of the standardized residuals, "
        "by which the median of the distribution is shifted from the point "
        "forecast in units of the scale. Quartile skewness is (e(3/4) + e(1/4) "
        "- 2 e(1/2)) / (e(3/4) - e(1/4)) of the conformal quartiles of the "
        "residuals; it is zero for symmetric residuals and positive when the "
        "right tail is longer. With a scale model, Scale P90/P10 and the "
        "floored shares describe the scale as for the normalized intervals.",
    ),
    "quantile_average": (
        "Quantile average weights",
        "Weight of each component in the quantile average, by fold. Stacked "
        "weights are non-negative, sum to one and minimize the CRPS on the "
        "grid over out-of-fold quantiles of the latest training years; they "
        "describe which components forecast those years best in combination, "
        "not the rank of each component on its own, and a component may "
        "receive no weight because another one carries the same information. "
        "Weights that vary between folds mean that the components are close "
        "in accuracy or that their relative accuracy changes over time.",
    ),
}


def diagnostic_table(results: Mapping[str, IntervalCVResult]) -> pd.DataFrame | None:
    """Tabulate the per-fold diagnostics of the methods that report them.

    Parameters
    ----------
    results : mapping of str to IntervalCVResult
        Results keyed by method name.

    Returns
    -------
    pandas.DataFrame or None
        One row per method and fold with ``method``, ``fold``, ``validation
        years`` and the diagnostic columns, or None when no method reports
        diagnostics.
    """
    frames = []
    for name, result in results.items():
        if not result.diagnostics:
            continue
        folds = result.per_fold
        frame = pd.DataFrame(
            {
                "method": name,
                "fold": folds["fold"].to_numpy(),
                "validation years": _year_range(folds["val_start"], folds["val_end"]),
            }
        )
        for column in result.diagnostics:
            frame[column] = folds[column].to_numpy(dtype=np.float64)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else None


def diagnostic_sections(
    results: Mapping[str, IntervalCVResult],
) -> list[tuple[str, str, pd.DataFrame]]:
    """Split the per-fold diagnostics into one titled table per method.

    Parameters
    ----------
    results : mapping of str to IntervalCVResult
        Results keyed by method name.

    Returns
    -------
    list of (str, str, pandas.DataFrame)
        Heading, description and diagnostic rows of every method that reports
        diagnostics, in the order of ``results``. Methods without an entry in
        :data:`DIAGNOSTIC_SECTIONS` get a generic heading and no description.
    """
    table = diagnostic_table(results)
    if table is None:
        return []
    sections = []
    for name, result in results.items():
        if not result.diagnostics:
            continue
        heading, text = DIAGNOSTIC_SECTIONS.get(name, (f"Diagnostics of {name}", ""))
        columns = ["method", "fold", "validation years", *result.diagnostics]
        rows = table.loc[table["method"] == name, columns].reset_index(drop=True)
        sections.append((heading, text, rows))
    return sections


def _diagnostic_markdown(table: pd.DataFrame) -> str:
    out = table.copy()
    for column, (label, fmt) in _DIAGNOSTIC_COLUMNS.items():
        if column in out.columns:
            values = out.pop(column)
            out[label] = ["n/a" if np.isnan(v) else fmt.format(v) for v in values]
    for column in [c for c in out.columns if c.startswith(WEIGHT_PREFIX)]:
        label = f"Weight of {column.removeprefix(WEIGHT_PREFIX)}"
        out[label] = [f"{v:.3f}" for v in out.pop(column)]
    return markdown_table(out, index=False)


def coverage_pivot(table: pd.DataFrame, label: str) -> pd.DataFrame:
    """Coverage of each method by group, with the group size, in wide form.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`vgsales.evaluation.coverage.coverage_table`.
    label : str
        Name of the group column.

    Returns
    -------
    pandas.DataFrame
        Indexed by group, with column ``n`` and one coverage column per
        method in the order of ``table``.
    """
    methods = list(dict.fromkeys(table[METHOD_COLUMN]))
    wide = table.pivot(index=label, columns=METHOD_COLUMN, values="coverage")
    sizes = table.drop_duplicates(label).set_index(label)["n"]
    out = pd.concat([sizes.rename("n"), wide.loc[:, methods]], axis=1)
    out.index.name = label
    out.columns.name = None
    return out


def adaptive_pivot(table: pd.DataFrame, value: str = "coverage") -> pd.DataFrame:
    """Per-year values of each adaptive method, with the year size, in wide form.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`vgsales.evaluation.adaptive.adaptive_table`.
    value : str, default "coverage"
        Column of ``table`` to spread, for example ``coverage`` or ``level``.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``release_year`` when every block is one year, and by the
        year range ``years`` otherwise, with column ``n`` and one column per
        method in the order of ``table``.
    """
    methods = list(dict.fromkeys(table[METHOD_COLUMN]))
    single = bool((table["val_start"] == table["val_end"]).all())
    label = "release_year" if single else "years"
    if single:
        keys = table["val_start"]
    else:
        keys = table["val_start"].astype(str) + "-" + table["val_end"].astype(str)
    frame = table.assign(**{label: keys.to_numpy()})
    wide = frame.pivot(index=label, columns=METHOD_COLUMN, values=value)
    sizes = frame.drop_duplicates(label).set_index(label)["n"]
    out = pd.concat([sizes.rename("n"), wide.loc[:, methods]], axis=1)
    out.index.name = label
    out.columns.name = None
    return out


_ADAPTIVE_LABELS: Final = {
    "mean_coverage": "Mean coverage",
    "pooled_coverage": "Pooled coverage",
    "deviation": "Deviation",
    "bound": "Bound",
    "max_deviation": "Max deviation",
    "rms_deviation": "RMS deviation",
    "mean_width_log": "Width log",
    "n_unbounded": "Unbounded",
    "n_empty": "Empty",
    "final_level": "Final level",
}


def _adaptive_summary_table(
    results: Mapping[str, AdaptiveConformalResult],
) -> pd.DataFrame:
    table = adaptive_summary(results).loc[:, list(_ADAPTIVE_LABELS)]
    # The bound does not exist for a fixed level; n/a reads better than inf.
    table["bound"] = table["bound"].where(np.isfinite(table["bound"]))
    for column in ("n_unbounded", "n_empty"):
        table[column] = table[column].astype(int)
    table = table.rename(columns=_ADAPTIVE_LABELS)
    table.index.name = "Method"
    return table


def _adaptive_section(
    results: Mapping[str, AdaptiveConformalResult], metadata: Mapping[str, Any]
) -> list[str]:
    settings = metadata.get("config", {}).get("intervals", {})
    first = next(iter(results.values()))
    n_steps = len(first.per_step)
    point = settings.get("point_model", "the point model")
    calibration = settings.get("calibration_years")
    calibrated = (
        f"calibrated on their latest {calibration} years"
        if calibration
        else "calibrated on their latest years"
    )
    table = adaptive_table(results)
    sections = [
        "## Adaptive conformal intervals",
        f"Adaptive conformal inference (Gibbs and Candès, 2021) over the last "
        f"{n_steps} development years, one year per step. For each year the "
        f"point model ({point}) is refitted on the earlier years and "
        f"{calibrated}. {SPLIT_METHOD} is the split conformal interval of that "
        "fit at the nominal level; aci_g starts at the nominal level and, after "
        "each year, adds g times the nominal miscoverage minus the miscoverage "
        "of the year to its working level. All methods share the point "
        "forecasts and calibration scores, so their differences come from the "
        "level alone. Mean coverage weights every year equally, pooled "
        "coverage every row. Deviation is the distance of the mean yearly "
        "miscoverage from alpha, and Bound is the guarantee of Gibbs and "
        "Candès on it, (max(a1, 1 - a1) + g) / (g T) with a1 the initial level "
        "and T the number of years, which holds for any sequence of data but "
        "is loose over few years. Max and RMS deviation are the largest and "
        "the root mean square distance of the yearly coverage from the "
        "nominal level. Width log averages the bounded years on the "
        "log(1 + sales) scale; a working level at or below zero gives an "
        "unbounded interval, and one at or above one an empty set.",
        markdown_table(_adaptive_summary_table(results)),
        "### Coverage by release year",
        markdown_table(adaptive_pivot(table, "coverage")),
    ]
    adaptive = table[table[METHOD_COLUMN] != SPLIT_METHOD]
    if len(adaptive):
        sections += [
            "### Working level by release year",
            "Level used for the intervals of each year, before its update.",
            markdown_table(adaptive_pivot(adaptive, "level")),
        ]
    return sections


def adaptive_record(results: Mapping[str, AdaptiveConformalResult]) -> dict[str, Any]:
    """Collect the year-by-year adaptive conformal results in a JSON-ready dict."""
    first = next(iter(results.values()))
    return to_jsonable(
        {
            "alpha": first.alpha,
            "initial": first.initial,
            "summary": adaptive_summary(results).reset_index().to_dict("records"),
            "per_year": adaptive_table(results).to_dict(orient="records"),
        }
    )


def _average_design(settings: Mapping[str, Any]) -> str:
    weights = "equal weights"
    if settings.get("average_weighting") == "stacked":
        weights = (
            "simplex weights that minimize the CRPS on the grid over out-of-fold "
            f"quantiles of the latest {settings.get('average_inner_folds')} "
            "training years"
        )
    return f" (components: {', '.join(settings['average_components'])}; {weights})"


def _interval_design(metadata: Mapping[str, Any], methods: list[str]) -> list[str]:
    settings = metadata.get("config", {}).get("intervals", {})
    lines = []
    for method in methods:
        summary = METHOD_SUMMARIES.get(method, "")
        if method == "conformal" and settings.get("point_model"):
            summary += f" (point model: {settings['point_model']})"
        if method == "mondrian" and settings.get("point_model"):
            columns = ", ".join(settings.get("mondrian_by") or ())
            summary += (
                f" (point model: {settings['point_model']}; categories: {columns}; "
                f"at least {settings.get('min_group_size')} calibration rows per "
                "category, the pooled quantile otherwise)"
            )
        if method in SCALE_MODEL_METHODS and settings.get("point_model"):
            folds = settings.get("scale_folds")
            residuals = (
                f"absolute residuals cross-fitted over {folds} title folds"
                if folds
                else "in-sample absolute residuals"
            )
            if method != "normalized" or settings.get("scale_link") == LOG_LINK:
                residuals = f"the log of the {residuals}"
            summary += (
                f" (point model: {settings['point_model']}; scale model: "
                f"{settings.get('scale_model')}, fitted on {residuals}; scale "
                f"floored at {settings.get('scale_floor')} times the mean "
                "absolute residual)"
            )
        if method == "conformal_distribution" and settings.get("point_model"):
            scaled = settings.get("conformal_distribution_scaled", True)
            scale = "unscaled residuals"
            if scaled:
                link = settings.get("scale_link", IDENTITY_LINK)
                scale = (
                    "residuals divided by the scale model "
                    f"{settings.get('scale_model')} with {link} link"
                )
            summary += f" (point model: {settings['point_model']}; {scale})"
        if method == "recalibrated" and settings.get("recalibration_base"):
            summary += f" (base distribution: {settings['recalibration_base']})"
        if method == "quantile_average" and settings.get("average_components"):
            summary += _average_design(settings)
        if method == "mlp_mixture" and settings.get("mixture_components"):
            summary += (
                f" ({settings['mixture_components']} components, scales floored "
                f"at {settings.get('mixture_min_scale')})"
            )
        if method in (
            "quantile_grid",
            "mlp_quantile_grid",
            "mlp_mixture",
            "recalibrated",
            "conformal_distribution",
            "quantile_average",
        ) and settings.get("n_levels"):
            n_levels = settings["n_levels"]
            summary += f" ({n_levels} levels k / {n_levels + 1})"
        if method == "weighted" and settings.get("point_model"):
            columns = ", ".join(
                [
                    *(settings.get("weighted_categorical") or ()),
                    *(settings.get("weighted_numeric") or ()),
                ]
            )
            summary += (
                f" (point model: {settings['point_model']}; logistic regression "
                f"with C = {settings.get('weighted_C')} on {columns}; "
                f"probabilities clipped at {settings.get('weighted_clip')}; "
                f"batches under {settings.get('weighted_min_batch')} rows "
                "weighted equally)"
            )
        lines.append(f"- {method}: {summary}" if summary else f"- {method}")
    if settings.get("calibration_years"):
        lines.append(
            f"- Calibration set: the last {settings['calibration_years']} release "
            "years of each training window, titles with calibration rows purged "
            "from the rest"
        )
    return lines


def _bin_label(lower: float, upper: float) -> str:
    return f"[{lower:g}, {upper:g}]" if upper >= 1.0 else f"[{lower:g}, {upper:g})"


def pit_summary(table: pd.DataFrame, statistic: str = "chi_square") -> pd.DataFrame:
    """Arrange stacked PIT histograms with one row per method.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`vgsales.evaluation.interval_cv.pit_table` or
        :func:`vgsales.evaluation.interval_cv.distribution_pit_table`.
    statistic : str, default "chi_square"
        Name of the column that holds the test statistic.

    Returns
    -------
    pandas.DataFrame
        Indexed by method, followed by the row ``expected``; one share
        column per bin, labelled by its levels, and the columns
        ``statistic`` and ``p_value`` (NaN for ``expected``).
    """
    labels = [
        _bin_label(lo, hi)
        for lo, hi in zip(table["lower"], table["upper"], strict=True)
    ]
    frame = table.assign(bin=labels)
    order = list(dict.fromkeys(labels))
    shares = frame.pivot(index="method", columns="bin", values="share")
    methods = list(dict.fromkeys(frame["method"]))
    out = shares.loc[methods, order]
    tests = frame.drop_duplicates("method").set_index("method")
    out[statistic] = tests.loc[methods, "statistic"]
    out["p_value"] = tests.loc[methods, "p_value"]
    first = frame[frame["method"] == methods[0]]
    expected = dict(zip(first["bin"], first["expected"], strict=True))
    out.loc["expected"] = [*(expected[label] for label in order), np.nan, np.nan]
    out.index.name = "method"
    out.columns.name = None
    return out


def _pit_markdown(
    summary: pd.DataFrame, label: str = "Chi-square", fmt: str = "{:.1f}"
) -> pd.DataFrame:
    out = pd.DataFrame(index=summary.index)
    for column in summary.columns[:-2]:
        out[column] = [f"{v:.3f}" for v in summary[column]]
    test = summary.columns[-2]
    out[label] = ["" if np.isnan(v) else fmt.format(v) for v in summary[test]]
    out["p-value"] = ["" if np.isnan(v) else f"{v:.3g}" for v in summary["p_value"]]
    out = out.rename(index={"expected": "Expected"})
    return out


def interval_markdown(
    results: Mapping[str, IntervalCVResult],
    by_year: pd.DataFrame,
    by_genre: pd.DataFrame,
    metadata: Mapping[str, Any] | None = None,
    by_generation: pd.DataFrame | None = None,
    adaptive: Mapping[str, AdaptiveConformalResult] | None = None,
    by_forecast: pd.DataFrame | None = None,
    backtests: pd.DataFrame | None = None,
    model_set: ModelConfidenceSet | None = None,
    scale_links: ScaleLinkComparison | None = None,
) -> str:
    """Render the interval comparison as a markdown document.

    Parameters
    ----------
    results : mapping of str to IntervalCVResult
        Results keyed by method name, computed on the same folds.
    by_year, by_genre : pandas.DataFrame
        Outputs of :func:`vgsales.evaluation.coverage.coverage_table` with
        ``release_year`` and ``genre`` labels.
    metadata : mapping, optional
        Keys ``source``, ``version``, ``created``, ``config``, ``dataset``,
        ``skipped_models`` and ``figure`` as written by the command line.
    by_generation : pandas.DataFrame, optional
        Coverage table with ``platform_generation`` labels.
    adaptive : mapping of str to AdaptiveConformalResult, optional
        Year-by-year adaptive and split conformal intervals from
        :func:`vgsales.evaluation.adaptive.compare_adaptive`.
    by_forecast : pandas.DataFrame, optional
        Coverage by bins of the point forecast from
        :func:`vgsales.evaluation.coverage.coverage_by_forecast`.
    backtests : pandas.DataFrame, optional
        Backtests of the pooled out-of-fold misses from
        :func:`vgsales.evaluation.backtest.backtest_table`.
    model_set : ModelConfidenceSet, optional
        Model confidence set of the methods by their interval scores.
    scale_links : ScaleLinkComparison, optional
        Comparison of the links of the scale model from
        :func:`vgsales.evaluation.scale_links.compare_scale_links`.

    Returns
    -------
    str
        Markdown document.
    """
    if not results:
        raise ValueError("results must not be empty")
    metadata = metadata or {}
    first = next(iter(results.values()))
    nominal = 1.0 - first.alpha
    sections = [
        "# Prediction interval comparison",
        "\n".join(_source_lines(metadata)),
        "## Methods",
        f"Central intervals at the nominal level {nominal:.0%} "
        f"(alpha = {first.alpha:g}).",
        "\n".join(_interval_design(metadata, list(results))),
        "## Folds",
        "Expanding window over release years. Training rows whose title has "
        "rows in the validation block are purged.",
        markdown_table(_fold_table(first.per_fold), index=False),
        "## Scores",
        "Coverage is the share of observed sales inside their interval, given "
        "as the mean and sample standard deviation across folds and pooled "
        "over all out-of-fold rows; Below and Above are the shares under and "
        "over the interval. Width log is the mean width on the log(1 + sales) "
        "scale. The interval score (Gneiting and Raftery, 2007) adds to the "
        "width a penalty of 2/alpha times the distance of each miss; it is "
        "given on the log(1 + sales) scale and in millions of units, and lower "
        "is better. CRPS3 approximates the continuous ranked probability score "
        "by the three quantiles of each method, the interval bounds and the "
        "point prediction taken as the median; it equals the weighted interval "
        "score with one interval (Bracher et al., 2021), which adds the "
        "absolute error of the median to the interval score. RMSLE scores the "
        "point prediction of each method. Methods are sorted by pooled "
        "interval score on the log scale.",
        markdown_table(_interval_score_table(results)),
        *([] if model_set is None else _model_set_section(model_set, "methods")),
        "## Probabilistic calibration",
        "Probability integral transform (PIT) of the pooled out-of-fold rows. "
        "The three quantiles of a row divide the levels into four bins, and "
        "each column gives the share of observations in a bin; under "
        "calibration the shares equal the widths of the bins (Expected row). "
        "Too many observations in the outer bins mean that the intervals are "
        "too narrow; unequal shares in the middle bins mean that the median "
        "is biased. Pearson's chi-square statistic has 3 degrees of freedom. "
        "It treats rows as independent, which titles of one release year are "
        "not, so the p-value is approximate.",
        markdown_table(_pit_markdown(pit_summary(pit_table(results)))),
    ]
    distribution = distribution_pit_table(results)
    if distribution is not None:
        summary = pit_summary(distribution, statistic="ks")
        sections += [
            "## Predictive distributions",
            "Methods that give a Gaussian or Student-t predictive distribution "
            "of log(1 + sales) are also scored by its continuous ranked "
            "probability score in closed form (CRPS log above; Gneiting et al., "
            "2005; Jordan et al., 2019). It scores the whole distribution, so "
            "it is comparable between these methods but not with CRPS3. The "
            "table gives the "
            "continuous PIT, the predictive distribution function evaluated "
            "at the observation, of the pooled out-of-fold rows on ten equal "
            "bins, and the one-sample Kolmogorov-Smirnov test of uniformity. "
            "A U shape means that the distributions are too narrow, a hump "
            "that they are too wide and a slope that they are biased. The "
            "conformal predictive distribution has no closed-form CRPS and is "
            "scored on the grid below; its PIT is randomized between "
            "calibration residuals and is exactly uniform when the calibration "
            "and forecast years are exchangeable, so a departure measures the "
            "shift between them. The test treats rows as independent, so the "
            "p-value is approximate.",
            markdown_table(_pit_markdown(summary, "KS statistic", "{:.3f}")),
        ]
    sections += _grid_section(results)
    for heading, text, rows in diagnostic_sections(results):
        sections += [f"## {heading}", *([text] if text else [])]
        sections.append(_diagnostic_markdown(rows))
    if scale_links is not None:
        sections += _scale_link_section(scale_links)
    sections += [
        "## Coverage by release year",
        "Out-of-fold coverage of each validation year. Rows of one release "
        "year are scored by the fold that validates it.",
        markdown_table(coverage_pivot(by_year, "release_year")),
        "## Coverage by genre",
        "Out-of-fold coverage pooled over the validation years. Wilson "
        "intervals of each group are in the JSON report.",
        markdown_table(coverage_pivot(by_genre, "genre")),
    ]
    if by_generation is not None:
        sections += [
            "## Coverage by console generation",
            "Out-of-fold coverage pooled over the validation years, by the "
            "console generation of the release; other holds PC and consoles "
            "without a generation.",
            markdown_table(coverage_pivot(by_generation, "platform_generation")),
        ]
    if by_forecast is not None:
        sections += _forecast_section(by_forecast, first.alpha)
    if backtests is not None:
        sections += _backtest_section(backtests, first.alpha)
    if adaptive:
        sections += _adaptive_section(adaptive, metadata)
    figure = metadata.get("figure")
    if figure:
        sections += [
            "## Reliability figure",
            f"![Coverage by release year and genre]({figure})",
        ]
    return "\n\n".join(sections) + "\n"


def _bootstrap_p(value: float, n_resamples: int) -> str:
    if np.isnan(value):
        return ""
    # A share of zero only bounds the p-value by the number of replicates.
    return f"{value:.3g}" if value > 0.0 else f"< {1 / n_resamples:.2g}"


def _scale_link_section(comparison: ScaleLinkComparison) -> list[str]:
    summary = comparison.summary()
    table = summary.reset_index()
    scores = pd.DataFrame(
        {
            "Method": table["method"],
            "Link": table["link"],
            "Coverage": table["coverage"],
            "Coverage spread": table["coverage_spread"],
            "Width log": table["width_log"],
            "Interval score log": table["interval_score_log"],
            "CRPS3 log": table["crps3_log"],
            "CRPS grid log": [
                "n/a" if np.isnan(v) else f"{v:.4f}" for v in table["crps_grid_log"]
            ],
            "At the floor": [f"{v:.1%}" for v in table["floored_share"]],
            "At the floor, top scores": [
                f"{v:.1%}" for v in table["top_floored_share"]
            ],
            "In set": ["yes" if v else "no" for v in table["in_set"]],
        }
    )
    tests = comparison.paired_tests().reset_index()
    level = next(iter(comparison.model_sets.values()))
    names = {
        "interval_score_log": "Interval score log",
        "crps3_log": "CRPS3 log",
        "crps_grid_log": "CRPS grid log",
    }
    paired = pd.DataFrame(
        {
            "Method": tests["method"],
            "Score": tests["score"].map(names),
            "Median difference": tests["median_diff"],
            "Folds better": [
                f"{better}/{n}"
                for better, n in zip(tests["n_better"], tests["n_folds"], strict=True)
            ],
            "p (folds)": [f"{v:.3g}" for v in tests["p_value"]],
            "p (titles)": [
                _bootstrap_p(v, level.n_resamples) for v in tests["p_titles"]
            ],
        }
    )
    return [
        "## Link of the scale model",
        "The methods that divide residuals by a fitted scale are refitted with "
        "both links on the same folds. With the identity link the scale model "
        "is a regression on the absolute residuals and its prediction is raised "
        "to the floor where it falls below; with the log link it is a "
        "regression on their logarithm. Coverage spread is the largest minus the "
        f"smallest coverage over {comparison.n_bins} bins of the point forecast. "
        "The shares at the floor are fold means over the validation rows and "
        "over the largest tenth of the calibration scores; when the second is "
        "high, the conformal quantile rests on residuals divided by the floor. "
        f"In set marks the links of the {1.0 - level.alpha:.0%} model confidence "
        "set by the interval score.",
        markdown_table(scores, index=False),
        "Differences are the log link minus the identity link, so negative "
        "values favour the log link. p (folds) is the signed-rank test of the "
        f"fold scores, whose smallest attainable value is {tests['p_min'].min():.4g}, "
        f"and p (titles) the bootstrap test over {level.n_groups} title groups, "
        "which does not describe changes between release years.",
        markdown_table(paired, index=False),
    ]


def scale_link_record(comparison: ScaleLinkComparison) -> dict[str, Any]:
    """Collect the comparison of the scale links in a JSON-ready dict."""
    return to_jsonable(
        {
            "n_bins": comparison.n_bins,
            "summary": comparison.summary().reset_index().to_dict("records"),
            "paired_tests": comparison.paired_tests().reset_index().to_dict("records"),
            "model_sets": {
                method: model_set_record(model_set)
                for method, model_set in comparison.model_sets.items()
            },
        }
    )


def _forecast_section(by_forecast: pd.DataFrame, alpha: float) -> list[str]:
    n_bins = by_forecast[FORECAST_BIN].nunique()
    table = pd.DataFrame(
        {
            "Method": by_forecast[METHOD_COLUMN],
            "Bin": by_forecast[FORECAST_BIN].astype(int),
            "Forecast range": [
                f"{low:.3f} to {high:.3f}"
                for low, high in zip(
                    by_forecast["forecast_low"],
                    by_forecast["forecast_high"],
                    strict=True,
                )
            ],
            "n": by_forecast["n"].astype(int),
            "Coverage (95% CI)": [
                f"{c:.3f} ({lo:.3f}, {hi:.3f})"
                for c, lo, hi in zip(
                    by_forecast["coverage"],
                    by_forecast["coverage_low"],
                    by_forecast["coverage_high"],
                    strict=True,
                )
            ],
            "Below": by_forecast["below"],
            "Above": by_forecast["above"],
            "Width log": by_forecast["width_log"],
            "Interval score log": by_forecast["interval_score_log"],
        }
    )
    tests = coverage_homogeneity(by_forecast, alpha)
    summary = pd.DataFrame(
        {
            "Chi-square": [f"{v:.1f}" for v in tests["statistic"]],
            "dof": tests["dof"].astype(int),
            "p-value": [f"{v:.3g}" for v in tests["p_value"]],
            "Spread": tests["spread"],
            "Max deviation": tests["max_deviation"],
        },
        index=tests.index.rename("Method"),
    )
    return [
        "## Coverage by forecast range",
        f"The out-of-fold rows of each method are split into {n_bins} bins of "
        "equal size by the method's own point forecast, numbered from the "
        "lowest; the forecast range is in millions of units. Pooled coverage "
        "can be close to the nominal level while the intervals are too "
        "narrow for small releases and too wide for large ones, when the "
        "spread of the errors on the log(1 + sales) scale depends on the "
        "size of the release. Below and Above are the shares under and over "
        "the interval, and Width log and Interval score log are means on the "
        "log(1 + sales) scale. Coverage intervals are Wilson intervals.",
        markdown_table(table, float_format="{:.3f}", index=False),
        "Pearson's chi-square test of independence between coverage and bin "
        f"tests equal coverage across bins, with {n_bins - 1} degrees of "
        "freedom. It treats rows as independent, which titles of one release "
        "year are not, so the p-value is approximate. Spread is the largest "
        "minus the smallest bin coverage, and Max deviation the largest "
        "distance of a bin coverage from the nominal level.",
        markdown_table(summary, float_format="{:.3f}"),
    ]


def _backtest_markdown(table: pd.DataFrame, label: str) -> str:
    rows = pd.DataFrame(index=table.index.rename(label))
    rows["Releases"] = table["n"].astype(int)
    rows["Misses"] = table["misses"].astype(int)
    rows["Miss rate"] = [f"{v:.3f}" for v in table["miss_rate"]]
    for test in ("uc", "ind", "cc"):
        rows[f"LR {test}"] = [f"{v:.2f}" for v in table[f"lr_{test}"]]
        rows[f"p {test}"] = [f"{v:.3g}" for v in table[f"p_{test}"]]
    for column in ("pi_01", "pi_11"):
        rows[column.replace("_", " ")] = [
            "n/a" if np.isnan(v) else f"{v:.3f}" for v in table[column]
        ]
    return markdown_table(rows)


_BACKTEST_TESTS: Final = (
    "LR uc is the proportion-of-failures statistic of Kupiec (1995) for a miss "
    "rate of alpha = {alpha:g}, with 1 degree of freedom. LR ind is the "
    "statistic of Christoffersen (1998) for independent misses against a "
    "first-order Markov chain, with 1 degree of freedom, and LR cc tests both "
    "properties jointly, with 2. pi 01 and pi 11 are the miss rates after a hit "
    "and after a miss; pi 11 above pi 01 means that misses cluster in time, as "
    "they do when the releases of a period share market conditions that the "
    "features do not describe. The distributions are asymptotic, and the "
    "independence test has little power against weak clustering at these "
    "sample sizes."
)


def _backtest_section(backtests: pd.DataFrame, alpha: float) -> list[str]:
    return [
        "## Backtests of interval misses",
        "The pooled out-of-fold rows of each method are put in order of release "
        "month, with the releases of one month in a random order drawn with the "
        "configured seed, since the extract is sorted by sales. A row is a miss "
        "when its observed sales lie outside its interval. "
        + _BACKTEST_TESTS.format(alpha=alpha)
        + " The rows of one validation year are forecast by the model of one "
        "fold, so a fold whose model is biased also produces a run of misses.",
        _backtest_markdown(backtests, "Method"),
    ]


def _grid_section(results: Mapping[str, IntervalCVResult]) -> list[str]:
    table = grid_pit_table(results)
    if table is None:
        return []
    n_levels = len(next(r.grid_levels for r in results.values() if r.has_grid))
    summary = pit_summary(table)
    # Grid bins are narrow, so shares are given in percent and bins by number.
    shares = summary.iloc[:, :-2] * 100.0
    out = pd.DataFrame(index=summary.index)
    for k, column in enumerate(shares.columns, start=1):
        out[str(k)] = [f"{v:.1f}" for v in shares[column]]
    out["Chi-square"] = [
        "" if np.isnan(v) else f"{v:.1f}" for v in summary["chi_square"]
    ]
    out["p-value"] = ["" if np.isnan(v) else f"{v:.3g}" for v in summary["p_value"]]
    out = out.rename(index={"expected": "Expected"})
    return [
        "## Quantile grid",
        f"Predictive distributions are also scored on the grid of {n_levels} "
        f"levels k / {n_levels + 1}: by the mean pinball loss over the grid, "
        "which approximates the CRPS (CRPS grid, on the log(1 + sales) scale "
        "and in millions of units), and by the PIT binned between consecutive "
        "grid quantiles. Quantile regression on the grid is scored on its own "
        "quantiles and the Gaussian and Student-t distributions on theirs, so "
        "the CRPS grid "
        "columns compare the two on equal terms. The table gives the share of "
        f"observations, in percent, in each of the {n_levels + 1} bins, "
        "numbered from the lowest; under calibration every bin holds "
        f"{100 / (n_levels + 1):.1f} percent. Pearson's chi-square statistic "
        f"has {n_levels} degrees of freedom and treats rows as independent.",
        markdown_table(out),
        "### Tails and centre",
        "Quantile-weighted CRPS on the grid (Gneiting and Ranjan, 2011), "
        "pooled over the out-of-fold rows. The pinball loss at level t is "
        "weighted by (1 - t)^2 for the lower tail, t (1 - t) for the centre "
        "and t^2 for the upper tail. The scores remain proper, unlike a score "
        "restricted to the releases that sold most, and the lower tail, the "
        "upper tail and twice the centre add up to the CRPS grid. Upper tail "
        "is the score for questions about large sales. The shares divide the "
        "three parts by the CRPS grid on the log(1 + sales) scale. Lower is "
        "better for the scores; the shares only locate the loss.",
        markdown_table(_weighted_markdown(weighted_grid_table(results))),
    ]


def _weighted_markdown(table: pd.DataFrame) -> pd.DataFrame:
    labels = {"lower": "Lower tail", "center": "Centre", "upper": "Upper tail"}
    out = pd.DataFrame(index=table.index.rename("Method"))
    for suffix, unit in (("_log", " log"), ("", "")):
        for emphasis, label in labels.items():
            out[f"{label}{unit}"] = table[f"crps_grid_{emphasis}{suffix}"]
    for emphasis, label in labels.items():
        out[f"{label} share"] = [f"{v:.1%}" for v in table[f"{emphasis}_share"]]
    return out


def interval_record(
    results: Mapping[str, IntervalCVResult],
    by_year: pd.DataFrame,
    by_genre: pd.DataFrame,
    metadata: Mapping[str, Any] | None = None,
    by_generation: pd.DataFrame | None = None,
    adaptive: Mapping[str, AdaptiveConformalResult] | None = None,
    by_forecast: pd.DataFrame | None = None,
    backtests: pd.DataFrame | None = None,
    model_set: ModelConfidenceSet | None = None,
    scale_links: ScaleLinkComparison | None = None,
) -> dict[str, Any]:
    """Collect metadata, interval scores and coverage tables in a JSON-ready dict."""
    methods = {
        name: {
            "alpha": result.alpha,
            "summary": result.summary().to_dict(orient="index"),
            "per_fold": result.per_fold.to_dict(orient="records"),
            "diagnostics": list(result.diagnostics),
            "pit": {
                "histogram": result.pit_histogram().to_dict(orient="records"),
                "test": result.pit_test(),
            },
        }
        for name, result in results.items()
    }
    for name, result in results.items():
        if result.has_continuous_pit:
            histogram = result.distribution_pit_histogram()
            methods[name]["distribution_pit"] = {
                "histogram": histogram.to_dict(orient="records"),
                "test": {
                    "name": "kolmogorov_smirnov",
                    **result.distribution_pit_test(),
                },
            }
        if result.has_grid:
            methods[name]["grid_pit"] = {
                "levels": list(result.grid_levels),
                "histogram": result.grid_pit_histogram().to_dict(orient="records"),
                "test": {"name": "chi_square", **result.grid_pit_test()},
            }
    record = {
        "metadata": dict(metadata or {}),
        "methods": methods,
        "coverage_by_release_year": by_year.to_dict(orient="records"),
        "coverage_by_genre": by_genre.to_dict(orient="records"),
    }
    if by_generation is not None:
        record["coverage_by_generation"] = by_generation.to_dict(orient="records")
    if by_forecast is not None:
        alpha = next(iter(results.values())).alpha
        tests = coverage_homogeneity(by_forecast, alpha).reset_index()
        record["coverage_by_forecast"] = {
            "bins": by_forecast.to_dict(orient="records"),
            "tests": tests.to_dict(orient="records"),
        }
    if backtests is not None:
        record["backtests"] = backtests.reset_index().to_dict(orient="records")
    if model_set is not None:
        record["model_set"] = model_set_record(model_set)
    if scale_links is not None:
        record["scale_links"] = scale_link_record(scale_links)
    if adaptive:
        record["adaptive"] = adaptive_record(adaptive)
    return to_jsonable(record)


def write_interval_report(
    results: Mapping[str, IntervalCVResult],
    by_year: pd.DataFrame,
    by_genre: pd.DataFrame,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
    by_generation: pd.DataFrame | None = None,
    adaptive: Mapping[str, AdaptiveConformalResult] | None = None,
    by_forecast: pd.DataFrame | None = None,
    backtests: pd.DataFrame | None = None,
    model_set: ModelConfidenceSet | None = None,
    scale_links: ScaleLinkComparison | None = None,
) -> tuple[Path, Path]:
    """Write ``interval_metrics.json`` and ``interval_comparison.md``.

    ``by_generation`` adds the coverage by console generation to both files,
    ``adaptive`` the year-by-year adaptive conformal results,
    ``by_forecast`` the coverage by bins of the point forecast with the test
    of equal coverage across bins, ``backtests`` the Kupiec and
    Christoffersen tests of the pooled out-of-fold misses, ``model_set``
    the model confidence set of the methods and ``scale_links`` the
    comparison of the links of the scale model.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    extras = (by_generation, adaptive, by_forecast, backtests, model_set, scale_links)
    record = interval_record(results, by_year, by_genre, metadata, *extras)
    json_path = _write(directory / INTERVALS_JSON, _dump(record))
    markdown = interval_markdown(results, by_year, by_genre, metadata, *extras)
    md_path = _write(directory / INTERVALS_MARKDOWN, markdown)
    return json_path, md_path


SLATE_JSON: Final = "slate_forecasts.json"
SLATE_MARKDOWN: Final = "slate_forecasts.md"
_SLATE_NAMES: Final = {"independent": "Independent", "year_effect": "Year effect"}


def _slate_summary_table(evaluation: SlateEvaluation) -> pd.DataFrame:
    summary = evaluation.summary()
    out = pd.DataFrame(index=[_SLATE_NAMES[m] for m in summary.index])
    out.index.name = "Method"
    out["Slates"] = summary["n_slates"].to_numpy()
    out["Covered"] = summary["covered"].to_numpy()
    out["Coverage (95% CI)"] = [
        f"{c:.2f} ({lo:.2f}, {hi:.2f})"
        for c, lo, hi in zip(
            summary["coverage"],
            summary["coverage_low"],
            summary["coverage_high"],
            strict=True,
        )
    ]
    columns = {
        "below": "Below",
        "above": "Above",
        "width_log": "Width log",
        "interval_score_log": "Interval score log",
        "crps_log": "CRPS log",
        "mean_pit": "Mean PIT",
        "mean_log_ratio": "Mean log ratio",
    }
    for column, label in columns.items():
        out[label] = summary[column].to_numpy()
    return out


def _slate_effect_table(evaluation: SlateEvaluation) -> pd.DataFrame:
    effects = evaluation.year_effects.merge(evaluation.folds, on="fold")
    last = effects["train_end"]
    return pd.DataFrame(
        {
            "fold": effects["fold"],
            "validation years": _year_range(effects["val_start"], effects["val_end"]),
            "residual years": _year_range(effects["first_year"], last),
            "years": effects["n_years"],
            "variance": effects["variance"],
            "sd": effects["std"],
        }
    )


def _slate_rows(evaluation: SlateEvaluation) -> pd.DataFrame:
    table = evaluation.per_slate
    return pd.DataFrame(
        {
            "Year": table["release_year"],
            "Method": table["method"].map(_SLATE_NAMES),
            "Releases": table["n_releases"],
            "Observed": table["observed"],
            "Median": table["median"],
            "Interval": [
                f"{lo:.3f} to {hi:.3f}"
                for lo, hi in zip(table["lower"], table["upper"], strict=True)
            ],
            "Covered": ["yes" if c else "no" for c in table["covered"]],
            "PIT": table["pit"],
            "Interval score log": table["interval_score_log"],
        }
    )


def _slate_test_table(evaluation: SlateEvaluation) -> pd.DataFrame:
    tests = evaluation.paired_tests()
    out = pd.DataFrame(
        index=tests.index.map(
            {"interval_score_log": "Interval score log", "crps_log": "CRPS log"}
        )
    )
    out.index.name = "Score"
    out["Mean difference"] = [f"{v:.4f}" for v in tests["mean_diff"]]
    out["Year effect lower"] = [
        f"{b} of {n}" for b, n in zip(tests["n_better"], tests["n_slates"], strict=True)
    ]
    out["W+"] = [f"{v:g}" for v in tests["statistic"]]
    out["p-value"] = [f"{v:.3g}" for v in tests["p_value"]]
    out["Smallest p-value"] = [f"{v:.3g}" for v in tests["p_min"]]
    return out


def slate_markdown(
    evaluation: SlateEvaluation, metadata: Mapping[str, Any] | None = None
) -> str:
    """Render the slate forecasts and their scores as a markdown document.

    Parameters
    ----------
    evaluation : SlateEvaluation
        Output of :func:`vgsales.evaluation.slate.evaluate_slates`.
    metadata : mapping, optional
        As for :func:`interval_markdown`.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    config = metadata.get("config", {})
    intervals = config.get("intervals", {})
    settings = config.get("slate", {})
    point = intervals.get("point_model", "the point model")
    scale = intervals.get("scale_model", "the scale model")
    years = settings.get("year_effect_years")
    latest = f"latest {years} training years" if years else "latest training years"
    nominal = 1.0 - evaluation.alpha
    sections = [
        "# Slate forecasts",
        "\n".join(_source_lines(metadata, scores=False)),
        "## Design",
        "The releases of each validation year of the expanding-window folds "
        "form one slate. Its total in millions of units is drawn "
        f"{evaluation.n_draws} times from the Gaussian predictive distributions "
        f"of log(1 + sales) of its releases (point model: {point}; scale "
        f"model: {scale}), fitted on the training years of the fold. "
        "Independent draws the releases independently. Year effect adds a "
        "normal effect shared by the releases of the year: it leaves the "
        "distribution of every release unchanged and adds the covariance "
        "tau_i tau_j between two releases, with tau_i the smaller of the sd of "
        "the year effect and the predictive sd of release i. Both forecasts "
        "use the same random draws, so their differences come from the year "
        f"effect alone. Intervals are central {nominal:.0%} intervals of the "
        "draws; draws below zero sales are raised to zero.",
        "## Folds",
        markdown_table(_fold_table(evaluation.folds), index=False),
        "## Year effect",
        "Variance of the year effect estimated in every fold from the "
        f"out-of-sample residuals of {point} on the {latest}, each year "
        "predicted by a fit on strictly earlier years. The estimate is the "
        "mean over years of the squared mean residual minus its sampling "
        "variance, truncated at zero, so it counts a bias of the point model "
        "that persists across years as shared error.",
        markdown_table(_slate_effect_table(evaluation), index=False),
        "## Scores",
        "Coverage is the share of slates whose observed total lies in its "
        "interval, with the Wilson interval; there is one slate per validation "
        "year, so it rests on few slates. Below and Above are the shares "
        "under and over the interval. Width log, Interval score log "
        "(Gneiting and Raftery, 2007) and CRPS log are computed on the "
        "log(1 + total) scale, which keeps slates of different size "
        "comparable, and averaged over slates; lower is better. The PIT is "
        "the share of draws below the observed total, 0.5 on average for "
        "calibrated forecasts. The log ratio is log(1 + observed) minus "
        "log(1 + median forecast).",
        markdown_table(_slate_summary_table(evaluation), float_format="{:.3f}"),
        "## Paired comparison",
        "Differences of the per-slate scores, year effect minus independent, "
        "with the two-sided Wilcoxon signed-rank test. A negative mean "
        "difference favours the year effect. The slates of an expanding window "
        "share training rows, so the test is descriptive.",
        markdown_table(_slate_test_table(evaluation)),
        "## Slates",
        markdown_table(_slate_rows(evaluation), float_format="{:.3f}", index=False),
    ]
    return "\n\n".join(sections) + "\n"


def slate_record(
    evaluation: SlateEvaluation, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Collect the slate forecasts and their scores in a JSON-ready dict."""
    return to_jsonable(
        {
            "metadata": dict(metadata or {}),
            "alpha": evaluation.alpha,
            "n_draws": evaluation.n_draws,
            "methods": list(SLATE_METHODS),
            "folds": evaluation.folds.to_dict(orient="records"),
            "year_effects": evaluation.year_effects.to_dict(orient="records"),
            "summary": evaluation.summary().reset_index().to_dict(orient="records"),
            "paired_tests": evaluation.paired_tests()
            .reset_index()
            .to_dict(orient="records"),
            "slates": evaluation.per_slate.to_dict(orient="records"),
        }
    )


def write_slate_report(
    evaluation: SlateEvaluation,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``slate_forecasts.json`` and ``slate_forecasts.md``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    json_path = _write(
        directory / SLATE_JSON, _dump(slate_record(evaluation, metadata))
    )
    md_path = _write(directory / SLATE_MARKDOWN, slate_markdown(evaluation, metadata))
    return json_path, md_path


DECISION_JSON: Final = "decision_costs.json"
DECISION_MARKDOWN: Final = "decision_costs.md"


def _decision_cost_table(evaluation: DecisionEvaluation) -> pd.DataFrame:
    summary = evaluation.summary().reset_index()
    return pd.DataFrame(
        {
            "Fractile": [f"{t:.3f}" for t in summary["fractile"]],
            "Rule": summary["rule"].to_numpy(),
            "Releases": summary["n"].to_numpy(),
            "Mean cost": summary["cost"].to_numpy(),
            "Fold mean cost": summary["fold_cost"].to_numpy(),
            "Relative cost": summary["relative_cost"].to_numpy(),
            "In stock": summary["in_stock"].to_numpy(),
            "Quantity / demand": summary["quantity_ratio"].to_numpy(),
        }
    )


def _decision_test_table(evaluation: DecisionEvaluation) -> pd.DataFrame:
    tests = evaluation.paired_tests().reset_index()
    return pd.DataFrame(
        {
            "Fractile": [f"{t:.3f}" for t in tests["fractile"]],
            "Rule": tests["rule"].to_numpy(),
            "Cheaper than point": [
                f"{b} of {n}"
                for b, n in zip(tests["n_better"], tests["n_folds"], strict=True)
            ],
            "Mean difference": tests["mean_diff"].to_numpy(),
            "W+": [f"{v:g}" for v in tests["statistic"]],
            "p-value": [f"{v:.3g}" for v in tests["p_value"]],
            "Smallest p-value": [f"{v:.3g}" for v in tests["p_min"]],
        }
    )


def _decision_cost_settings(evaluation: DecisionEvaluation) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Underage cost": [f"{c:g}" for c in evaluation.underage_costs],
            "Overage cost": f"{evaluation.overage_cost:g}",
            "Critical fractile": [f"{t:.3f}" for t in evaluation.fractiles],
        }
    )


def _decision_markup_table(evaluation: DecisionEvaluation) -> pd.DataFrame:
    markups = evaluation.markups
    table = markups.pivot(index=FOLD_KEYS[0], columns="fractile", values="markup")
    table.columns = [f"markup at {t:.3f}" for t in table.columns]
    sizes = markups.groupby(FOLD_KEYS[0])["n_calibration"].first()
    table.insert(0, "calibration rows", sizes.loc[table.index].to_numpy())
    return table


def _murphy_markdown_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = summary.reset_index()

    def flag(values: pd.Series) -> list[str]:
        return ["yes" if value else "no" for value in values]

    return pd.DataFrame(
        {
            "Fractile": [f"{t:.3f}" for t in rows["fractile"]],
            "Rule": rows["rule"],
            "Below point": rows["share_below"],
            "Above point": rows["share_above"],
            "Dominates point": flag(rows["dominates_point"]),
            "Dominated by point": flag(rows["dominated_by_point"]),
        }
    )


def _murphy_section(
    evaluation: DecisionEvaluation, metadata: Mapping[str, Any]
) -> list[str]:
    sections = [
        "## Murphy diagrams",
        "The mean cost ranks the rules by one scoring function, the pinball "
        "loss in units. Every scoring function under which the quantile at the "
        "fractile is the optimal order is a mixture of elementary scores "
        "S(x, y) = (1{y < x} - tau)(1{theta < x} - 1{theta < y}) over "
        "thresholds theta (Ehm et al., 2016). The Murphy diagram plots the "
        "mean elementary score of each rule against theta; its area is the "
        "mean pinball loss, the mean cost divided by c_u + c_o. The table "
        f"gives, at each fractile, the shares of {evaluation.n_thresholds} "
        "thresholds spaced evenly in log(1 + theta) over the range of the "
        "quantities and the demand at which a rule scores below and above "
        "point. A rule dominates point when its curve lies on or below that of "
        "point at every threshold, checked exactly at the jumps of the curves; "
        "it then scores no worse under every such scoring function, on these "
        "releases. Curves that cross rank the rules differently for different "
        "cost structures. Dominance describes the sample; it is not a test.",
        markdown_table(
            _murphy_markdown_table(evaluation.murphy_summary()),
            float_format="{:.3f}",
            index=False,
        ),
    ]
    figure = metadata.get("figure")
    if figure:
        sections.append(f"![Murphy diagrams of the quantity rules]({figure})")
    return sections


def decision_markdown(
    evaluation: DecisionEvaluation, metadata: Mapping[str, Any] | None = None
) -> str:
    """Render the decision-based evaluation as a markdown document.

    Parameters
    ----------
    evaluation : DecisionEvaluation
        Output of :func:`vgsales.evaluation.decisions.evaluate_decisions`.
    metadata : mapping, optional
        As for :func:`interval_markdown`.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    intervals = metadata.get("config", {}).get("intervals", {})
    point = intervals.get("point_model", "the point model")
    scale = intervals.get("scale_model", "the scale model")
    years = intervals.get("calibration_years")
    latest = f"latest {years} training years" if years else "latest training years"
    distributions = ", ".join(r for r in evaluation.rules if r not in POINT_RULES)
    sections = [
        "# Decision costs",
        "\n".join(_source_lines(metadata, scores=False)),
        "## Design",
        "Every validation release of the expanding-window folds receives one "
        "quantity per rule and critical fractile. A quantity q for demand y "
        "(millions of units) costs c_u max(y - q, 0) + c_o max(q - y, 0); the "
        "expected cost under a predictive distribution is lowest at its "
        "quantile at the critical fractile c_u / (c_u + c_o). The "
        f"distributions ({distributions}; point model: {point}, scale model: "
        f"{scale}) order that quantile. point orders the point forecast of "
        f"{point} fitted on all training years, whatever the costs. "
        "point_markup raises that forecast by a markup on the log(1 + sales) "
        "scale, the one-sided conformal quantile at the fractile of the signed "
        f"residuals of the {latest}, predicted by the same model fitted on the "
        "earlier years. Quantities below zero are raised to zero.",
        markdown_table(_decision_cost_settings(evaluation), index=False),
        "## Folds",
        markdown_table(_fold_table(evaluation.folds), index=False),
        "## Costs",
        "Mean cost is the cost per release pooled over all validation "
        "releases, and Fold mean cost the mean over folds of the cost per "
        "release of each fold, with c_u and c_o as costs per million units. "
        "Relative "
        "cost divides the mean cost by that of point at the same fractile; "
        "below one the rule is cheaper. In stock is the share of releases with "
        "q at least y, which a calibrated quantile at the fractile matches; "
        "Quantity / demand is the total quantity over the total demand. Unit "
        "sales are heavy tailed, so a few large releases account for much of "
        "every mean cost.",
        markdown_table(_decision_cost_table(evaluation), index=False),
        "## Paired comparison",
        "Differences of the fold mean costs, rule minus point, with the "
        "two-sided Wilcoxon signed-rank test. A negative mean difference "
        "favours the rule. The folds of an expanding window share training "
        "rows, so the test is descriptive.",
        markdown_table(_decision_test_table(evaluation), index=False),
        "## Markups",
        "Markup of point_markup on the log(1 + sales) scale by fold, with the "
        "number of calibration residuals behind it.",
        markdown_table(_decision_markup_table(evaluation)),
        *_murphy_section(evaluation, metadata),
        "## References",
        "Arrow, K. J., Harris, T. and Marschak, J. (1951). Optimal inventory "
        "policy. Econometrica, 19(3), 250-272.\n\n"
        "Ehm, W., Gneiting, T., Jordan, A. and Krüger, F. (2016). Of quantiles "
        "and expectiles: consistent scoring functions, Choquet representations "
        "and forecast rankings. Journal of the Royal Statistical Society: "
        "Series B, 78(3), 505-562.\n\n"
        "Gneiting, T. (2011). Quantiles as optimal point forecasts. "
        "International Journal of Forecasting, 27(2), 197-207.",
    ]
    return "\n\n".join(sections) + "\n"


def decision_record(
    evaluation: DecisionEvaluation, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Collect the decision costs in a JSON-ready dict."""
    return to_jsonable(
        {
            "metadata": dict(metadata or {}),
            "rules": list(evaluation.rules),
            "underage_costs": list(evaluation.underage_costs),
            "overage_cost": evaluation.overage_cost,
            "fractiles": list(evaluation.fractiles),
            "folds": evaluation.folds.to_dict(orient="records"),
            "summary": evaluation.summary().reset_index().to_dict(orient="records"),
            "paired_tests": evaluation.paired_tests()
            .reset_index()
            .to_dict(orient="records"),
            "per_fold": evaluation.per_fold.to_dict(orient="records"),
            "markups": evaluation.markups.to_dict(orient="records"),
            "murphy": {
                "n_thresholds": evaluation.n_thresholds,
                "summary": evaluation.murphy_summary()
                .reset_index()
                .to_dict(orient="records"),
                "curves": evaluation.murphy_curves().to_dict(orient="records"),
            },
        }
    )


def write_decision_report(
    evaluation: DecisionEvaluation,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``decision_costs.json`` and ``decision_costs.md``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    json_path = _write(
        directory / DECISION_JSON, _dump(decision_record(evaluation, metadata))
    )
    md_path = _write(
        directory / DECISION_MARKDOWN, decision_markdown(evaluation, metadata)
    )
    return json_path, md_path


EVENT_JSON: Final = "event_forecasts.json"
EVENT_MARKDOWN: Final = "event_forecasts.md"


def _event_score_table(evaluation: EventEvaluation) -> pd.DataFrame:
    summary = evaluation.summary().reset_index()
    return pd.DataFrame(
        {
            "Sales above": [f"{t:g}M" for t in summary["threshold"]],
            "Method": summary["method"],
            "Releases": summary["n"],
            "Events": summary["events"],
            "Event rate": [f"{v:.4f}" for v in summary["event_rate"]],
            "Mean forecast": [f"{v:.4f}" for v in summary["mean_probability"]],
            "Brier": [f"{v:.5f}" for v in summary["brier"]],
            "Fold mean": [f"{v:.5f}" for v in summary["fold_brier"]],
            "Skill": ["n/a" if np.isnan(v) else f"{v:.3f}" for v in summary["skill"]],
            "Miscalibration": [f"{v:.5f}" for v in summary["miscalibration"]],
            "Discrimination": [f"{v:.5f}" for v in summary["discrimination"]],
            "Uncertainty": [f"{v:.5f}" for v in summary["uncertainty"]],
        }
    )


def _event_test_table(evaluation: EventEvaluation) -> pd.DataFrame:
    tests = evaluation.paired_tests().reset_index()
    return pd.DataFrame(
        {
            "Sales above": [f"{t:g}M" for t in tests["threshold"]],
            "Method": tests["method"],
            "Folds": tests["n_folds"],
            "Better folds": tests["n_better"],
            "Mean difference": [f"{v:.5f}" for v in tests["mean_diff"]],
            "W+": [f"{v:g}" for v in tests["statistic"]],
            "p-value": [f"{v:.4f}" for v in tests["p_value"]],
            "Smallest p-value": [f"{v:.4f}" for v in tests["p_min"]],
        }
    )


def _reliability_section(metadata: Mapping[str, Any]) -> list[str]:
    figure = metadata.get("figure")
    if not figure:
        return []
    settings = metadata.get("config", {}).get("events", {})
    level = settings.get("band_level")
    band = f"pointwise {level:.0%} range" if level else "pointwise range"
    return [
        "## Reliability diagrams",
        "Isotonic fit of the events on the forecast probabilities, which "
        "estimates the event probability given the forecast; a calibrated "
        "forecast lies on the diagonal, a curve below it means probabilities "
        f"that are too high. The band is the {band} of the fit when outcomes "
        f"are drawn from the forecasts ({settings.get('n_resamples')} resamples), "
        "so it shows the departures from the diagonal that sampling alone "
        "produces. It treats releases as independent and is too narrow when "
        "the releases of a year share shocks. Ticks at the bottom and the top "
        "mark the forecasts of the releases without and with the event.",
        f"![Reliability diagrams of the event forecasts]({figure})",
    ]


def _tail_fit_table(tails: TailEvaluation) -> pd.DataFrame:
    fits = tails.fits()
    return pd.DataFrame(
        {
            "Fold": fits["fold"],
            "Scores": fits["n"],
            "Excesses": fits["n_exceedances"],
            "Threshold": [f"{v:.3f}" for v in fits["threshold"]],
            "Largest": [f"{v:.3f}" for v in fits["maximum"]],
            "Shape (95% interval)": [
                f"{s:.3f} ({low:.3f}, {high:.3f})"
                for s, low, high in zip(
                    fits["shape"], fits["shape_low"], fits["shape_high"], strict=True
                )
            ],
            "Scale": [f"{v:.3f}" for v in fits["scale"]],
            "Mean excess": [f"{v:.3f}" for v in fits["exponential_scale"]],
            "End point": [
                f"{v:.3f}" if np.isfinite(v) else "none" for v in fits["end_point"]
            ],
            "LR (shape 0)": [f"{v:.2f}" for v in fits["lr_exponential"]],
            "p": [f"{v:.3f}" for v in fits["p_exponential"]],
            "At scale floor": [
                "n/a" if np.isnan(v) else f"{v:.0%}" for v in fits["floored_share"]
            ],
        }
    )


def _tail_quantile_table(tails: TailEvaluation) -> pd.DataFrame:
    table = tails.quantile_backtests().reset_index()
    return pd.DataFrame(
        {
            "Level": [f"{v:g}" for v in table["level"]],
            "Tail": table["tail"],
            "Releases": table["n"],
            "Expected above": [f"{v:.1f}" for v in table["expected"]],
            "Observed above": table["observed"],
            "p": [f"{v:.3f}" for v in table["p_value"]],
            "Pinball": [f"{v:.5f}" for v in table["pinball"]],
        }
    )


def _tail_event_table(tails: TailEvaluation) -> pd.DataFrame:
    table = tails.events_beyond_maximum().reset_index()
    return pd.DataFrame(
        {
            "Sales above": [f"{t:g}M" for t in table["threshold"]],
            "Releases": table["n"],
            "Beyond the largest score": table["beyond"],
            "Events": table["observed"],
            **{
                f"Expected, {name}": [f"{v:.3f}" for v in table[name]]
                for name in (PARETO, EXPONENTIAL, CONSTANT)
            },
        }
    )


def _tail_design(evaluation: EventEvaluation, metadata: Mapping[str, Any]) -> str:
    if not evaluation.tails:
        return ""
    settings = metadata.get("config", {}).get("intervals", {})
    tail = settings.get("conformal_distribution_tail", PARETO)
    name = "a generalized Pareto" if tail == PARETO else "an exponential"
    return (
        f"The conformal predictive distribution has {name} tail beyond its "
        "largest calibration score, fitted to the largest "
        f"{settings.get('tail_share', 0.1):.0%} of the scores. "
    )


def _tail_section(method: str, tails: TailEvaluation) -> list[str]:
    """Section that compares the tail models of a conformal distribution."""
    return [
        f"## Tail models of {method}",
        "The distribution of the standardized calibration residuals (scores) "
        "ends at the largest of them. Beyond it the probabilities follow a tail "
        "fitted to the excesses over a high threshold: the generalized Pareto "
        "distribution (Pickands, 1975) or the exponential distribution, its "
        "special case of shape zero. A positive shape is a heavier tail and a "
        "negative one a finite end point. The interval of the shape inverts the "
        "profile likelihood ratio, and p tests shape zero. Scores are on the "
        "log(1 + sales) scale in units of the predicted scale. At scale floor is "
        "the share of the excesses from releases whose predicted scale lies at "
        "its floor; when it is large, the tail describes the floor of the scale "
        "model rather than the sales.",
        markdown_table(_tail_fit_table(tails), index=False),
        "Both tails give quantiles of the scores at high levels. Over the "
        "validation releases of all folds, the number of scores above their "
        "quantile is compared with its expectation by the exact binomial test "
        "(McNeil and Frey, 2000), which treats releases as independent; the mean "
        "pinball loss scores the quantiles, and lower is better.",
        markdown_table(_tail_quantile_table(tails), index=False),
        "For the releases whose score at a volume exceeds the largest "
        "calibration score, the events are compared with the sum of the "
        f"probabilities under each tail and under the {CONSTANT} 1 / (2 (n + 1)) "
        "that applies without a tail model. Each of these probabilities is below "
        "1 / (n + 1), so the choice hardly changes the Brier scores above.",
        markdown_table(_tail_event_table(tails), index=False),
    ]


def event_markdown(
    evaluation: EventEvaluation, metadata: Mapping[str, Any] | None = None
) -> str:
    """Render the event forecasts as a markdown document.

    Parameters
    ----------
    evaluation : EventEvaluation
        Output of :func:`vgsales.evaluation.event_cv.evaluate_events`.
    metadata : mapping, optional
        As for :func:`interval_markdown`.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    methods = [m for m in evaluation.methods if m != CLIMATOLOGY]
    volumes = ", ".join(f"{t:g}" for t in evaluation.thresholds)
    sections = [
        "# Event forecasts",
        "\n".join(_source_lines(metadata, scores=False)),
        "## Design",
        "Every validation release of the expanding-window folds receives the "
        f"probability that its sales exceed {volumes} million units, one minus "
        "the predictive distribution function at that volume. Distributions "
        "that are known through quantiles on a grid are interpolated between "
        "them and completed with exponential tails on the log(1 + sales) "
        "scale, so their probabilities beyond the outermost level rest on that "
        f"assumption. {_tail_design(evaluation, metadata)}{CLIMATOLOGY} is the "
        "share of the training releases of the fold above the volume.",
        "\n".join(_interval_design(metadata, methods)),
        "## Folds",
        markdown_table(_fold_table(evaluation.folds), index=False),
        "## Scores",
        "The Brier score is the mean squared difference between the "
        "probability and the outcome, pooled over the validation releases; "
        "lower is better, and Fold mean weights every fold equally. Skill is "
        f"one minus the ratio of the score to that of {CLIMATOLOGY}. The score "
        "equals miscalibration minus discrimination plus uncertainty "
        "(Dimitriadis et al., 2021): miscalibration is what an isotonic "
        "recalibration of the probabilities would gain, discrimination what "
        "the recalibrated probabilities gain over the constant event rate, and "
        "uncertainty the score of that constant. The recalibration is fitted "
        "on the scored releases, so the first two terms are biased upwards "
        "when events are few. Scores at different volumes are not comparable, "
        "since the uncertainty depends on the event rate; the skill is relative "
        f"to {CLIMATOLOGY} at the same volume.",
        markdown_table(_event_score_table(evaluation), index=False),
        "## Paired comparison",
        f"Differences of the fold Brier scores, method minus {CLIMATOLOGY}, "
        "with the two-sided Wilcoxon signed-rank test. A negative mean "
        "difference favours the method. The folds of an expanding window share "
        "training rows, so the test is descriptive.",
        markdown_table(_event_test_table(evaluation), index=False),
        *_reliability_section(metadata),
    ]
    references = [
        "Brier, G. W. (1950). Verification of forecasts expressed in terms of "
        "probability. Monthly Weather Review, 78(1), 1-3.",
        "Dimitriadis, T., Gneiting, T. and Jordan, A. I. (2021). Stable "
        "reliability diagrams for probabilistic classifiers. Proceedings of the "
        "National Academy of Sciences, 118(8), e2016191118.",
    ]
    for method, tails in evaluation.tails.items():
        sections += _tail_section(method, tails)
    if evaluation.tails:
        references += [
            "McNeil, A. J. and Frey, R. (2000). Estimation of tail-related risk "
            "measures for heteroscedastic financial time series: an extreme value "
            "approach. Journal of Empirical Finance, 7(3-4), 271-300.",
            "Pickands, J. (1975). Statistical inference using extreme order "
            "statistics. Annals of Statistics, 3(1), 119-131.",
        ]
    sections += ["## References", *references]
    return "\n\n".join(sections) + "\n"


def event_record(
    evaluation: EventEvaluation, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Collect the event forecasts' scores in a JSON-ready dict."""
    tests = evaluation.paired_tests().reset_index()
    return to_jsonable(
        {
            "metadata": dict(metadata or {}),
            "methods": list(evaluation.methods),
            "thresholds": list(evaluation.thresholds),
            "folds": evaluation.folds.to_dict(orient="records"),
            "summary": evaluation.summary().reset_index().to_dict(orient="records"),
            "paired_tests": tests.to_dict(orient="records"),
            "per_fold": evaluation.per_fold().to_dict(orient="records"),
            "reliability": evaluation.reliability().to_dict(orient="records"),
            "tails": {
                method: {
                    "fits": tails.fits().to_dict(orient="records"),
                    "quantiles": tails.quantile_backtests()
                    .reset_index()
                    .to_dict(orient="records"),
                    "events_beyond_maximum": tails.events_beyond_maximum()
                    .reset_index()
                    .to_dict(orient="records"),
                }
                for method, tails in evaluation.tails.items()
            },
        }
    )


def write_event_report(
    evaluation: EventEvaluation,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``event_forecasts.json`` and ``event_forecasts.md``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    json_path = _write(
        directory / EVENT_JSON, _dump(event_record(evaluation, metadata))
    )
    markdown = event_markdown(evaluation, metadata)
    return json_path, _write(directory / EVENT_MARKDOWN, markdown)


SIMULATION_JSON: Final = "coverage_simulation.json"
SIMULATION_MARKDOWN: Final = "coverage_simulation.md"
SIMULATION_SOURCE: Final = "simulation"
_SCENARIO_NAMES: Final = {EXCHANGEABLE: "Exchangeable", SCALE_SHIFT: "Scale shift"}


def _ci_cells(frame: pd.DataFrame) -> list[str]:
    return [
        f"{c:.4f} ({lo:.4f}, {hi:.4f})"
        for c, lo, hi in zip(
            frame["coverage"], frame["low"], frame["high"], strict=True
        )
    ]


def _within_cells(frame: pd.DataFrame) -> list[str]:
    cells = []
    for expected, low, high in zip(
        frame["expected"], frame["low"], frame["high"], strict=True
    ):
        if math.isnan(expected):
            cells.append("n/a")
        else:
            cells.append("yes" if low <= expected <= high else "no")
    return cells


def _simulation_overall_table(simulation: CoverageSimulation) -> pd.DataFrame:
    summary = simulation.static_summary().reset_index()
    table = summary.loc[summary["group"] == ALL_ROWS]
    return pd.DataFrame(
        {
            "Scenario": table["scenario"].map(_SCENARIO_NAMES).to_numpy(),
            "Method": table["method"].to_numpy(),
            "Coverage (95% CI)": _ci_cells(table),
            "SD": table["sd"].to_numpy(),
            "Expected": table["expected"].to_numpy(),
            "Expected in CI": _within_cells(table),
            "Expected SD": table["expected_sd"].to_numpy(),
            "Below nominal": table["below_nominal"].to_numpy(),
            "Width log": table["width"].to_numpy(),
        }
    )


def _simulation_group_table(simulation: CoverageSimulation) -> pd.DataFrame:
    summary = simulation.static_summary().reset_index()
    table = summary.loc[summary["group"] != ALL_ROWS]
    return pd.DataFrame(
        {
            "Scenario": table["scenario"].map(_SCENARIO_NAMES).to_numpy(),
            "Method": table["method"].to_numpy(),
            "Group": table["group"].to_numpy(),
            "Calibration rows": [f"{n:.1f}" for n in table["n_calibration"]],
            "Coverage (95% CI)": _ci_cells(table),
            "Expected": table["expected"].to_numpy(),
            "Expected in CI": _within_cells(table),
            "Pooled share": table["pooled_share"].to_numpy(),
            "Width log": table["width"].to_numpy(),
        }
    )


def _simulation_sequential_table(simulation: CoverageSimulation) -> pd.DataFrame:
    table = simulation.sequential_summary().reset_index()
    return pd.DataFrame(
        {
            "Scenario": table["scenario"].map(_SCENARIO_NAMES).to_numpy(),
            "Method": table["method"].to_numpy(),
            "Gamma": [f"{g:g}" for g in table["gamma"]],
            "Mean coverage (95% CI)": _ci_cells(table),
            "Expected": table["expected"].to_numpy(),
            "Expected in CI": _within_cells(table),
            "Deviation": table["deviation"].to_numpy(),
            "Bound": table["bound"].to_numpy(),
            "Within bound": table["within_bound"].to_numpy(),
            "RMS deviation": table["rms_deviation"].to_numpy(),
            "Width log": table["width_log"].to_numpy(),
            "Unbounded": table["unbounded_share"].to_numpy(),
        }
    )


def _simulation_pit_table(simulation: CoverageSimulation) -> pd.DataFrame:
    table = simulation.pit_summary().reset_index()
    table["scenario"] = table["scenario"].map(_SCENARIO_NAMES)
    return table.rename(
        columns={
            "scenario": "Scenario",
            "max_deviation": "Max deviation",
            "ks_mean": "KS mean",
        }
    )


def _simulation_path_table(simulation: CoverageSimulation) -> pd.DataFrame:
    paths = simulation.paths.copy()
    paths["column"] = (
        paths["scenario"].map(_SCENARIO_NAMES) + ", " + paths["method"].astype(str)
    )
    table = paths.pivot(index="fold", columns="column", values="coverage")
    order = list(dict.fromkeys(paths["column"]))
    table = table.loc[:, order]
    table.index = table.index + 1
    table.index.name = "Forecast year"
    table.columns.name = None
    return table


def _simulation_design_text(
    simulation: CoverageSimulation, metadata: Mapping[str, Any]
) -> list[str]:
    design = simulation.design
    config = metadata.get("config", {})
    intervals = config.get("intervals", {})
    groups = ", ".join(
        f"{label} (scale {scale:g}, share {share:g})"
        for label, scale, share in zip(
            design.groups, design.group_scales, design.group_shares, strict=True
        )
    )
    noise = (
        "standard normal"
        if design.noise_df is None
        else f"Student-t with {design.noise_df:g} degrees of freedom, scaled to "
        "unit variance"
    )
    n_sequential = simulation.calibration_years * design.n_per_year
    gammas = ", ".join(f"{g:g}" for g in simulation.gammas)
    nominal = 1.0 - simulation.alpha
    static = (
        f"Each of the {simulation.n_replications} replications draws "
        f"{design.n_train} proper training rows, {design.n_calibration} "
        f"calibration rows spread over the latest {simulation.calibration_years} "
        f"release years and {design.n_test} test rows from z = 1 + 0.8 x1 - "
        "0.4 x2 + scale * noise, with x1 and x2 standard normal, the scale of "
        f"group g equal to its group scale times exp({design.heteroscedasticity:g} "
        f"x2), and {noise} noise. Groups: {groups}. Split, Mondrian (by group, "
        f"own quantile from {intervals.get('min_group_size', 'n/a')} calibration "
        "rows) and normalized conformal intervals at nominal coverage "
        f"{nominal:.0%} are fitted around a least-squares point model on x1, x2 "
        "and the group indicators; the normalized method fits a linear scale "
        "model on the same inputs. The conformal predictive distribution uses "
        "the same point and scale models, and its central interval lies between "
        "its quantiles at alpha/2 and 1 - alpha/2. Exchangeable scores the test "
        f"rows as drawn; Scale shift multiplies their residual scale by "
        f"{design.shift:g}."
    )
    sequential = (
        f"The sequential design runs {design.n_steps} forecast years of "
        f"{design.n_per_year} rows. The calibration scores of each year are the "
        f"{n_sequential} absolute residuals of the {simulation.calibration_years} "
        "years before it. Exchangeable keeps the residual scale constant; Scale "
        f"shift multiplies it by {design.drift:g} per year. Split conformal "
        f"intervals (step size 0) and adaptive intervals with step sizes {gammas} "
        "are run on the same residuals."
    )
    return [static, sequential]


def simulation_markdown(
    simulation: CoverageSimulation, metadata: Mapping[str, Any] | None = None
) -> str:
    """Render the coverage simulation as a markdown document.

    Parameters
    ----------
    simulation : CoverageSimulation
        Output of :func:`vgsales.evaluation.simulation.simulate_coverage`.
    metadata : mapping, optional
        Source, version, configuration and fingerprints of the run.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    static, sequential = _simulation_design_text(simulation, metadata)
    sections = [
        "# Coverage simulation",
        "\n".join(_header_lines(metadata)),
        "## Design",
        "The data are simulated from a known generating process; no extract is "
        "read. The simulation checks the conformal methods of the package "
        "against their finite-sample theory, not the forecasts.",
        static,
        sequential,
        "## Coverage of all test rows",
        "Coverage is the share of test rows inside their interval, averaged "
        "over replications, with a normal 95% interval from its Monte Carlo "
        "standard error; SD is its spread across replications. Expected is "
        "k / (n + 1) with k = ceil((n + 1)(1 - alpha)) for the split and "
        "normalized methods on exchangeable rows, (k_u - k_l) / (n + 1) with "
        "k_l = floor((n + 1) alpha / 2) and k_u = ceil((n + 1)(1 - alpha / 2)) "
        "for the central interval of the conformal predictive distribution, "
        "and the share-weighted mean of the group values for the Mondrian "
        "method when every group has its own quantile. Expected SD is the "
        "spread implied by the Beta(k, n + 1 - k) distribution of the coverage "
        "given the calibration set, with k_u - k_l in place of k for the "
        "conformal distribution, and the binomial sampling of the test rows. "
        "No expectation applies under the scale shift. Width log is the mean "
        "interval width on the log scale.",
        markdown_table(_simulation_overall_table(simulation), index=False),
        "## Coverage by group",
        "The guarantee of the split and normalized methods is marginal; the "
        "Mondrian method calibrates within each group and has the expected "
        "coverage k / (n_g + 1) given its n_g calibration rows. Calibration "
        "rows is the mean number of rows behind the quantile applied to the "
        "group; Pooled share is the share of replications in which a Mondrian "
        "group fell back to the pooled quantile.",
        markdown_table(
            _simulation_group_table(simulation), float_format="{:.4f}", index=False
        ),
        "## PIT of the conformal predictive distribution",
        "Shares of the randomized PIT values of the test rows in equal bins, "
        "pooled over replications. On exchangeable rows the PIT is uniform "
        "marginally over the calibration sets, so every share should be close "
        "to 1 / bins; a larger residual scale of the test rows moves mass into "
        "the outer bins. Max deviation is the largest distance of a share from "
        "1 / bins. KS mean is the Kolmogorov-Smirnov distance of the PIT values "
        "of one replication from the uniform, averaged over replications; given "
        "its calibration set the PIT is not exactly uniform, so this distance "
        "combines the error of the empirical distribution of the n calibration "
        "scores with the sampling noise of the test rows.",
        markdown_table(_simulation_pit_table(simulation), index=False),
        "## Adaptive conformal inference",
        "Mean coverage is the mean of the yearly coverages over the forecast "
        "years, averaged over replications. Deviation is the mean absolute "
        "difference between the mean miscoverage and alpha, Bound the "
        "deterministic bound of Gibbs and Candès (2021) on it (infinite for "
        "split intervals), and Within bound the share of replications that "
        "respect it, which must be one. RMS deviation measures the year-to-year "
        "fluctuation of the coverage around the nominal level; Unbounded is the "
        "share of forecast years whose working level gave the whole real line.",
        markdown_table(_simulation_sequential_table(simulation), index=False),
        "## Coverage by forecast year",
        "Coverage of each forecast year averaged over replications.",
        markdown_table(_simulation_path_table(simulation)),
        "## References",
        "Gibbs, I. and Candès, E. (2021). Adaptive conformal inference under "
        "distribution shift. Advances in Neural Information Processing Systems "
        "34.\n\n"
        "Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J. and Wasserman, L. "
        "(2018). Distribution-free predictive inference for regression. Journal "
        "of the American Statistical Association, 113(523), 1094-1111.\n\n"
        "Vovk, V. (2012). Conditional validity of inductive conformal "
        "predictors. Proceedings of the Asian Conference on Machine Learning, "
        "PMLR 25, 475-490.\n\n"
        "Vovk, V., Shen, J., Manokhin, V. and Xie, M. (2019). Nonparametric "
        "predictive distributions based on conformal prediction. Machine "
        "Learning, 108(3), 445-474.",
    ]
    return "\n\n".join(sections) + "\n"


def simulation_record(
    simulation: CoverageSimulation, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Collect the summaries of the coverage simulation in a JSON-ready dict."""
    return to_jsonable(
        {
            "metadata": dict(metadata or {}),
            "alpha": simulation.alpha,
            "calibration_years": simulation.calibration_years,
            "gammas": list(simulation.gammas),
            "n_replications": simulation.n_replications,
            "design": asdict(simulation.design),
            "static": simulation.static_summary()
            .reset_index()
            .to_dict(orient="records"),
            "sequential": simulation.sequential_summary()
            .reset_index()
            .to_dict(orient="records"),
            "paths": simulation.paths.to_dict(orient="records"),
            "pit": simulation.pit_summary().reset_index().to_dict(orient="records"),
        }
    )


def write_simulation_report(
    simulation: CoverageSimulation,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``coverage_simulation.json`` and ``coverage_simulation.md``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    json_path = _write(
        directory / SIMULATION_JSON, _dump(simulation_record(simulation, metadata))
    )
    md_path = _write(
        directory / SIMULATION_MARKDOWN, simulation_markdown(simulation, metadata)
    )
    return json_path, md_path


def _local_record(local: LocalExplanation) -> dict[str, Any]:
    contributions = local.contributions.reset_index()
    return {
        "label": local.label,
        "base_value": local.base_value,
        "prediction": local.prediction,
        "predicted_sales": local.predicted_sales(),
        "contributions": contributions.to_dict(orient="records"),
    }


def _permutation_table(
    explanations: Mapping[str, ShapExplanation], permutation: PermutationResult
) -> tuple[pd.DataFrame, float]:
    """Permutation and SHAP importance of the first model by column group."""
    explanation = next(iter(explanations.values()))
    importance = permutation.importance()
    shap = grouped_shap_importance(explanation, permutation.groups)
    table = compare_rankings(importance["importance"], shap)
    table.insert(1, "std", importance["std"].loc[table.index])
    table.insert(0, "columns", importance["columns"].loc[table.index])
    return table, rank_correlation(table)


def _permutation_record(
    explanations: Mapping[str, ShapExplanation], permutation: PermutationResult
) -> dict[str, Any]:
    table, rho = _permutation_table(explanations, permutation)
    return {
        "model": next(iter(explanations)),
        "metric": permutation.metric,
        "baseline": permutation.baseline,
        "n_repeats": permutation.scores.shape[1],
        "rank_correlation": rho,
        "importance": table.reset_index().to_dict(orient="records"),
        "scores": permutation.scores.to_dict(orient="index"),
    }


def shap_record(
    explanations: Mapping[str, ShapExplanation],
    metadata: Mapping[str, Any] | None = None,
    local: Sequence[LocalExplanation] = (),
    permutation: PermutationResult | None = None,
) -> dict[str, Any]:
    """Collect the SHAP importance of each model in a JSON-ready dict.

    Parameters
    ----------
    explanations : mapping of str to ShapExplanation
        Explanations keyed by model name.
    metadata : mapping, optional
        Provenance as written by the command line.
    local : sequence of LocalExplanation, optional
        Decompositions of single rows.
    permutation : PermutationResult, optional
        Permutation importance of the first model on the holdout.

    Returns
    -------
    dict
        Keys ``metadata``, ``models`` and, when given, ``local_explanations``
        and ``permutation``. Each model holds the number of explained rows,
        the base value and the importance by input column and by model
        column, on the modelling scale.
    """
    models = {
        name: {
            "n_rows": len(item.values),
            "base_value": item.base_value,
            "importance_by_input": item.grouped_importance().to_dict(),
            "importance_by_model_column": item.importance().to_dict(),
        }
        for name, item in explanations.items()
    }
    record: dict[str, Any] = {"metadata": dict(metadata or {}), "models": models}
    if local:
        record["local_explanations"] = [_local_record(item) for item in local]
    if permutation is not None:
        record["permutation"] = _permutation_record(explanations, permutation)
    return to_jsonable(record)


def _top_columns(explanations: Mapping[str, ShapExplanation], top: int) -> pd.DataFrame:
    columns = {}
    for name, item in explanations.items():
        importance = item.importance().head(top)
        cells = [f"{column} ({value:.4f})" for column, value in importance.items()]
        columns[name] = cells + [""] * (top - len(cells))
    table = pd.DataFrame(columns, index=pd.RangeIndex(1, top + 1, name="rank"))
    return table


def _dependence_section(metadata: Mapping[str, Any]) -> list[str]:
    paths = metadata.get("dependence_figures") or {}
    if not paths:
        return []
    model = metadata.get("local_model", "the first model")
    images = [f"![Dependence on {column}]({path})" for column, path in paths.items()]
    return [
        "## Dependence plots",
        f"SHAP value of the most important ordered model columns of {model} "
        "against the value of the column, on the explained rows. Points are "
        "coloured by the rank of the release year where it is not the plotted "
        "column. Vertical spread at a given value reflects interactions with "
        "other columns.",
        "\n\n".join(images),
    ]


def _local_section(
    local: Sequence[LocalExplanation], metadata: Mapping[str, Any]
) -> list[str]:
    if not local:
        return []
    model = metadata.get("local_model", "the first model")
    selection = metadata.get("local_selection", "selected development rows")
    figures = metadata.get("local_figures") or []
    sections = [
        "## Local explanations",
        f"Additive decomposition of the {model} prediction for {selection}. "
        "Each term is the sum of the SHAP values of the model columns of one "
        "input column on the log(1 + sales) scale; the remaining columns are "
        "summed in the last term. The terms add up to the prediction minus "
        "the expected prediction, and a term t multiplies the forecast of "
        "1 + sales by exp(t).",
    ]
    for position, item in enumerate(local):
        table = item.contributions.rename(columns={"value": "input value"})
        sections += [
            f"### {item.label}",
            f"Predicted sales {item.predicted_sales():.4f} million units; "
            f"prediction {item.prediction:.4f} and expected prediction "
            f"{item.base_value:.4f} on the log(1 + sales) scale.",
            markdown_table(table),
        ]
        if position < len(figures):
            sections.append(
                f"![Local explanation of {item.label}]({figures[position]})"
            )
    return sections


def _permutation_section(
    explanations: Mapping[str, ShapExplanation],
    permutation: PermutationResult | None,
    metadata: Mapping[str, Any],
) -> list[str]:
    if permutation is None:
        return []
    model = next(iter(explanations))
    label = _LABELS.get(permutation.metric, permutation.metric)
    table, rho = _permutation_table(explanations, permutation)
    holdout = metadata.get("dataset", {}).get("holdout", {})
    rows = "the holdout rows"
    if holdout:
        rows = (
            f"{holdout['n_rows']} holdout rows released {holdout['first_year']} "
            f"to {holdout['last_year']}"
        )
    out = pd.DataFrame(index=table.index)
    out["columns"] = table["columns"]
    out["permutation mean (sd)"] = [
        f"{m:.4f} (n/a)" if np.isnan(sd) else f"{m:.4f} ({sd:.4f})"
        for m, sd in zip(table["permutation"], table["std"], strict=True)
    ]
    out["rank"] = table["permutation_rank"].map("{:g}".format)
    out["SHAP"] = table["shap"]
    out["SHAP rank"] = table["shap_rank"].map("{:g}".format)
    agreement = (
        f"The Spearman rank correlation of the two rankings is {rho:.3f}."
        if np.isfinite(rho)
        else "The rank correlation is undefined for these rankings."
    )
    return [
        "## Permutation importance on the holdout",
        f"The {model} model fitted on the development years scores "
        f"{label} = {permutation.baseline:.4f} on {rows}. The columns of each "
        "group are permuted jointly across these rows "
        f"{permutation.scores.shape[1]} times, and the importance is the mean "
        f"increase of the {label} (Breiman, 2001; Fisher et al., 2019). Linked "
        "columns form one group: the critic score with its missingness "
        "indicator, and the release month with its quarter and holiday flag. "
        "SHAP is the grouped mean absolute SHAP value on the explained "
        "development rows. Permutation importance measures reliance on a "
        "group for held-out accuracy, SHAP the size of its attributions, so the "
        "rankings need not agree. Because the holdout spans few release years, "
        "columns that vary mainly between years, such as the release year, "
        "change little under permutation and score low by construction.",
        markdown_table(out),
        agreement,
    ]


def shap_markdown(
    explanations: Mapping[str, ShapExplanation],
    metadata: Mapping[str, Any] | None = None,
    top: int = 15,
    local: Sequence[LocalExplanation] = (),
    permutation: PermutationResult | None = None,
) -> str:
    """Render the SHAP importance of several models as a markdown document.

    Parameters
    ----------
    explanations : mapping of str to ShapExplanation
        Explanations keyed by model name, computed on the same rows.
    metadata : mapping, optional
        Keys ``source``, ``version``, ``created``, ``config``, ``dataset``,
        ``skipped_models``, ``explained_rows``, ``figures``,
        ``dependence_figures``, ``local_model``, ``local_selection`` and
        ``local_figures`` as written by the command line.
    top : int, default 15
        Number of model columns listed per model.
    local : sequence of LocalExplanation, optional
        Decompositions of single rows, listed in order.
    permutation : PermutationResult, optional
        Permutation importance of the first model on the holdout, compared
        with its grouped SHAP importance.

    Returns
    -------
    str
        Markdown document.
    """
    if not explanations:
        raise ValueError("explanations must not be empty")
    metadata = metadata or {}
    rows = metadata.get("explained_rows", {})
    n_rows = len(next(iter(explanations.values())).values)
    n_available = rows.get("n_available", n_rows)
    subset = (
        f"a random subsample of {n_rows} of the {n_available} development rows"
        if n_rows < n_available
        else f"all {n_rows} development rows"
    )
    tuned = metadata.get("tuned_params") or {}
    params = "configured parameters"
    if tuned:
        params += f" (tuned parameters for {', '.join(tuned)})"
    holdout_note = (
        "The holdout is used only for the permutation importance below."
        if permutation is not None
        else "The holdout is not used."
    )
    sections = [
        "# SHAP importance",
        "\n".join(_source_lines(metadata, scores=False)),
        "## Method",
        f"Each model is fitted once on all development years with its {params} "
        "and explained by path-dependent TreeSHAP "
        f"(Lundberg et al., 2020) on {subset}. SHAP values are on the "
        "log(1 + sales) scale, where they add up to the prediction of the "
        "model. The importance of an input column is the mean absolute value "
        "of the sum of the SHAP values of its model columns (one-hot "
        "indicators, frequency and target encodings). Columns that carry "
        "related information share credit according to the splits of each "
        "model, so the ranking describes the fitted models, not causal effects "
        f"of the features. {holdout_note}",
        "## Importance by input column",
        "Mean absolute SHAP value. Input columns are sorted by their importance "
        "under the first model.",
        markdown_table(importance_table(explanations)),
        f"## Most important model columns (at most {top} per model)",
        markdown_table(_top_columns(explanations, top)),
    ]
    figures = metadata.get("figures") or {}
    if figures:
        sections.append("## Figures")
        for name, paths in figures.items():
            sections.append(
                f"![Global SHAP importance of {name}]({paths['importance']})\n\n"
                f"![SHAP values of {name} by row]({paths['summary']})"
            )
    sections += _dependence_section(metadata)
    sections += _local_section(local, metadata)
    sections += _permutation_section(explanations, permutation, metadata)
    return "\n\n".join(sections) + "\n"


def write_shap_report(
    explanations: Mapping[str, ShapExplanation],
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
    top: int = 15,
    local: Sequence[LocalExplanation] = (),
    permutation: PermutationResult | None = None,
) -> tuple[Path, Path]:
    """Write ``shap_importance.json`` and ``shap_importance.md`` to ``directory``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    record = shap_record(explanations, metadata, local, permutation)
    json_path = _write(directory / SHAP_JSON, _dump(record))
    markdown = shap_markdown(
        explanations, metadata, top=top, local=local, permutation=permutation
    )
    md_path = _write(directory / SHAP_MARKDOWN, markdown)
    return json_path, md_path


_BUNDLE_COLUMNS = (*_INTERVAL_COLUMNS, ("mae_log", "MAE log"), ("r2_log", "R^2 log"))
_YEAR_COLUMNS = (
    ("n", "Rows"),
    ("coverage", "Coverage"),
    ("coverage_low", "Wilson low"),
    ("coverage_high", "Wilson high"),
    ("below", "Below"),
    ("above", "Above"),
)


def _bundle_design(summary: Mapping[str, Any]) -> str:
    first_year = summary["features"]["release_years"][0]
    cal_start, cal_end = summary["calibration_years"]
    q, nominal = summary["quantile"], summary["nominal_coverage"]
    fit = (
        f"The point model ({summary['model']}) is fitted on "
        f"{summary['n_train']} development rows released {first_year} to "
        f"{cal_start - 1} and calibrated on {summary['n_calibration']} rows "
        f"released {cal_start} to {cal_end}. Rows of titles that also appear in "
        "the calibration years are left out of the fit."
    )
    method = summary.get("interval_method", "conformal")
    if method == "mondrian":
        return f"{fit} {_mondrian_design(summary)}"
    if method == "normalized":
        return f"{fit} {_normalized_design(summary)}"
    if summary["transform"] == "log1p":
        band = (
            f"The conformal quantile of the absolute residuals on the "
            f"log(1 + sales) scale is q = {q:.4f}, so the central {nominal:.0%} "
            "interval of a forecast y_hat is [(1 + y_hat) exp(-q) - 1, "
            f"(1 + y_hat) exp(q) - 1], a factor of exp(q) = {math.exp(q):.3f} "
            "around 1 + y_hat, with the lower bound clipped at zero."
        )
    else:
        band = (
            f"The conformal quantile of the absolute residuals is q = {q:.4f} "
            f"million units, so the central {nominal:.0%} interval of a forecast "
            "y_hat is [y_hat - q, y_hat + q], with the lower bound clipped at zero."
        )
    return f"{fit} {band}"


def _scale_label(transform: str) -> str:
    return "on the log(1 + sales) scale" if transform == "log1p" else "in million units"


def _mondrian_design(summary: Mapping[str, Any]) -> str:
    details = summary["interval"]
    q, nominal = summary["quantile"], summary["nominal_coverage"]
    text = (
        "The interval is a Mondrian conformal interval: the conformal quantile "
        f"of the absolute residuals {_scale_label(summary['transform'])} is "
        f"computed within each category of {', '.join(details['by'])}. "
        f"{details['n_calibrated']} of the {details['n_categories']} categories "
        f"of the calibration years have at least {details['min_group_size']} "
        "calibration rows and receive their own quantile"
    )
    if details["n_calibrated"]:
        text += (
            f", between {details['quantile_min']:.4f} and {details['quantile_max']:.4f}"
        )
    return (
        f"{text}. Requests in the other categories, or in categories absent "
        f"from the calibration years, receive the pooled quantile q = {q:.4f}. "
        f"The central {nominal:.0%} interval of a request in category g spans "
        "q_g on either side of the point forecast on that scale, is mapped "
        "back to million units with the lower bound clipped at zero, and its "
        "coverage guarantee holds within the category."
    )


def _normalized_design(summary: Mapping[str, Any]) -> str:
    details = summary["interval"]
    q, nominal = summary["quantile"], summary["nominal_coverage"]
    folds = details["scale_folds"]
    target = (
        f"residuals cross-fitted over {folds} title folds"
        if folds
        else "in-sample residuals"
    )
    log = "log of the " if details.get("scale_link") == LOG_LINK else ""
    return (
        "The interval is a normalized conformal interval: a scale model "
        f"({details['scale_model']}) is fitted on the {log}absolute {target} of the "
        f"point model, {_scale_label(summary['transform'])}, and the scale is "
        "floored at "
        f"{details['scale_floor']:.0%} of their mean "
        f"({details['scale_floor_value']:.4f}). The conformal quantile of the "
        f"calibration residuals divided by the scale is q = {q:.4f}, so the "
        f"central {nominal:.0%} interval of a request x spans q sigma(x) on "
        "either side of the point forecast on that scale and is mapped back to "
        "million units with the lower bound clipped at zero. Its width varies "
        "with the predicted scale sigma(x) of the request."
    )


def _labelled(frame: pd.DataFrame, columns: Sequence[tuple[str, str]]) -> pd.DataFrame:
    present = [(name, label) for name, label in columns if name in frame.columns]
    return frame.loc[:, [name for name, _ in present]].rename(columns=dict(present))


def _bundle_backtest_section(backtests: pd.DataFrame, alpha: float) -> list[str]:
    return [
        "## Backtests of interval misses",
        "The holdout releases are put in order of release month, with the "
        "releases of one month in a random order drawn with the configured "
        "seed, and a release is a miss when its observed sales lie outside its "
        "interval. " + _BACKTEST_TESTS.format(alpha=alpha) + " The sales of "
        "right-censored releases are accumulated over a short period before the "
        "snapshot and understate their lifetime sales, so their misses fall "
        "below the interval more often; the uncensored row leaves them out.",
        _backtest_markdown(backtests, "Rows"),
    ]


def _miss_bounds_section(bounds: pd.DataFrame, alpha: float) -> list[str]:
    """Section on the miss rate when recent sales are still accumulating."""
    out = pd.DataFrame(index=bounds.index.rename("Release year"))
    for column, label in (
        ("n", "Releases"),
        ("n_censored", "Censored"),
        ("settled", "Settled misses"),
        ("open", "Open"),
        ("recorded", "Miss rate as recorded"),
    ):
        out[label] = bounds[column]
    for name, label in (
        ("miss", "Miss rate bounds"),
        ("below", "Below"),
        ("above", "Above"),
        ("limit", "95% limits"),
    ):
        out[label] = [
            f"{low:.3f} to {high:.3f}"
            for low, high in zip(
                bounds[f"{name}_low"], bounds[f"{name}_high"], strict=True
            )
        ]
    out[f"p (rate at most {alpha:g})"] = bounds["p_value"].map(_format_p)
    return [
        "## Miss rate under right-censoring",
        "The recorded sales of a release inside the censoring window are a lower "
        "bound of its lifetime sales. Recorded sales above the interval settle a "
        "miss; every other censored release is open, since later sales can move "
        "it into the interval or past it. The miss rate is therefore only known "
        "to lie between the share of settled misses and that share plus the "
        "share of open releases (Manski, 2003), and the shares below and above "
        "the interval have bounds of their own. The rate as recorded, which the "
        "coverage above uses, lies within the bounds. The limits add sampling "
        "error by the exact method of Clopper and Pearson (1934). The p-value "
        f"tests a miss rate of at most {alpha:g} with the settled misses, so a "
        "small value is evidence of undercoverage whatever the open releases "
        "turn out to sell, while a large one is not evidence of calibration. "
        "Releases are treated as independent.",
        markdown_table(out),
    ]


def bundle_markdown(
    summary: Mapping[str, Any],
    scores: Mapping[str, Mapping[str, float]],
    by_year: pd.DataFrame,
    metadata: Mapping[str, Any] | None = None,
    backtests: pd.DataFrame | None = None,
    bounds: pd.DataFrame | None = None,
) -> str:
    """Render the calibration and holdout scores of a bundle as markdown.

    Parameters
    ----------
    summary : mapping
        Output of :meth:`vgsales.serving.bundle.ModelBundle.summary`.
    scores : mapping
        Point and interval metrics keyed by row subset of the holdout.
    by_year : pandas.DataFrame
        Coverage by holdout release year from
        :func:`vgsales.evaluation.coverage.coverage_by`.
    metadata : mapping, optional
        As for :func:`cv_markdown`, with ``bundle_path`` when the bundle was
        saved.
    backtests : pandas.DataFrame, optional
        Backtests of the holdout misses indexed by row subset, with the
        fields of :class:`vgsales.evaluation.backtest.IntervalBacktest`.
    bounds : pandas.DataFrame, optional
        Bounds on the holdout miss rate of all rows and by release year from
        :func:`vgsales.evaluation.censoring.miss_bounds_table`.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    scores_table = pd.DataFrame(scores).T
    scores_table.index.name = "rows"
    years = by_year.copy()
    years["n"] = years["n"].astype(int)
    lines = _source_lines(metadata)
    if metadata.get("bundle_path"):
        lines.append(f"- Bundle file: {metadata['bundle_path']}")
    sections = [
        f"# Serving bundle: {summary['model']}",
        "\n".join(lines),
        "## Calibration",
        _bundle_design(summary),
        "## Holdout scores",
        "The bundle is scored once on the holdout of the latest release years, "
        "which neither the point model nor the calibration has seen. "
        "Uncensored rows exclude releases inside the censoring window. Coverage "
        "is the share of observed sales inside their interval; Below and Above "
        "are the shares under and over it. The interval score (Gneiting and "
        "Raftery, 2007) adds to the width a penalty of 2/alpha times the "
        "distance of each miss, and lower is better.",
        markdown_table(_labelled(scores_table, _BUNDLE_COLUMNS)),
        "## Coverage by release year",
        "Wilson 95% intervals treat the rows of a year as independent, which "
        "understates the uncertainty when releases of one year share market "
        "conditions. The finite-sample guarantee assumes that the holdout years "
        "are exchangeable with the calibration years; departures from the "
        "nominal level measure the drift between them.",
        markdown_table(_labelled(years, _YEAR_COLUMNS)),
    ]
    if bounds is not None:
        sections += _miss_bounds_section(bounds, summary["alpha"])
    if backtests is not None:
        sections += _bundle_backtest_section(backtests, summary["alpha"])
    return "\n\n".join(sections) + "\n"


def write_bundle_report(
    summary: Mapping[str, Any],
    scores: Mapping[str, Mapping[str, float]],
    by_year: pd.DataFrame,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
    backtests: pd.DataFrame | None = None,
    bounds: pd.DataFrame | None = None,
) -> tuple[Path, Path]:
    """Write ``bundle_<model>.json`` and ``bundle_<model>.md`` to ``directory``.

    ``backtests`` adds the Kupiec and Christoffersen tests of the holdout
    misses to both files, and ``bounds`` the bounds on the miss rate under
    right-censoring.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    content = {
        "metadata": metadata,
        "bundle": summary,
        "scores": scores,
        "coverage_by_year": by_year.reset_index().to_dict("records"),
    }
    if backtests is not None:
        content["backtests"] = backtests.reset_index().to_dict("records")
    if bounds is not None:
        content["miss_bounds"] = bounds.reset_index().to_dict("records")
    record = to_jsonable(content)
    name = summary["model"]
    json_path = _write(directory / f"bundle_{name}.json", _dump(record))
    markdown = bundle_markdown(summary, scores, by_year, metadata, backtests, bounds)
    md_path = _write(directory / f"bundle_{name}.md", markdown)
    return json_path, md_path


_LEVEL_COLUMNS = (
    ("n", "Releases"),
    ("level", "Level"),
    ("miscoverage", "Miscoverage"),
    ("gamma", "Step size"),
    ("next_level", "Next level"),
    ("quantile", "Next quantile"),
    ("capped", "Clipped"),
)


def level_markdown(
    summary: Mapping[str, Any], metadata: Mapping[str, Any] | None = None
) -> str:
    """Render the level updates of a bundle as markdown.

    Parameters
    ----------
    summary : mapping
        Output of :meth:`vgsales.serving.bundle.ModelBundle.summary` for a
        bundle with at least one level update.
    metadata : mapping, optional
        As for :func:`bundle_markdown`.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    history = pd.DataFrame(summary["level_history"]).set_index("release_year")
    history["capped"] = history["capped"].map({True: "yes", False: "no"})
    history.index.name = "Release year"
    lines = _source_lines(metadata, scores=False)
    if metadata.get("bundle_path"):
        lines.append(f"- Bundle file: {metadata['bundle_path']}")
    alpha = summary["alpha"]
    rule = (
        f"The bundle serves central intervals with nominal miscoverage alpha = "
        f"{alpha:g}. After the sales of a release year after its fitting years are "
        "observed, the share err_t of the uncensored releases of that year outside "
        "the intervals served at the working level alpha_t updates the level to "
        "alpha_t + gamma (alpha - err_t) (Gibbs and Candès, 2021), and the "
        "conformal quantiles are recomputed at the new level from the calibration "
        "scores of the bundle. The point model and the calibration rows are not "
        "changed. A level whose quantile would be the whole real line or the empty "
        "set is served with the largest or the smallest calibration score; such "
        "steps are marked as clipped."
    )
    mean = float(history["miscoverage"].mean())
    deviation = abs(mean - alpha)
    bound = summary.get("level_bound")
    closing = (
        f"Over {len(history)} updated years the mean miscoverage is {mean:.4f}, "
        f"a deviation of {deviation:.4f} from alpha. "
    )
    if bound is None:
        closing += "The step size changed between updates, so no bound applies."
    else:
        closing += (
            f"The adaptive rule bounds this deviation by {bound:.4f} for any "
            "sequence of years; the bound shrinks with the number of updates."
        )
    sections = [
        f"# Interval level updates: {summary['model']}",
        "\n".join(lines),
        "## Update rule",
        rule,
        "## Levels by release year",
        markdown_table(_labelled(history, _LEVEL_COLUMNS)),
        "## Long-run miscoverage",
        f"The working level is now {summary['working_level']:.4f}. {closing}",
        "## References",
        "Gibbs, I. and Candès, E. (2021). Adaptive conformal inference under "
        "distribution shift. Advances in Neural Information Processing Systems "
        "34.",
    ]
    return "\n\n".join(sections) + "\n"


def write_level_report(
    summary: Mapping[str, Any],
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``bundle_levels_<model>.json`` and ``.md`` to ``directory``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    record = to_jsonable({"metadata": metadata, "bundle": summary})
    name = summary["model"]
    json_path = _write(directory / f"bundle_levels_{name}.json", _dump(record))
    markdown = level_markdown(summary, metadata)
    md_path = _write(directory / f"bundle_levels_{name}.md", markdown)
    return json_path, md_path


_NUMERIC_DRIFT = (
    ("missing_reference", "Missing ref"),
    ("missing_current", "Missing cur"),
    ("median_reference", "Median ref"),
    ("median_current", "Median cur"),
    ("psi", "PSI"),
    ("psi_expected", "E[PSI]"),
    ("bins", "Bins"),
    ("test", "Test"),
    ("effect", "Effect"),
    ("p_holm", "p (Holm)"),
    ("status", "Status"),
)
_CATEGORICAL_DRIFT = (
    ("missing_reference", "Missing ref"),
    ("missing_current", "Missing cur"),
    ("unseen_current", "Unseen cur"),
    ("psi", "PSI"),
    ("psi_expected", "E[PSI]"),
    ("bins", "Bins"),
    ("effect", "Cramer's V"),
    ("dof", "dof"),
    ("p_holm", "p (Holm)"),
    ("largest_change", "Largest change"),
    ("status", "Status"),
)


def _format_p(value: float) -> str:
    if np.isnan(value):
        return "n/a"
    return "< 0.0001" if value < 1e-4 else f"{value:.4f}"


def _drift_rows(table: pd.DataFrame, columns: Sequence[tuple[str, str]]) -> str:
    rows = table.copy()
    rows.index.name = "Column"
    rows["p_holm"] = rows["p_holm"].map(_format_p)
    rows["bins"] = rows["bins"].astype(int)
    if rows["kind"].eq("categorical").all():
        rows["dof"] = rows["dof"].astype(int)
    return markdown_table(_labelled(rows, columns))


def _drift_summary(report: DriftReport) -> str:
    summary = report.summary()
    flagged = report.flagged()
    inputs = flagged.loc[flagged.index != PREDICTION]
    if inputs.empty:
        text = f"None of the {summary['n_columns']} monitored input columns is flagged."
    else:
        names = ", ".join(f"{name} ({row.status})" for name, row in inputs.iterrows())
        text = (
            f"{len(inputs)} of {summary['n_columns']} monitored input columns "
            f"are flagged: {names}."
        )
    if summary["prediction"] is not None:
        text += f" Predicted sales: {summary['prediction']}."
    return text


def _drift_method(report: DriftReport) -> str:
    settings = report.settings
    pooled = (
        "every category"
        if settings.max_categories is None
        else f"the {settings.max_categories} most frequent reference categories"
    )
    return (
        "The population stability index (PSI) compares the shares of the two "
        f"samples over up to {settings.n_bins} reference quantile bins for "
        f"numeric columns and over {pooled} for categorical columns, with one "
        "bin for the remaining categories and one for missing values. E[PSI] is "
        "the approximate value of the index between two samples of these sizes "
        "drawn from one distribution. Numeric columns are tested with the "
        "two-sample Kolmogorov-Smirnov test (ks) on observed values, with the "
        "statistic D as effect size. Categorical columns, and numeric columns "
        f"with at most {settings.n_bins} distinct reference values, are tested "
        "with the chi-square test of homogeneity (chi2) after merging "
        f"categories with expected counts below {settings.min_expected:g}, with "
        "Cramer's V as effect size. The "
        "p-values of the input columns are adjusted with the procedure of Holm "
        "(1979). A column is flagged as a moderate (major) shift when its PSI "
        f"reaches {settings.moderate:g} ({settings.major:g}) and its adjusted "
        f"p-value is below {settings.alpha:g}. Unseen cur is the share of "
        "observed current values whose category does not occur in the "
        "reference; the model encodes them like rare categories."
    )


def drift_markdown(
    report: DriftReport, metadata: Mapping[str, Any] | None = None
) -> str:
    """Render a drift report as markdown.

    Parameters
    ----------
    report : DriftReport
        Output of :func:`vgsales.monitoring.report.drift_report`.
    metadata : mapping, optional
        As for :func:`cv_markdown`, with ``bundle_path`` when the predictions
        come from a serving bundle.

    Returns
    -------
    str
        Markdown document.
    """
    metadata = metadata or {}
    lines = _source_lines(metadata, scores=False)
    if metadata.get("bundle_path"):
        lines.append(f"- Bundle file: {metadata['bundle_path']}")
    lines.append(
        f"- Reference: {report.reference} ({report.n_reference} rows); current "
        f"batch: {report.current} ({report.n_current} rows)"
    )
    table = report.table
    numeric = table.loc[table["kind"] != "categorical"]
    categorical = table.loc[table["kind"] == "categorical"]
    sections = [
        f"# Drift report: {report.current} against {report.reference}",
        "\n".join(lines),
        "## Summary",
        _drift_summary(report),
        "## Method",
        _drift_method(report),
    ]
    if not numeric.empty:
        heading = "## Numeric inputs"
        if PREDICTION in numeric.index:
            heading += " and predicted sales"
        sections += [heading, _drift_rows(numeric, _NUMERIC_DRIFT)]
    if not categorical.empty:
        sections += [
            "## Categorical inputs",
            _drift_rows(categorical, _CATEGORICAL_DRIFT),
        ]
    return "\n\n".join(sections) + "\n"


def drift_record(
    report: DriftReport, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Collect a drift report as a JSON-serialisable record."""
    return to_jsonable(
        {
            "metadata": dict(metadata or {}),
            "summary": report.summary(),
            "columns": report.table.reset_index().to_dict("records"),
        }
    )


def write_drift_report(
    report: DriftReport,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``drift_report.json`` and ``drift_report.md`` to ``directory``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    json_path = _write(directory / DRIFT_JSON, _dump(drift_record(report, metadata)))
    md_path = _write(directory / DRIFT_MARKDOWN, drift_markdown(report, metadata))
    return json_path, md_path


_STATUS_MEANINGS: Final = {
    SCORED: "last forecast of the release up to its release date",
    SUPERSEDED: "a later forecast of the release is scored",
    LATE: "made after the release date",
    IN_SAMPLE: "released in or before the last fitting year of the bundle",
    AMBIGUOUS: "several releases with observed sales match the title and console",
    UNTRACKED: "listed in the extract without observed sales",
    ABSENT: "not listed in the extract",
}
_RECONCILED_BUNDLE_COLUMNS: Final = (
    ("model", "Model"),
    ("interval_method", "Intervals"),
    ("bundle_created", "Bundle created"),
    ("level_updates", "Level updates"),
    ("working_level", "Working level"),
    ("n", "Releases"),
    ("coverage", "Coverage"),
    ("interval_score_log", "Interval score log"),
    ("rmsle", "RMSLE"),
    ("mae_log", "MAE log"),
)


def _timing_text(result: Reconciliation) -> str:
    timing = result.timing()
    text = (
        f"The scored forecasts were made a median of "
        f"{timing['lead_days_median']:.0f} days before the release (quartiles "
        f"{timing['lead_days_q25']:.0f} and {timing['lead_days_q75']:.0f}). "
        f"{timing['moved_share']:.0%} of the releases came out on another day than "
        "the one in the request"
    )
    if timing["moved_share"] > 0:
        text += f", by a median of {timing['moved_days_median']:.0f} days"
    text += "."
    if result.include_late:
        text += " Negative lead times belong to forecasts made after the release."
    return text


def reconciliation_markdown(
    result: Reconciliation,
    metadata: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> str:
    """Render the outcomes of served forecasts as markdown.

    Parameters
    ----------
    result : Reconciliation
        Output of :func:`vgsales.evaluation.reconciliation.reconcile`.
    metadata : mapping, optional
        As for :func:`cv_markdown`, with ``forecast_log`` (the path of the log)
        and ``n_invalid`` (its unreadable lines).
    seed : int, optional
        Seed of the order of releases with equal dates in the backtests.

    Returns
    -------
    str
        Markdown document. Without a scored forecast it holds the matching
        counts only.
    """
    metadata = metadata or {}
    summary = result.summary()
    lines = _header_lines(metadata)
    if metadata.get("forecast_log"):
        lines.append(f"- Forecast log: {metadata['forecast_log']}")
    lines.append(
        f"- Forecasts: {summary['n_forecasts']} made between "
        f"{summary['first_forecast'][:10]} and {summary['last_forecast'][:10]}; "
        f"{metadata.get('n_invalid', 0)} unreadable log lines left out"
    )
    snapshot = metadata.get("dataset", {}).get("snapshot")
    if snapshot:
        lines.append(f"- Snapshot of the extract: {snapshot}")
    status = pd.DataFrame(
        {
            "Forecasts": list(summary["status"].values()),
            "Meaning": [_STATUS_MEANINGS[name] for name in summary["status"]],
        },
        index=pd.Index(list(summary["status"]), name="Status"),
    )
    matching = (
        "Logged releases are matched with the extract by title and console, not by "
        "release date, which can move after the forecast. One forecast per "
        "release is scored. Callers choose the releases they request and the "
        "extract tracks the sales of some releases only, mostly of larger "
        "titles, so the scores below are conditional on both."
    )
    if result.include_late:
        matching += " Forecasts made after the release date are admitted."
    sections = [
        "# Outcomes of served forecasts",
        "\n".join(lines),
        "## Matching",
        matching,
        markdown_table(status),
    ]
    if summary["n_scored"] == 0:
        sections.append("No logged forecast can be scored with this extract.")
        return "\n\n".join(sections) + "\n"

    alpha = result.alpha
    scores = pd.DataFrame(result.scores()).T
    scores.index.name = "rows"
    years = result.by_year()
    years["n"] = years["n"].astype(int)
    sections += [
        _timing_text(result),
        "## Scores",
        f"Forecasts of {summary['n_scored']} releases, of which "
        f"{summary['n_censored']} were released inside the censoring window and "
        "have recorded sales that understate their lifetime sales; the "
        "uncensored row leaves them out. The intervals are central with nominal "
        f"coverage {1 - alpha:.0%}. The interval score (Gneiting and Raftery, "
        "2007) adds to the width a penalty of 2/alpha times the distance of each "
        "miss, and lower is better.",
        markdown_table(_labelled(scores, _BUNDLE_COLUMNS)),
        "## Scores by bundle",
        "Every fit of a bundle and every update of its interval level is listed "
        "on its own row. Rows score different releases, so their differences are "
        "not a comparison of the bundles.",
        markdown_table(
            _labelled(result.by_bundle(), _RECONCILED_BUNDLE_COLUMNS), index=False
        ),
        "## Coverage by release year",
        markdown_table(_labelled(years, _YEAR_COLUMNS)),
        *_miss_bounds_section(result.bounds(), alpha),
    ]
    backtests = result.backtests(seed)
    if backtests is not None:
        sections += [
            "## Backtests of interval misses",
            "The releases are put in order of release date, with those of one day "
            "in a random order. A release is a miss when its recorded sales lie "
            "outside its interval. " + _BACKTEST_TESTS.format(alpha=alpha),
            _backtest_markdown(backtests, "Rows"),
        ]
    return "\n\n".join(sections) + "\n"


def reconciliation_record(
    result: Reconciliation,
    metadata: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Collect the outcomes of served forecasts in a JSON-ready dict."""
    record: dict[str, Any] = {
        "metadata": dict(metadata or {}),
        "summary": result.summary(),
    }
    if record["summary"]["n_scored"]:
        backtests = result.backtests(seed)
        record |= {
            "timing": result.timing(),
            "scores": result.scores(),
            "by_bundle": result.by_bundle().to_dict("records"),
            "coverage_by_year": result.by_year().reset_index().to_dict("records"),
            "miss_bounds": result.bounds().reset_index().to_dict("records"),
            "backtests": None
            if backtests is None
            else backtests.reset_index().to_dict("records"),
        }
    return to_jsonable(record)


def write_reconciliation_report(
    result: Reconciliation,
    directory: str | Path,
    metadata: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> tuple[Path, Path]:
    """Write ``reconciliation.json`` and ``reconciliation.md`` to ``directory``.

    Returns
    -------
    tuple of Path
        Paths of the JSON and markdown files.
    """
    metadata = {"created": _now(), **(metadata or {})}
    directory = Path(directory)
    record = reconciliation_record(result, metadata, seed)
    json_path = _write(directory / RECONCILIATION_JSON, _dump(record))
    markdown = reconciliation_markdown(result, metadata, seed)
    return json_path, _write(directory / RECONCILIATION_MARKDOWN, markdown)
