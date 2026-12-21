"""Report of the cross-validated interval scores of each method.

It joins the sections on coverage, per-fold diagnostics, the calibration of the
predictive distributions, adaptive conformal intervals, the links of the scale
model and the model confidence set with the scores of
:mod:`vgsales.evaluation.interval_cv`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vgsales.config import IDENTITY_LINK, LOG_LINK
from vgsales.evaluation.adaptive import AdaptiveConformalResult
from vgsales.evaluation.coverage import coverage_homogeneity
from vgsales.evaluation.interval_cv import (
    IntervalCVResult,
    distribution_pit_table,
    interval_comparison_table,
    pit_table,
)
from vgsales.evaluation.model_set import ModelConfidenceSet
from vgsales.evaluation.reports.adaptive import adaptive_record, adaptive_section
from vgsales.evaluation.reports.calibration import (
    grid_section,
    pit_markdown,
    pit_summary,
)
from vgsales.evaluation.reports.common import (
    dump_json,
    fold_table,
    markdown_table,
    source_lines,
    to_jsonable,
    utc_now,
    write_text,
)
from vgsales.evaluation.reports.coverage import (
    INTERVAL_COLUMNS,
    backtest_section,
    coverage_pivot,
    forecast_section,
)
from vgsales.evaluation.reports.diagnostics import (
    diagnostic_markdown,
    diagnostic_sections,
)
from vgsales.evaluation.reports.model_set import model_set_record, model_set_section
from vgsales.evaluation.reports.scale_links import scale_link_record, scale_link_section
from vgsales.evaluation.scale_links import ScaleLinkComparison
from vgsales.models.intervals import METHOD_SUMMARIES, SCALE_MODEL_METHODS

INTERVALS_JSON = "interval_metrics.json"
INTERVALS_MARKDOWN = "interval_comparison.md"


def _interval_score_table(results: Mapping[str, IntervalCVResult]) -> pd.DataFrame:
    table = interval_comparison_table(results)
    out = pd.DataFrame(index=table.index)
    mean, std = table["coverage_mean"], table["coverage_std"]
    out["Coverage mean (sd)"] = [
        f"{m:.4f} (n/a)" if np.isnan(s) else f"{m:.4f} ({s:.4f})"
        for m, s in zip(mean, std, strict=True)
    ]
    for metric, label in INTERVAL_COLUMNS:
        column = f"{metric}_pooled"
        if column in table.columns:
            out[f"{label} pooled"] = table[column]
    return out


def _average_design(settings: Mapping[str, Any]) -> str:
    weights = "equal weights"
    if settings.get("average_weighting") == "stacked":
        weights = (
            "simplex weights that minimize the CRPS on the grid over out-of-fold "
            f"quantiles of the latest {settings.get('average_inner_folds')} "
            "training years"
        )
    return f" (components: {', '.join(settings['average_components'])}; {weights})"


def interval_design(metadata: Mapping[str, Any], methods: list[str]) -> list[str]:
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
        if method == "group_conformal" and settings.get("point_model"):
            partitions = list(settings.get("group_by") or ())
            bins = settings.get("group_forecast_bins") or 0
            if bins:
                partitions.append(f"{bins} ranges of the point forecast")
            summary += (
                f" (point model: {settings['point_model']}; partitions: "
                f"{', '.join(partitions)}; an indicator for each group with at "
                f"least {settings.get('min_group_size')} calibration rows)"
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
        "\n".join(source_lines(metadata)),
        "## Methods",
        f"Central intervals at the nominal level {nominal:.0%} "
        f"(alpha = {first.alpha:g}).",
        "\n".join(interval_design(metadata, list(results))),
        "## Folds",
        "Expanding window over release years. Training rows whose title has "
        "rows in the validation block are purged.",
        markdown_table(fold_table(first.per_fold), index=False),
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
        *([] if model_set is None else model_set_section(model_set, "methods")),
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
        markdown_table(pit_markdown(pit_summary(pit_table(results)))),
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
            markdown_table(pit_markdown(summary, "KS statistic", "{:.3f}")),
        ]
    sections += grid_section(results)
    for heading, text, rows in diagnostic_sections(results):
        sections += [f"## {heading}", *([text] if text else [])]
        sections.append(diagnostic_markdown(rows))
    if scale_links is not None:
        sections += scale_link_section(scale_links)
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
        sections += forecast_section(by_forecast, first.alpha)
    if backtests is not None:
        sections += backtest_section(backtests, first.alpha)
    if adaptive:
        sections += adaptive_section(adaptive, metadata)
    figure = metadata.get("figure")
    if figure:
        sections += [
            "## Reliability figure",
            f"![Coverage by release year and genre]({figure})",
        ]
    return "\n\n".join(sections) + "\n"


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
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    extras = (by_generation, adaptive, by_forecast, backtests, model_set, scale_links)
    record = interval_record(results, by_year, by_genre, metadata, *extras)
    json_path = write_text(directory / INTERVALS_JSON, dump_json(record))
    markdown = interval_markdown(results, by_year, by_genre, metadata, *extras)
    md_path = write_text(directory / INTERVALS_MARKDOWN, markdown)
    return json_path, md_path
