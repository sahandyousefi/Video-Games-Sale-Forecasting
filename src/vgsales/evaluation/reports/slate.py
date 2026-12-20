"""Report of the forecasts of the total sales of each validation year.

The totals are forecast with and without a shared year effect
(:mod:`vgsales.evaluation.slate`).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import pandas as pd

from vgsales.evaluation.reports.common import (
    dump_json,
    fold_table,
    markdown_table,
    source_lines,
    to_jsonable,
    utc_now,
    write_text,
    year_range,
)
from vgsales.evaluation.slate import SLATE_METHODS, SlateEvaluation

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
            "validation years": year_range(effects["val_start"], effects["val_end"]),
            "residual years": year_range(effects["first_year"], last),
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
        "\n".join(source_lines(metadata, scores=False)),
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
        markdown_table(fold_table(evaluation.folds), index=False),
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
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    json_path = write_text(
        directory / SLATE_JSON, dump_json(slate_record(evaluation, metadata))
    )
    md_path = write_text(
        directory / SLATE_MARKDOWN, slate_markdown(evaluation, metadata)
    )
    return json_path, md_path
