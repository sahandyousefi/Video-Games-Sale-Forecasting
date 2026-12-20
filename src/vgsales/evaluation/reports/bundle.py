"""Reports of a serving bundle and of the updates of its working level.

The bundle report holds the calibration of the bundle and its point and interval
scores on the holdout, with backtests of its interval misses
(:mod:`vgsales.serving.bundle`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from vgsales.config import LOG_LINK
from vgsales.evaluation.reports.common import (
    dump_json,
    labelled,
    markdown_table,
    source_lines,
    to_jsonable,
    utc_now,
    write_text,
)
from vgsales.evaluation.reports.coverage import (
    BACKTEST_TESTS,
    INTERVAL_COLUMNS,
    YEAR_COLUMNS,
    backtest_markdown,
    miss_bounds_section,
)

BUNDLE_COLUMNS = (*INTERVAL_COLUMNS, ("mae_log", "MAE log"), ("r2_log", "R^2 log"))
_LEVEL_COLUMNS = (
    ("n", "Releases"),
    ("level", "Level"),
    ("miscoverage", "Miscoverage"),
    ("gamma", "Step size"),
    ("next_level", "Next level"),
    ("quantile", "Next quantile"),
    ("capped", "Clipped"),
)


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


def _bundle_backtest_section(backtests: pd.DataFrame, alpha: float) -> list[str]:
    return [
        "## Backtests of interval misses",
        "The holdout releases are put in order of release month, with the "
        "releases of one month in a random order drawn with the configured "
        "seed, and a release is a miss when its observed sales lie outside its "
        "interval. " + BACKTEST_TESTS.format(alpha=alpha) + " The sales of "
        "right-censored releases are accumulated over a short period before the "
        "snapshot and understate their lifetime sales, so their misses fall "
        "below the interval more often; the uncensored row leaves them out.",
        backtest_markdown(backtests, "Rows"),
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
    lines = source_lines(metadata)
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
        markdown_table(labelled(scores_table, BUNDLE_COLUMNS)),
        "## Coverage by release year",
        "Wilson 95% intervals treat the rows of a year as independent, which "
        "understates the uncertainty when releases of one year share market "
        "conditions. The finite-sample guarantee assumes that the holdout years "
        "are exchangeable with the calibration years; departures from the "
        "nominal level measure the drift between them.",
        markdown_table(labelled(years, YEAR_COLUMNS)),
    ]
    if bounds is not None:
        sections += miss_bounds_section(bounds, summary["alpha"])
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
    metadata = {"created": utc_now(), **(metadata or {})}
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
    json_path = write_text(directory / f"bundle_{name}.json", dump_json(record))
    markdown = bundle_markdown(summary, scores, by_year, metadata, backtests, bounds)
    md_path = write_text(directory / f"bundle_{name}.md", markdown)
    return json_path, md_path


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
    lines = source_lines(metadata, scores=False)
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
        markdown_table(labelled(history, _LEVEL_COLUMNS)),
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
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    record = to_jsonable({"metadata": metadata, "bundle": summary})
    name = summary["model"]
    json_path = write_text(directory / f"bundle_levels_{name}.json", dump_json(record))
    markdown = level_markdown(summary, metadata)
    md_path = write_text(directory / f"bundle_levels_{name}.md", markdown)
    return json_path, md_path
