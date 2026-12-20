"""Report of the probabilities that sales exceed a volume.

The probabilities are scored by :mod:`vgsales.evaluation.event_cv`, and the tail
models behind those of large volumes by :mod:`vgsales.evaluation.tails`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from vgsales.evaluation.event_cv import CLIMATOLOGY, EventEvaluation
from vgsales.evaluation.reports.common import (
    dump_json,
    fold_table,
    markdown_table,
    source_lines,
    to_jsonable,
    utc_now,
    write_text,
)
from vgsales.evaluation.reports.intervals import interval_design
from vgsales.evaluation.tails import CONSTANT, TailEvaluation
from vgsales.models.tail import EXPONENTIAL, PARETO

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
        "\n".join(source_lines(metadata, scores=False)),
        "## Design",
        "Every validation release of the expanding-window folds receives the "
        f"probability that its sales exceed {volumes} million units, one minus "
        "the predictive distribution function at that volume. Distributions "
        "that are known through quantiles on a grid are interpolated between "
        "them and completed with exponential tails on the log(1 + sales) "
        "scale, so their probabilities beyond the outermost level rest on that "
        f"assumption. {_tail_design(evaluation, metadata)}{CLIMATOLOGY} is the "
        "share of the training releases of the fold above the volume.",
        "\n".join(interval_design(metadata, methods)),
        "## Folds",
        markdown_table(fold_table(evaluation.folds), index=False),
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
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    json_path = write_text(
        directory / EVENT_JSON, dump_json(event_record(evaluation, metadata))
    )
    markdown = event_markdown(evaluation, metadata)
    return json_path, write_text(directory / EVENT_MARKDOWN, markdown)
