"""Report of the holdout comparison of a champion and a challenger.

The differences carry title-group bootstrap intervals
(:mod:`vgsales.evaluation.bootstrap`).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vgsales.evaluation.bootstrap import CHALLENGER, CHAMPION, BootstrapComparison
from vgsales.evaluation.reports.common import (
    METRIC_LABELS,
    dump_json,
    markdown_table,
    source_lines,
    to_jsonable,
    utc_now,
    write_text,
)

_SUBSET_TITLES = {
    "all": "All holdout rows",
    "uncensored": "Uncensored holdout rows",
}


def challenge_stem(champion: str, challenger: str) -> str:
    """Return the file stem of the challenge report of two models."""
    return f"challenge_{champion}_vs_{challenger}"


def _bootstrap_table(comparison: BootstrapComparison) -> pd.DataFrame:
    table = comparison.table
    out = pd.DataFrame(index=pd.Index([METRIC_LABELS.get(m, m) for m in table.index]))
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
    label = METRIC_LABELS.get(metric, metric)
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
        "\n".join(source_lines(metadata)),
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
    metadata = {"created": utc_now(), **(metadata or {})}
    directory = Path(directory)
    stem = challenge_stem(champion, challenger)
    record = challenge_record(champion, challenger, comparisons, metadata)
    json_path = write_text(directory / f"{stem}.json", dump_json(record))
    markdown = challenge_markdown(champion, challenger, comparisons, metadata)
    md_path = write_text(directory / f"{stem}.md", markdown)
    return json_path, md_path
