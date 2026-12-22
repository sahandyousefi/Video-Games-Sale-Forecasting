"""Command that explains the boosting models.

``vgsales explain`` fits the configured boosting models on all development
years and writes their TreeSHAP importance by input column. For the first
model it adds local explanations of single titles and, when matplotlib is
installed, dependence plots of the most important ordered columns, next to
the importance and summary figures of every model. The rows explained are
development rows. The holdout is read only with ``--holdout``, which adds
the permutation importance of the first model on the holdout and compares
its ranking with the SHAP ranking.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator

from vgsales.cli.common import (
    TUNED_HELP,
    Commands,
    build_model,
    print_header,
    read_dataset,
    report_directory,
    report_metadata,
    tuned_params,
)
from vgsales.config import Config, ExplainConfig
from vgsales.data.grouping import title_key
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.dataset import Dataset
from vgsales.evaluation.reports import write_shap_report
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
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.registry import get_spec, is_available, missing_dependency
from vgsales.models.target import with_target_transform

FIGURE_DIR = Path("figures")
LOCAL_TERMS = 8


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
        colour: str | None = RELEASE_YEAR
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
    tuned = tuned_params(args, config, names)
    dataset, source = read_dataset(args, config)
    print_header(dataset, source)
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
    directory = report_directory(args, config, source)
    if directory is not None:
        directory = Path(directory)
        metadata = report_metadata(config, dataset, source)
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


def add_explain(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales explain`` to the command line."""
    parser = commands.add_parser(
        "explain",
        parents=[options],
        help="fit the boosting models on the development years and write "
        "their TreeSHAP importance",
    )
    parser.add_argument(
        "--models", nargs="+", help="boosting models (default: explain.models)"
    )
    parser.add_argument("--tuned", action="store_true", help=TUNED_HELP)
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="also compute permutation importance on the holdout",
    )
    parser.set_defaults(handler=_explain)
