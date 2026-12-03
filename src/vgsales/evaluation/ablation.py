r"""Drop-column ablation of feature groups on the expanding-window folds.

SHAP and permutation importance (:mod:`vgsales.explain`) describe how a
fitted model uses its inputs. They do not say how well the model does
without them, because correlated inputs can take over the role of a removed
one once the model is refitted. A drop-column ablation refits the model
without a group of columns on the same folds. Let :math:`F` be the
configured feature set, :math:`G \subset F` a group of columns and
:math:`m_k(S)` the score on fold :math:`k` of the model fitted with the
columns :math:`S`. The ablation effect of :math:`G` on fold :math:`k` is

.. math::

    \Delta_k(G) = m_k(F \setminus G) - m_k(F),

which is positive for a loss metric, and negative for :math:`R^2`, when the
group improves the forecast. The table reports the fold mean and sample
standard deviation of :math:`\Delta_k`, the number of folds on which
removing the group worsens the score, the difference of the pooled scores,
and the Wilcoxon signed-rank test of the per-fold differences with Holm's
adjustment (:mod:`vgsales.evaluation.significance`).

The effect of a group is conditional on the other groups being present.
Effects of overlapping or correlated groups do not add up, and a group with
a small effect may still carry information that another group duplicates.
Variants remove several groups at once. The default variant ``launch_day``
removes the critic score and the platform footprint (the number of
platforms and the port indicator), which are only partly known before
release; its score approximates a forecast made before reviews and ports
are known.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Final

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from vgsales.config import Config, FeatureConfig
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.evaluation.cv import CVResult, check_same_folds
from vgsales.evaluation.metrics import GREATER_IS_BETTER
from vgsales.evaluation.significance import paired_comparison
from vgsales.models.registry import make_model

FULL: Final = "full"
WITHOUT: Final = "without "
FEATURE_FREE_MODELS: Final = ("global_median", "group_median")
# CatBoost orders rows by release year for its ordered target statistics.
TIME_ORDERED_MODELS: Final = ("catboost",)


def configured_columns(features: FeatureConfig) -> tuple[str, ...]:
    """Return every input column of the feature configuration."""
    return (*features.categorical, *features.high_cardinality, *features.numeric)


def ablate(features: FeatureConfig, columns: Iterable[str]) -> FeatureConfig:
    """Return the feature configuration without ``columns``.

    Parameters
    ----------
    features : FeatureConfig
        Configured features.
    columns : iterable of str
        Configured columns to remove.

    Returns
    -------
    FeatureConfig
        Copy with the columns removed from ``categorical``,
        ``high_cardinality`` and ``numeric``.

    Raises
    ------
    ValueError
        If a column is not configured or no column is left.
    """
    removed = set(columns)
    unknown = sorted(removed - set(configured_columns(features)))
    if unknown:
        raise ValueError(f"columns {unknown} are not configured features")
    reduced = replace(
        features,
        categorical=tuple(c for c in features.categorical if c not in removed),
        high_cardinality=tuple(
            c for c in features.high_cardinality if c not in removed
        ),
        numeric=tuple(c for c in features.numeric if c not in removed),
    )
    if not configured_columns(reduced):
        raise ValueError("the ablation removes every configured feature")
    return reduced


def ablation_sets(
    groups: Mapping[str, Sequence[str]],
    variants: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Return the columns removed by every ablation.

    Parameters
    ----------
    groups : mapping of str to sequence of str
        Columns of each feature group.
    variants : mapping of str to sequence of str, optional
        Groups removed together by each variant.

    Returns
    -------
    dict of str to tuple of str
        ``full`` with no column removed, ``without <group>`` for every
        group and every variant by name, in this order.

    Raises
    ------
    ValueError
        If there is no group, a variant names an unknown group or a name is
        reserved.
    """
    if not groups:
        raise ValueError("groups must define at least one feature group")
    sets: dict[str, tuple[str, ...]] = {FULL: ()}
    for name, columns in groups.items():
        sets[f"{WITHOUT}{name}"] = tuple(columns)
    for name, members in (variants or {}).items():
        unknown = sorted(set(members) - set(groups))
        if unknown:
            raise ValueError(f"variant {name!r} names unknown groups {unknown}")
        if name in sets or name.startswith(WITHOUT):
            raise ValueError(f"variant name {name!r} is reserved")
        sets[name] = tuple(c for group in members for c in groups[group])
    return sets


def ablation_models(
    name: str,
    config: Config,
    sets: Mapping[str, Sequence[str]],
    params: Mapping[str, object] | None = None,
) -> dict[str, BaseEstimator]:
    """Build model ``name`` once per ablation set.

    Parameters
    ----------
    name : str
        Registered model that uses the configured features.
    config : Config
        Pipeline configuration.
    sets : mapping of str to sequence of str
        Output of :func:`ablation_sets`.
    params : mapping, optional
        Parameters that replace the configured ones, for example tuned ones.

    Returns
    -------
    dict of str to estimator
        Unfitted models keyed like ``sets``.

    Raises
    ------
    ValueError
        If the model ignores the feature configuration, an ablation set is
        invalid, or it removes the release year of a model that needs it to
        order the rows in time.
    """
    if name in FEATURE_FREE_MODELS:
        raise ValueError(f"{name} does not use the configured features")
    for label, columns in sets.items():
        if name in TIME_ORDERED_MODELS and RELEASE_YEAR in columns:
            raise ValueError(
                f"{name} orders its rows by {RELEASE_YEAR}, which ablation "
                f"{label!r} removes; keep {RELEASE_YEAR} in every ablation"
            )
    models = {}
    for label, columns in sets.items():
        reduced = replace(config, features=ablate(config.features, columns))
        models[label] = make_model(name, reduced, **dict(params or {}))
    return models


def ablation_table(
    results: Mapping[str, CVResult],
    sets: Mapping[str, Sequence[str]],
    metric: str,
    reference: str = FULL,
) -> pd.DataFrame:
    """Tabulate the effect of every ablation on ``metric``.

    Parameters
    ----------
    results : mapping of str to CVResult
        Cross-validation results on the same folds, keyed like ``sets``.
    sets : mapping of str to sequence of str
        Removed columns of every ablation.
    metric : str
        Metric computed for every result.
    reference : str, default "full"
        Result with all configured features.

    Returns
    -------
    pandas.DataFrame
        One row per ablation, indexed by ``ablation``, with ``removed``,
        ``mean``, ``std`` and ``pooled`` of the metric, ``delta_mean``,
        ``delta_std`` and ``delta_pooled`` (ablation minus reference),
        ``n_worse`` and ``n_folds``, and the Wilcoxon ``p_value`` and
        ``p_holm`` against the reference. The reference comes first and the
        ablations follow by decreasing harm.

    Raises
    ------
    ValueError
        If the folds differ, the reference is missing or a result lacks the
        metric.
    """
    if reference not in results:
        raise ValueError(f"results have no reference {reference!r}")
    check_same_folds(results)
    if any(metric not in result.metrics for result in results.values()):
        raise ValueError(f"metric {metric!r} was not computed for every result")
    sign = -1.0 if metric in GREATER_IS_BETTER else 1.0
    base = results[reference].per_fold[metric].to_numpy(dtype=np.float64)
    base_pooled = results[reference].summary().loc["pooled", metric]
    rows = {}
    for label, result in results.items():
        scores = result.per_fold[metric].to_numpy(dtype=np.float64)
        delta = scores - base
        pooled = result.summary().loc["pooled", metric]
        rows[label] = {
            "removed": ", ".join(sets.get(label, ())),
            "mean": float(scores.mean()),
            "std": float(scores.std(ddof=1)) if scores.size > 1 else np.nan,
            "pooled": float(pooled),
            "delta_mean": float(delta.mean()),
            "delta_std": float(delta.std(ddof=1)) if delta.size > 1 else np.nan,
            "delta_pooled": float(pooled - base_pooled),
            "n_worse": int(np.sum(sign * delta > 0)),
            "n_folds": int(delta.size),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    if len(results) > 1:
        tests = paired_comparison(results, metric=metric, reference=reference)
        table = table.join(tests.loc[:, ["p_value", "p_holm"]])
    else:
        table["p_value"] = table["p_holm"] = np.nan
    harm = sign * table["delta_mean"]
    order = [reference, *harm.drop(reference).sort_values(ascending=False).index]
    table = table.loc[order]
    table.index.name = "ablation"
    return table
