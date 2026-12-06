import numpy as np
import pytest

from vgsales.config import FeatureConfig, load_config
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import prepare_dataset
from vgsales.evaluation.ablation import (
    FULL,
    ablate,
    ablation_models,
    ablation_sets,
    ablation_table,
    configured_columns,
)
from vgsales.evaluation.cv import compare_models
from vgsales.features.prerelease import GROUP_COLUMN

GROUPS = {"genre": ["genre"], "critic": ["critic_score", "critic_missing"]}


@pytest.fixture(scope="module")
def results() -> tuple[dict, dict]:
    config = load_config()
    X, y = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=700), seed=5), config
    ).development()
    sets = ablation_sets(GROUPS, {"both": ["genre", "critic"]})
    models = ablation_models("ridge", config, sets)
    cv = ExpandingWindowSplit(n_splits=3, min_train_years=6, group_column=GROUP_COLUMN)
    return compare_models(models, X, y, cv, metrics=("rmsle", "r2_log")), sets


def test_ablate_removes_columns_from_every_block() -> None:
    features = FeatureConfig()
    reduced = ablate(features, ["genre", "publisher", "critic_score"])
    assert reduced.categorical == ("console",)
    assert reduced.high_cardinality == ("developer", "franchise_key")
    assert "critic_score" not in reduced.numeric
    assert len(configured_columns(reduced)) == len(configured_columns(features)) - 3
    assert ablate(features, []) == features
    with pytest.raises(ValueError, match="not configured"):
        ablate(features, ["na_sales"])
    with pytest.raises(ValueError, match="every configured feature"):
        ablate(features, configured_columns(features))


def test_ablation_sets_list_the_full_model_groups_and_variants() -> None:
    sets = ablation_sets(GROUPS, {"both": ["genre", "critic"]})
    assert list(sets) == [FULL, "without genre", "without critic", "both"]
    assert sets[FULL] == ()
    assert sets["both"] == ("genre", "critic_score", "critic_missing")
    with pytest.raises(ValueError, match="at least one"):
        ablation_sets({})
    with pytest.raises(ValueError, match="unknown groups"):
        ablation_sets(GROUPS, {"launch_day": ["footprint"]})
    with pytest.raises(ValueError, match="reserved"):
        ablation_sets(GROUPS, {"full": ["genre"]})


def test_ablation_models_drop_the_columns_from_the_inputs() -> None:
    config = load_config()
    X, y = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=300), seed=6), config
    ).development()
    sets = ablation_sets(GROUPS)
    models = ablation_models("ridge", config, sets, {"alpha": 2.0})
    assert list(models) == list(sets)
    names = {}
    for label, model in models.items():
        assert model.get_params()["ridge__alpha"] == 2.0
        model.fit(X, np.log1p(y))
        names[label] = list(model[0].named_steps["columns"].get_feature_names_out())
    assert any("genre" in n for n in names[FULL])
    assert not any("genre" in n for n in names["without genre"])
    assert not any("critic" in n for n in names["without critic"])
    assert len(names["without critic"]) == len(names[FULL]) - 2


def test_ablation_models_reject_unsuitable_models() -> None:
    config = load_config()
    with pytest.raises(ValueError, match="does not use the configured features"):
        ablation_models("group_median", config, ablation_sets(GROUPS))
    trend = ablation_sets({"trend": ["release_year"]})
    with pytest.raises(ValueError, match="keep release_year"):
        ablation_models("catboost", config, trend)


def test_ablation_table(results) -> None:
    cv_results, sets = results
    table = ablation_table(cv_results, sets, "rmsle")
    assert table.index[0] == FULL
    assert set(table.index) == set(sets)
    full = table.loc[FULL]
    assert (full["delta_mean"], full["delta_pooled"], full["n_worse"]) == (0, 0, 0)
    assert np.isnan(full["p_holm"])
    assert table.loc["both", "removed"] == "genre, critic_score, critic_missing"
    assert list(table["delta_mean"].iloc[1:]) == sorted(
        table["delta_mean"].iloc[1:], reverse=True
    )
    for label in sets:
        scores = cv_results[label].per_fold["rmsle"]
        base = cv_results[FULL].per_fold["rmsle"]
        assert table.loc[label, "mean"] == pytest.approx(scores.mean())
        assert table.loc[label, "delta_mean"] == pytest.approx((scores - base).mean())
        assert table.loc[label, "n_worse"] == int(((scores - base) > 0).sum())
    assert (table["p_holm"].iloc[1:].between(0.0, 1.0)).all()


def test_ablation_table_orients_r2_and_checks_inputs(results) -> None:
    cv_results, sets = results
    table = ablation_table(cv_results, sets, "r2_log")
    harm = -table["delta_mean"].iloc[1:]
    assert list(harm) == sorted(harm, reverse=True)
    for label in sets:
        delta = (
            cv_results[label].per_fold["r2_log"] - cv_results[FULL].per_fold["r2_log"]
        )
        assert table.loc[label, "n_worse"] == int((delta < 0).sum())
    with pytest.raises(ValueError, match="no reference"):
        ablation_table(
            {k: v for k, v in cv_results.items() if k != FULL}, sets, "rmsle"
        )
    with pytest.raises(ValueError, match="was not computed"):
        ablation_table(cv_results, sets, "mae")


def test_single_result_has_no_tests(results) -> None:
    cv_results, sets = results
    table = ablation_table({FULL: cv_results[FULL]}, sets, "rmsle")
    assert list(table.index) == [FULL]
    assert np.isnan(table.loc[FULL, "p_value"])


def test_default_groups_cover_the_configured_features() -> None:
    config = load_config()
    grouped = [c for columns in config.ablation.groups.values() for c in columns]
    assert sorted(grouped) == sorted(configured_columns(config.features))
    sets = ablation_sets(config.ablation.groups, config.ablation.variants)
    assert set(sets["launch_day"]) == {
        "critic_score",
        "critic_missing",
        "n_platforms",
        "is_port",
    }
    reduced = ablate(config.features, sets["launch_day"])
    assert set(configured_columns(reduced)) == set(
        configured_columns(config.features)
    ) - set(sets["launch_day"])
