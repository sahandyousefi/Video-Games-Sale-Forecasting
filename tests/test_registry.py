import importlib.util

import pytest
from sklearn.pipeline import Pipeline

from vgsales.config import config_from_dict, load_config
from vgsales.models.baselines import BASELINE_NAMES
from vgsales.models.boosting import (
    BOOSTING_NAMES,
    TemporalBoostingRegressor,
    make_boosting,
)
from vgsales.models.censored import CENSORED_NAMES, CensoredRegressor
from vgsales.models.combination import (
    COMBINATION_NAMES,
    CombinedRegressor,
    combination_method,
)
from vgsales.models.neural import NEURAL_NAMES
from vgsales.models.registry import (
    MODEL_NAMES,
    REGISTRY,
    component_names,
    get_spec,
    is_available,
    make_model,
    missing_dependency,
    model_params,
    required_modules,
    supports_recency_weights,
)
from vgsales.models.weighting import RecencyWeightedRegressor


@pytest.fixture
def without_xgboost(monkeypatch: pytest.MonkeyPatch) -> None:
    original = importlib.util.find_spec

    def find_spec(name: str, *args: object) -> object:
        return None if name == "xgboost" else original(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


def test_registry_covers_all_model_families() -> None:
    families = (*BASELINE_NAMES, *CENSORED_NAMES, *BOOSTING_NAMES)
    assert (*families, *NEURAL_NAMES, *COMBINATION_NAMES) == MODEL_NAMES
    for name in COMBINATION_NAMES:
        assert get_spec(name).family == "combination"
    for name in BASELINE_NAMES:
        assert REGISTRY[name].family == "baseline"
        assert REGISTRY[name].requires is None
        assert is_available(name)
    for name in CENSORED_NAMES:
        assert get_spec(name).family == "censored"
    assert is_available("tobit")
    assert get_spec("xgboost_aft").requires == "xgboost"
    for name in BOOSTING_NAMES:
        assert get_spec(name).family == "boosting"
        assert get_spec(name).requires == name
        assert get_spec(name).extra == "gbm"
    spec = get_spec("mlp")
    assert (spec.family, spec.requires, spec.extra) == ("neural", "torch", "dl")
    with pytest.raises(ValueError, match="unknown model"):
        get_spec("adaboost")


def test_baselines_take_their_configured_parameters() -> None:
    config = config_from_dict({"models": {"params": {"ridge": {"alpha": 3.0}}}})
    model = make_model("ridge", config)
    assert isinstance(model, Pipeline)
    assert model[-1].alpha == 3.0
    assert make_model("ridge", config, alpha=0.5)[-1].alpha == 0.5


def test_tobit_is_built_with_optional_recency_weights() -> None:
    config = load_config()
    model = make_model("tobit", config, alpha=2.0)
    assert isinstance(model, CensoredRegressor)
    assert model.regressor[-1].alpha == 2.0
    assert supports_recency_weights("tobit", config)
    weighted = make_model("tobit", config, half_life=4.0)
    assert isinstance(weighted, RecencyWeightedRegressor)


def test_boosting_parameters_come_from_the_config_and_the_seed() -> None:
    config = load_config()
    for name in BOOSTING_NAMES:
        params = model_params(name, config)
        assert params["random_state"] == config.seed
        assert params["n_estimators"] == 2000
        assert params["validation_years"] == 2
    params = model_params("xgboost", config, random_state=7, max_depth=3)
    assert params["random_state"] == 7
    assert params["max_depth"] == 3
    assert params["subsample"] == 0.8
    assert "random_state" not in model_params("ridge", config)
    assert model_params("xgboost_aft", config) == {"random_state": config.seed}
    assert model_params("mlp", config)["random_state"] == config.seed
    constrained = config_from_dict(
        {
            "models": {
                "evaluate": ["lightgbm"],
                "train": "lightgbm",
                "params": {"lightgbm": {"monotone": {"critic_score": 1}}},
            }
        }
    )
    params = model_params("lightgbm", constrained)
    assert params["monotone"] == {"critic_score": 1}
    # Built as the registry builds it, without the check for the library.
    model = make_boosting("lightgbm", constrained.features, **params)
    assert model.monotone == {"critic_score": 1}
    assert "monotone" not in (model.params or {})


@pytest.mark.parametrize("name", BOOSTING_NAMES)
def test_boosting_models_are_built_from_the_config(name: str) -> None:
    pytest.importorskip(name)
    config = load_config()
    model = make_model(name, config, n_estimators=50)
    assert isinstance(model, TemporalBoostingRegressor)
    assert model.config == config.features
    assert model.n_estimators == 50
    assert model.random_state == config.seed


@pytest.mark.usefixtures("without_xgboost")
def test_missing_library_is_reported() -> None:
    assert not is_available("xgboost")
    assert "vgsales[gbm]" in missing_dependency("xgboost")
    assert missing_dependency("ridge") is None
    with pytest.raises(ImportError, match="unavailable"):
        make_model("xgboost", load_config())


def test_mlp_is_built_from_the_config() -> None:
    pytest.importorskip("torch")
    from vgsales.models.neural.regressor import EmbeddingMLPRegressor

    config = load_config()
    model = make_model("mlp", config, max_epochs=5)
    assert isinstance(model, EmbeddingMLPRegressor)
    assert model.config == config.features
    assert list(model.hidden) == [128, 64]
    assert model.max_epochs == 5
    assert model.random_state == config.seed


def test_half_life_wraps_the_model_in_recency_weights() -> None:
    config = load_config()
    weighted = make_model("ridge", config, half_life=6)
    assert isinstance(weighted, RecencyWeightedRegressor)
    assert weighted.half_life == 6.0
    assert isinstance(weighted.regressor, Pipeline)
    assert isinstance(make_model("ridge", config, half_life=None), Pipeline)
    configured = config_from_dict(
        {"models": {"evaluate": ["ridge"], "params": {"ridge": {"half_life": 3}}}}
    )
    assert make_model("ridge", configured).half_life == 3.0
    assert isinstance(make_model("ridge", configured, half_life=None), Pipeline)


def test_half_life_is_rejected_where_weights_are_not_accepted() -> None:
    config = load_config()
    assert supports_recency_weights("ridge", config)
    assert supports_recency_weights("global_median", config)
    assert not supports_recency_weights("group_median", config)
    with pytest.raises(ValueError, match="does not accept sample weights"):
        make_model("group_median", config, half_life=4)
    with pytest.raises(ValueError, match="positive"):
        make_model("ridge", config, half_life=0)


def _combination_config(**combination: object) -> object:
    return config_from_dict(
        {
            "models": {
                "evaluate": ["ridge", "group_median", "xgboost", *COMBINATION_NAMES],
                "params": {"ridge": {"alpha": 4.0}},
            },
            "combination": {"components": ["ridge", "group_median"], **combination},
        }
    )


def test_combinations_are_built_from_their_components() -> None:
    config = _combination_config(inner_folds=2, min_train_years=4)
    assert [combination_method(name) for name in COMBINATION_NAMES] == [
        "mean",
        "stacked",
    ]
    with pytest.raises(ValueError, match="not a combination"):
        combination_method("ridge")
    for name in COMBINATION_NAMES:
        model = make_model(name, config)
        assert isinstance(model, CombinedRegressor)
        assert model.method == combination_method(name)
        assert [label for label, _ in model.estimators] == ["ridge", "group_median"]
        assert model.estimators[0][1][-1].alpha == 4.0
        assert (model.inner_folds, model.min_train_years) == (2, 4)
    assert make_model("combination_stacked", config, inner_folds=5).inner_folds == 5
    assert component_names("combination_mean", config) == ("ridge", "group_median")
    assert component_names("ridge", config) == ("ridge",)
    assert required_modules("combination_mean", config) == ()
    assert model_params("combination_mean", config) == {}


def test_combinations_reject_recency_weights() -> None:
    config = _combination_config()
    assert not supports_recency_weights("combination_mean", config)
    with pytest.raises(ValueError, match="does not accept sample weights"):
        make_model("combination_stacked", config, half_life=4)


@pytest.mark.usefixtures("without_xgboost")
def test_a_combination_needs_the_libraries_of_its_components() -> None:
    core = _combination_config()
    assert is_available("combination_stacked", core)
    with_xgboost = _combination_config(components=["ridge", "xgboost"])
    assert required_modules("combination_mean", with_xgboost) == ("xgboost",)
    assert not is_available("combination_mean", with_xgboost)
    hint = missing_dependency("combination_mean", with_xgboost)
    assert hint.startswith("component xgboost:")
    assert "vgsales[gbm]" in hint
    with pytest.raises(ImportError, match="component xgboost"):
        make_model("combination_stacked", with_xgboost)
    # Without a configuration the default components are checked.
    assert required_modules("combination_mean") == ("lightgbm", "catboost")
