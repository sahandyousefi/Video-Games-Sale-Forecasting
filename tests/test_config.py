from datetime import date
from pathlib import Path

import pytest

from vgsales.config import (
    Config,
    EventConfig,
    IntervalConfig,
    config_from_dict,
    load_config,
)
from vgsales.evaluation.bootstrap import BOOTSTRAP_METRICS
from vgsales.models.weighted_conformal import SHIFT_CATEGORICAL, SHIFT_NUMERIC


def test_default_file_loads() -> None:
    cfg = load_config()
    assert cfg.target.column == "total_sales"
    assert cfg.target.transform == "log1p"
    assert cfg.split.holdout_years == 3
    assert "console" in cfg.features.categorical


def test_default_file_matches_dataclass_defaults() -> None:
    assert load_config() == Config()


def test_smearing_settings() -> None:
    assert load_config().target.retransform == "naive"
    cfg = config_from_dict(
        {"target": {"retransform": "smearing", "smearing_years": None}}
    )
    assert cfg.target.retransform == "smearing"
    assert cfg.target.smearing_years is None


def test_partial_mapping_uses_defaults() -> None:
    cfg = config_from_dict({"split": {"cv_folds": 3}})
    assert cfg.split.cv_folds == 3
    assert cfg.split.holdout_years == Config().split.holdout_years


def test_lists_are_stored_as_tuples() -> None:
    cfg = config_from_dict({"features": {"categorical": ["genre"], "numeric": []}})
    assert cfg.features.categorical == ("genre",)
    assert cfg.features.numeric == ()


def test_round_trip_through_dict() -> None:
    cfg = load_config()
    assert config_from_dict(cfg.to_dict()) == cfg


@pytest.mark.parametrize(
    "raw",
    [
        {"unknown": 1},
        {"split": {"folds": 5}},
        {"split": {"cv_folds": 1}},
        {"split": {"holdout_years": 0}},
        {"target": {"transform": "sqrt"}},
        {"target": {"retransform": "mean"}},
        {"target": {"transform": "identity", "retransform": "smearing"}},
        {"target": {"smearing_years": 0}},
        {"data": {"min_release_year": 2000, "max_release_year": 1990}},
        {"data": {"snapshot_date": "2024-13-01"}},
        {"features": {"categorical": ["genre"], "numeric": ["genre"]}},
        {"features": {"target_encoding_smoothing": -1.0}},
    ],
)
def test_invalid_values_raise_value_error(raw: dict) -> None:
    with pytest.raises(ValueError):
        config_from_dict(raw)


@pytest.mark.parametrize(
    "raw",
    [
        {"seed": "42"},
        {"split": {"cv_folds": 5.0}},
        {"split": {"gap_years": True}},
        {"target": {"smearing_years": 1.5}},
        {"data": []},
    ],
)
def test_wrong_types_raise_type_error(raw: dict) -> None:
    with pytest.raises(TypeError):
        config_from_dict(raw)


def test_load_from_custom_path(tmp_path: Path) -> None:
    path = tmp_path / "custom.yaml"
    path.write_text("seed: 7\nsplit:\n  holdout_years: 2\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg.seed == 7
    assert cfg.split.holdout_years == 2


def test_empty_file_gives_defaults(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    assert load_config(path) == Config()


def test_unquoted_yaml_date_is_normalised(tmp_path: Path) -> None:
    path = tmp_path / "dated.yaml"
    path.write_text("data:\n  snapshot_date: 2024-06-30\n", encoding="utf-8")
    assert load_config(path).data.snapshot_date == "2024-06-30"


def test_model_section_defaults() -> None:
    models = load_config().models
    assert models.evaluate == (
        "global_median",
        "group_median",
        "ridge",
        "xgboost",
        "lightgbm",
        "catboost",
        "mlp",
        "combination_mean",
        "combination_stacked",
    )
    assert models.train == "ridge"
    assert models.params_for("ridge") == {"alpha": 1.0}
    assert models.params_for("global_median") == {}


def test_model_params_are_copied() -> None:
    models = load_config().models
    models.params_for("ridge")["alpha"] = 99.0
    assert models.params_for("ridge") == {"alpha": 1.0}


def test_omitted_params_default_to_the_listed_models() -> None:
    cfg = config_from_dict({"models": {"evaluate": ["global_median", "xgboost"]}})
    assert set(cfg.models.params) == {"xgboost", "ridge"}
    assert cfg.models.params_for("xgboost")["n_estimators"] == 2000
    assert cfg.models.params_for("global_median") == {}


def test_model_section_from_mapping() -> None:
    cfg = config_from_dict(
        {"models": {"evaluate": ["ridge"], "train": "ridge", "params": {}}}
    )
    assert cfg.models.evaluate == ("ridge",)
    assert cfg.models.params == {}
    assert cfg.output.model_dir == "models"


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"models": {"evaluate": []}}, ValueError),
        ({"models": {"evaluate": ["ridge", "ridge"]}}, ValueError),
        (
            {"models": {"evaluate": ["ridge"], "params": {"xgboost": {"depth": 3}}}},
            ValueError,
        ),
        ({"models": {"params": {"ridge": 1.0}}}, TypeError),
        ({"models": {"params": [1]}}, TypeError),
        ({"models": {"train": ""}}, TypeError),
        ({"output": {"figures": "x"}}, ValueError),
    ],
)
def test_invalid_model_and_output_sections(raw: dict, error: type) -> None:
    with pytest.raises(error):
        config_from_dict(raw)


def test_series_section_defaults() -> None:
    series = load_config().series
    assert series.by == ("genre", "platform_family")
    assert series.reference in series.models
    assert series.params_for("gru")["input_length"] == 24
    assert series.params_for("ets") == {}
    plain = config_from_dict({"series": {"models": ["ets", "seasonal_naive"]}})
    assert plain.series.params == {}
    dated = config_from_dict({"series": {"start": date(2000, 1, 1)}})
    assert dated.series.start == "2000-01-01"


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"series": {"models": ["arima"]}}, ValueError),
        ({"series": {"models": ["ets"], "reference": "seasonal_naive"}}, ValueError),
        ({"series": {"by": []}}, ValueError),
        ({"series": {"by": ["na_sales"]}}, ValueError),
        ({"series": {"horizon": 0}}, ValueError),
        ({"series": {"min_history": 1}}, ValueError),
        (
            {"series": {"models": ["ets"], "reference": "ets", "params": {"gru": {}}}},
            ValueError,
        ),
        ({"series": {"params": {"gru": 3}}}, TypeError),
        ({"series": {"n_origins": 2.5}}, TypeError),
    ],
)
def test_invalid_series_section(raw: dict, error: type) -> None:
    with pytest.raises(error):
        config_from_dict(raw)


def test_tuning_section_defaults() -> None:
    cfg = load_config()
    assert cfg.tuning.n_trials == 50
    assert cfg.tuning.timeout is None
    assert cfg.tuning.metric == "rmsle"
    assert cfg.output.tuned_dir == "configs/tuned"
    budget = config_from_dict({"tuning": {"n_trials": None, "timeout": 600}})
    assert budget.tuning.n_trials is None
    assert budget.tuning.timeout == 600


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"tuning": {"n_trials": None}}, ValueError),
        ({"tuning": {"n_trials": 0}}, ValueError),
        ({"tuning": {"n_trials": 2.5}}, TypeError),
        ({"tuning": {"timeout": 0}}, ValueError),
        ({"tuning": {"timeout": "1h"}}, TypeError),
        ({"tuning": {"metric": "mape"}}, ValueError),
        ({"tuning": {"n_warmup_steps": -1}}, ValueError),
        ({"tuning": {"sampler": "random"}}, ValueError),
    ],
)
def test_invalid_tuning_section(raw: dict, error: type) -> None:
    with pytest.raises(error):
        config_from_dict(raw)


def test_recency_section_defaults() -> None:
    cfg = load_config()
    assert cfg.recency.models == ("ridge", "lightgbm")
    assert cfg.recency.candidates == (2.0, 4.0, 8.0, 16.0)
    assert cfg.recency.metric == "rmsle"
    custom = config_from_dict({"recency": {"models": ["xgboost"], "candidates": [3]}})
    assert custom.recency.models == ("xgboost",)
    assert custom.recency.candidates == (3.0,)


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"recency": {"models": []}}, ValueError),
        ({"recency": {"models": ["ridge", "ridge"]}}, ValueError),
        ({"recency": {"candidates": []}}, ValueError),
        ({"recency": {"candidates": [0]}}, ValueError),
        ({"recency": {"candidates": [float("inf")]}}, ValueError),
        ({"recency": {"candidates": [4, 4.0]}}, ValueError),
        ({"recency": {"candidates": [True]}}, TypeError),
        ({"recency": {"candidates": ["8"]}}, TypeError),
        ({"recency": {"metric": "mape"}}, ValueError),
    ],
)
def test_invalid_recency_section(raw: dict, error: type) -> None:
    with pytest.raises(error):
        config_from_dict(raw)


def test_censoring_section() -> None:
    cfg = load_config()
    assert cfg.censoring.models == ("tobit", "xgboost_aft")
    assert cfg.censoring.half_lives == (0.25, 0.5, 1.0)
    assert cfg.censoring.metric == "rmsle"
    custom = config_from_dict({"censoring": {"models": ["tobit"], "half_lives": [2]}})
    assert custom.censoring.models == ("tobit",)
    assert custom.censoring.half_lives == (2.0,)


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"censoring": {"models": []}}, ValueError),
        ({"censoring": {"models": ["tobit", "tobit"]}}, ValueError),
        ({"censoring": {"models": [""]}}, TypeError),
        ({"censoring": {"half_lives": []}}, ValueError),
        ({"censoring": {"half_lives": [0]}}, ValueError),
        ({"censoring": {"half_lives": [float("inf")]}}, ValueError),
        ({"censoring": {"half_lives": [1, 1.0]}}, ValueError),
        ({"censoring": {"half_lives": [True]}}, TypeError),
        ({"censoring": {"metric": "r2"}}, ValueError),
    ],
)
def test_invalid_censoring_section(raw: dict, error: type) -> None:
    with pytest.raises(error):
        config_from_dict(raw)


def test_stability_section() -> None:
    cfg = load_config()
    assert cfg.stability.models == ("xgboost", "lightgbm", "catboost")
    assert cfg.stability.n_seeds == 5
    assert cfg.stability.metric == "rmsle"
    custom = config_from_dict({"stability": {"models": ["mlp"], "n_seeds": 2}})
    assert custom.stability.models == ("mlp",)
    for raw, error in (
        ({"models": []}, ValueError),
        ({"models": ["lightgbm", "lightgbm"]}, ValueError),
        ({"models": [""]}, TypeError),
        ({"n_seeds": 1}, ValueError),
        ({"n_seeds": 2.5}, TypeError),
        ({"metric": "auc"}, ValueError),
    ):
        with pytest.raises(error):
            config_from_dict({"stability": raw})


def test_monotone_section() -> None:
    cfg = load_config()
    assert cfg.monotone.models == ("xgboost", "lightgbm", "catboost")
    assert cfg.monotone.constraints == {"critic_score": 1}
    assert cfg.monotone.column == "critic_score"
    assert cfg.monotone.fixed == {"critic_missing": 0}
    assert (cfg.monotone.n_grid, cfg.monotone.metric) == (20, "rmsle")
    custom = config_from_dict(
        {
            "monotone": {
                "models": ["lightgbm"],
                "constraints": {"critic_score": 1, "n_platforms": 1},
                "column": "n_platforms",
                "fixed": {},
            }
        }
    )
    assert custom.monotone.column == "n_platforms"
    assert custom.monotone.fixed == {}
    for raw, error in (
        ({"models": []}, ValueError),
        ({"models": ["xgboost", "xgboost"]}, ValueError),
        ({"constraints": {}}, ValueError),
        ({"constraints": {"critic_score": 0}}, ValueError),
        ({"constraints": {"critic_score": True}}, ValueError),
        ({"constraints": {"na_sales": 1}, "column": "na_sales"}, ValueError),
        ({"column": "n_platforms"}, ValueError),
        ({"fixed": {"critic_score": 5}}, ValueError),
        ({"fixed": [1]}, TypeError),
        ({"n_grid": 1}, ValueError),
        ({"metric": "auc"}, ValueError),
    ):
        with pytest.raises(error):
            config_from_dict({"monotone": raw})


def test_event_section_defaults() -> None:
    events = load_config().events
    assert events == EventConfig()
    assert events.methods == ("gaussian", "student_t", "conformal_distribution")
    assert events.thresholds == (0.1, 0.5, 1.0)
    assert (events.band_level, events.n_resamples) == (0.9, 200)


def test_interval_section_defaults() -> None:
    cfg = load_config()
    assert cfg.intervals.alpha == pytest.approx(0.1)
    assert cfg.intervals.quantile_params["validation_years"] == 2
    assert cfg.intervals.methods == ("quantile", "conformal", "cqr")
    assert cfg.intervals.point_model == "lightgbm"
    assert cfg.intervals.calibration_years == 2
    assert cfg.intervals.mondrian_by == ("genre",)
    assert cfg.intervals.min_group_size == 50
    assert cfg.intervals.group_by == ("genre", "platform_generation")
    assert cfg.intervals.group_forecast_bins == 3
    assert cfg.intervals.weighted_categorical == SHIFT_CATEGORICAL
    assert cfg.intervals.weighted_numeric == SHIFT_NUMERIC
    assert cfg.intervals.weighted_C == 1.0
    assert cfg.intervals.weighted_clip == pytest.approx(0.01)
    assert cfg.intervals.weighted_min_batch == 10
    assert cfg.intervals.scale_model == "ridge"
    assert cfg.intervals.scale_folds == 3
    assert cfg.intervals.scale_floor == pytest.approx(0.05)
    assert cfg.intervals.scale_link == "identity"
    assert cfg.intervals.bundle_method == "conformal"
    assert cfg.intervals.bundle_gamma == pytest.approx(0.25)
    assert cfg.intervals.n_levels == 19
    assert cfg.intervals.recalibration_base == "student_t"
    assert cfg.intervals.mixture_components == 3
    assert cfg.intervals.mixture_min_scale == pytest.approx(0.01)
    assert cfg.intervals.conformal_distribution_scaled is True
    assert cfg.intervals.conformal_distribution_tail == "pareto"
    assert cfg.intervals.tail_share == pytest.approx(0.1)
    assert cfg.intervals.average_components == (
        "student_t",
        "conformal_distribution",
        "quantile_grid",
    )
    assert cfg.intervals.average_weighting == "stacked"
    assert cfg.intervals.average_inner_folds == 3
    assert cfg.intervals.average_min_train_years == 5
    assert cfg.intervals.adaptive_years == 10
    assert cfg.intervals.adaptive_gammas == (0.1, 0.25, 0.5)
    assert cfg.intervals.forecast_bins == 5
    skipped = config_from_dict({"intervals": {"adaptive_years": None}})
    assert skipped.intervals.adaptive_years is None
    integral = config_from_dict({"intervals": {"adaptive_gammas": [1]}})
    assert integral.intervals.adaptive_gammas == (1.0,)
    mondrian = config_from_dict({"intervals": {"bundle_method": "mondrian"}})
    assert mondrian.intervals.bundle_method == "mondrian"
    in_sample = config_from_dict({"intervals": {"scale_folds": None}})
    assert in_sample.intervals.scale_folds is None
    assert IntervalConfig().weighted_numeric == SHIFT_NUMERIC
    assert config_from_dict({"intervals": {"alpha": 0.2}}).intervals.alpha == 0.2
    custom = config_from_dict({"intervals": {"quantile_params": {"num_leaves": 15}}})
    assert custom.intervals.quantile_params == {"num_leaves": 15}


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"intervals": {"alpha": 0.0}}, ValueError),
        ({"intervals": {"alpha": 1}}, ValueError),
        ({"intervals": {"alpha": "0.1"}}, TypeError),
        ({"intervals": {"alpha": True}}, TypeError),
        ({"intervals": {"quantile_params": [1, 2]}}, TypeError),
        ({"intervals": {"quantile_params": {"alpha": 0.3}}}, ValueError),
        ({"intervals": {"quantile_params": {"quantile": 0.3}}}, ValueError),
        ({"intervals": {"level": 0.9}}, ValueError),
        ({"intervals": {"methods": []}}, ValueError),
        ({"intervals": {"bundle_method": "weighted"}}, ValueError),
        ({"intervals": {"bundle_method": "cqr"}}, ValueError),
        ({"intervals": {"methods": ["conformal", "conformal"]}}, ValueError),
        ({"intervals": {"point_model": ""}}, TypeError),
        ({"intervals": {"calibration_years": 0}}, ValueError),
        ({"intervals": {"calibration_years": 1.5}}, TypeError),
        ({"intervals": {"mondrian_by": []}}, ValueError),
        ({"intervals": {"mondrian_by": ["na_sales"]}}, ValueError),
        ({"intervals": {"min_group_size": 0}}, ValueError),
        ({"intervals": {"group_by": ["genre", "genre"]}}, ValueError),
        ({"intervals": {"group_by": ["forecast"]}}, ValueError),
        ({"intervals": {"group_by": ["pal_sales"]}}, ValueError),
        ({"intervals": {"group_by": [""]}}, TypeError),
        ({"intervals": {"group_forecast_bins": 1}}, ValueError),
        ({"intervals": {"group_forecast_bins": -1}}, ValueError),
        ({"intervals": {"group_by": [], "group_forecast_bins": 0}}, ValueError),
        ({"intervals": {"min_group_size": 2.5}}, TypeError),
        (
            {"intervals": {"weighted_categorical": [], "weighted_numeric": []}},
            ValueError,
        ),
        ({"intervals": {"weighted_numeric": ["release_year"]}}, ValueError),
        ({"intervals": {"weighted_numeric": ["jp_sales"]}}, ValueError),
        ({"intervals": {"weighted_categorical": ["genre", "genre"]}}, ValueError),
        ({"intervals": {"weighted_categorical": [3]}}, TypeError),
        ({"intervals": {"weighted_C": 0}}, ValueError),
        ({"intervals": {"weighted_C": "1"}}, TypeError),
        ({"intervals": {"weighted_clip": 0.5}}, ValueError),
        ({"intervals": {"weighted_min_batch": 0}}, ValueError),
        ({"intervals": {"weighted_min_batch": 1.5}}, TypeError),
        ({"intervals": {"scale_model": ""}}, TypeError),
        ({"intervals": {"scale_folds": 1}}, ValueError),
        ({"intervals": {"scale_folds": 2.0}}, TypeError),
        ({"intervals": {"scale_floor": 0}}, ValueError),
        ({"intervals": {"scale_link": "sqrt"}}, ValueError),
        ({"intervals": {"adaptive_years": 0}}, ValueError),
        ({"intervals": {"adaptive_years": 2.5}}, TypeError),
        ({"intervals": {"adaptive_gammas": []}}, ValueError),
        ({"intervals": {"adaptive_gammas": [0.0]}}, ValueError),
        ({"intervals": {"adaptive_gammas": [0.1, 0.1]}}, ValueError),
        ({"intervals": {"adaptive_gammas": ["0.1"]}}, TypeError),
        ({"intervals": {"bundle_gamma": 0}}, ValueError),
        ({"intervals": {"bundle_gamma": float("inf")}}, ValueError),
        ({"intervals": {"bundle_gamma": "0.25"}}, TypeError),
        ({"intervals": {"scale_floor": 1.5}}, ValueError),
        ({"intervals": {"scale_floor": "0.1"}}, TypeError),
        ({"intervals": {"n_levels": 0}}, ValueError),
        ({"intervals": {"n_levels": 19.0}}, TypeError),
        ({"intervals": {"recalibration_base": "quantile_grid"}}, ValueError),
        ({"intervals": {"mixture_components": 0}}, ValueError),
        ({"intervals": {"mixture_components": 2.0}}, TypeError),
        ({"intervals": {"mixture_min_scale": 0.0}}, ValueError),
        ({"intervals": {"mixture_min_scale": float("inf")}}, ValueError),
        ({"intervals": {"mixture_min_scale": "0.01"}}, TypeError),
        ({"intervals": {"conformal_distribution_scaled": 1}}, TypeError),
        ({"intervals": {"conformal_distribution_tail": "gamma"}}, ValueError),
        ({"intervals": {"tail_share": 0.6}}, ValueError),
        ({"intervals": {"tail_share": "0.1"}}, TypeError),
        ({"intervals": {"average_components": ["gaussian"]}}, ValueError),
        ({"intervals": {"average_components": ["gaussian", "cqr"]}}, ValueError),
        (
            {"intervals": {"average_components": ["gaussian", "quantile_average"]}},
            ValueError,
        ),
        ({"intervals": {"average_components": ["gaussian", "gaussian"]}}, ValueError),
        ({"intervals": {"average_weighting": "median"}}, ValueError),
        ({"events": {"methods": []}}, ValueError),
        ({"events": {"methods": ["conformal"]}}, ValueError),
        ({"events": {"methods": ["gaussian", "gaussian"]}}, ValueError),
        ({"events": {"methods": "gaussian"}}, TypeError),
        ({"events": {"thresholds": []}}, ValueError),
        ({"events": {"thresholds": [1.0, 0.5]}}, ValueError),
        ({"events": {"thresholds": [-0.5]}}, ValueError),
        ({"events": {"thresholds": ["1"]}}, TypeError),
        ({"events": {"band_level": 1.0}}, ValueError),
        ({"events": {"n_resamples": 1}}, ValueError),
        ({"intervals": {"average_inner_folds": 0}}, ValueError),
        ({"intervals": {"average_min_train_years": 2.0}}, TypeError),
        ({"intervals": {"forecast_bins": 1}}, ValueError),
        ({"intervals": {"forecast_bins": 5.0}}, TypeError),
    ],
)
def test_invalid_interval_section(raw: dict, error: type) -> None:
    with pytest.raises(error):
        config_from_dict(raw)


def test_slate_section() -> None:
    cfg = load_config()
    assert cfg.slate.year_effect_years == 8
    assert cfg.slate.min_train_years == 5
    assert cfg.slate.n_draws == 10_000
    custom = config_from_dict({"slate": {"year_effect_years": 4, "n_draws": 500}})
    assert custom.slate.year_effect_years == 4
    assert custom.slate.n_draws == 500


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"slate": {"year_effect_years": 1}}, ValueError),
        ({"slate": {"year_effect_years": 8.0}}, TypeError),
        ({"slate": {"min_train_years": 0}}, ValueError),
        ({"slate": {"n_draws": 99}}, ValueError),
        ({"slate": {"alpha": 0.1}}, ValueError),
    ],
)
def test_invalid_slate_section(raw: dict, error: type) -> None:
    with pytest.raises(error):
        config_from_dict(raw)


def test_decisions_section() -> None:
    cfg = load_config()
    assert cfg.decisions.methods == ("gaussian", "student_t")
    assert cfg.decisions.underage_costs == (1.0, 3.0, 9.0)
    assert cfg.decisions.overage_cost == 1.0
    assert cfg.decisions.n_thresholds == 200
    custom = config_from_dict(
        {
            "decisions": {
                "methods": ["quantile_grid"],
                "underage_costs": [4],
                "overage_cost": 2,
            }
        }
    )
    assert custom.decisions.methods == ("quantile_grid",)
    assert custom.decisions.underage_costs == (4.0,)
    assert custom.decisions.overage_cost == 2.0


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"decisions": {"methods": []}}, ValueError),
        ({"decisions": {"methods": ["conformal"]}}, ValueError),
        ({"decisions": {"methods": ["gaussian", "gaussian"]}}, ValueError),
        ({"decisions": {"methods": "gaussian"}}, TypeError),
        ({"decisions": {"underage_costs": []}}, ValueError),
        ({"decisions": {"underage_costs": [1, 1.0]}}, ValueError),
        ({"decisions": {"underage_costs": [-1.0]}}, ValueError),
        ({"decisions": {"overage_cost": "one"}}, TypeError),
        ({"decisions": {"n_thresholds": 1}}, ValueError),
        ({"decisions": {"n_thresholds": 50.0}}, TypeError),
        ({"decisions": {"alpha": 0.1}}, ValueError),
    ],
)
def test_invalid_decisions_section(raw: dict, error: type) -> None:
    with pytest.raises(error):
        config_from_dict(raw)


def test_simulation_section() -> None:
    cfg = load_config()
    assert cfg.simulation.n_replications == 500
    assert cfg.simulation.group_scales == (0.5, 1.0, 2.0)
    assert cfg.simulation.noise_df == 5.0
    design = cfg.simulation.design()
    assert design.n_calibration == cfg.simulation.n_calibration
    assert design.groups == ("group 1", "group 2", "group 3")
    custom = config_from_dict(
        {
            "simulation": {
                "noise_df": None,
                "group_scales": [1, 3],
                "group_shares": [0.5, 0.5],
            }
        }
    )
    assert custom.simulation.design().noise_df is None
    assert custom.simulation.group_shares == (0.5, 0.5)


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"simulation": {"n_replications": 1}}, ValueError),
        ({"simulation": {"n_test": 10.0}}, TypeError),
        ({"simulation": {"group_shares": [0.6, 0.3, 0.3]}}, ValueError),
        ({"simulation": {"group_scales": [1.0, 2.0]}}, ValueError),
        ({"simulation": {"group_scales": 1.0}}, TypeError),
        ({"simulation": {"noise_df": 2}}, ValueError),
        ({"simulation": {"drift": 0}}, ValueError),
        ({"simulation": {"shift": "large"}}, TypeError),
        ({"simulation": {"seed": 1}}, ValueError),
    ],
)
def test_invalid_simulation_section(raw: dict, error: type) -> None:
    with pytest.raises(error, match="simulation"):
        config_from_dict(raw)


def test_challenger_section_defaults() -> None:
    challenger = load_config().challenger
    assert challenger.champion is None
    assert challenger.challenger == "lightgbm"
    assert challenger.metrics == BOOTSTRAP_METRICS
    assert challenger.n_resamples == 2000
    assert challenger.level == pytest.approx(0.95)
    custom = config_from_dict(
        {"challenger": {"champion": "ridge", "metrics": ["r2_log"], "level": 0.9}}
    ).challenger
    assert (custom.champion, custom.metrics, custom.level) == (
        "ridge",
        ("r2_log",),
        0.9,
    )


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"champion": "ridge", "challenger": "ridge"}, ValueError),
        ({"champion": ""}, TypeError),
        ({"challenger": None}, TypeError),
        ({"metrics": []}, ValueError),
        ({"metrics": ["rmsle", "rmsle"]}, ValueError),
        ({"metrics": ["mape"]}, ValueError),
        ({"n_resamples": 0}, ValueError),
        ({"n_resamples": 100.0}, TypeError),
        ({"level": 1.0}, ValueError),
        ({"level": "0.9"}, TypeError),
        ({"seed": 1}, ValueError),
    ],
)
def test_invalid_challenger_section(raw: dict, error: type) -> None:
    with pytest.raises(error):
        config_from_dict({"challenger": raw})


def test_model_set_section() -> None:
    model_set = load_config().model_set
    assert (model_set.alpha, model_set.n_resamples) == (0.1, 2000)
    assert model_set.metric == "rmsle"
    custom = config_from_dict({"model_set": {"alpha": 0.25, "metric": "mae"}})
    assert (custom.model_set.alpha, custom.model_set.metric) == (0.25, "mae")


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"alpha": 0.0}, ValueError),
        ({"alpha": True}, TypeError),
        ({"n_resamples": 1}, ValueError),
        ({"n_resamples": 10.0}, TypeError),
        ({"metric": "r2_log"}, ValueError),
        ({"level": 0.9}, ValueError),
    ],
)
def test_invalid_model_set_section(raw: dict, error: type) -> None:
    with pytest.raises(error, match="model_set"):
        config_from_dict({"model_set": raw})


def test_combination_section_defaults() -> None:
    combination = load_config().combination
    assert combination.components == ("ridge", "lightgbm", "catboost")
    assert (combination.inner_folds, combination.min_train_years) == (3, 5)
    custom = config_from_dict(
        {
            "models": {"evaluate": ["ridge", "group_median", "combination_mean"]},
            "combination": {"components": ["ridge", "group_median"]},
        }
    )
    assert custom.combination.components == ("ridge", "group_median")


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"components": ["ridge"]}, ValueError),
        ({"components": ["ridge", "ridge"]}, ValueError),
        ({"components": ["ridge", ""]}, TypeError),
        ({"components": ["ridge", "combination_mean"]}, ValueError),
        ({"inner_folds": 0}, ValueError),
        ({"min_train_years": 2.0}, TypeError),
        ({"weights": [0.5, 0.5]}, ValueError),
    ],
)
def test_invalid_combination_section(raw: dict, error: type) -> None:
    with pytest.raises(error):
        config_from_dict({"combination": raw})


def test_combination_components_must_be_evaluated() -> None:
    components = {"components": ["ridge", "group_median"]}
    with pytest.raises(ValueError, match=r"\['group_median'\] must be listed"):
        config_from_dict(
            {
                "models": {"evaluate": ["ridge", "combination_stacked"]},
                "combination": components,
            }
        )
    with pytest.raises(ValueError, match=r"must be listed in models\.evaluate"):
        config_from_dict(
            {
                "models": {"evaluate": ["ridge"], "train": "combination_mean"},
                "combination": components,
            }
        )
    # Unused combination settings are not checked against the evaluated models.
    unused = config_from_dict(
        {"models": {"evaluate": ["global_median"]}, "combination": components}
    )
    assert unused.combination.components == ("ridge", "group_median")


def test_ablation_section_defaults() -> None:
    ablation = load_config().ablation
    assert ablation.model is None
    assert list(ablation.groups) == [
        "platform",
        "genre",
        "studio",
        "trend",
        "season",
        "critic",
        "footprint",
        "franchise",
    ]
    assert ablation.groups["trend"] == ("release_year",)
    assert ablation.variants == {"launch_day": ("critic", "footprint")}
    assert ablation.metric == "rmsle"
    custom = config_from_dict(
        {"ablation": {"groups": {"genre": ["genre"]}, "variants": {}}}
    ).ablation
    assert custom.groups == {"genre": ("genre",)}
    assert custom.variants == {}


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"model": ""}, TypeError),
        ({"groups": {}}, ValueError),
        ({"groups": ["genre"]}, TypeError),
        ({"groups": {"genre": "genre"}}, TypeError),
        ({"groups": {"genre": []}}, ValueError),
        ({"groups": {"a": ["genre"], "b": ["genre"]}}, ValueError),
        ({"groups": {"regional": ["na_sales"]}}, ValueError),
        ({"variants": {"launch_day": ["reviews"]}}, ValueError),
        ({"variants": {"genre": ["critic"]}}, ValueError),
        ({"variants": {"full": ["critic"]}}, ValueError),
        ({"metric": "mape"}, ValueError),
    ],
)
def test_invalid_ablation_section(raw: dict, error: type) -> None:
    with pytest.raises(error):
        config_from_dict({"ablation": raw})


def test_explain_section_defaults() -> None:
    explain = load_config().explain
    assert explain.models == ("xgboost", "lightgbm", "catboost")
    assert explain.max_rows == 2000
    assert explain.top == 15
    assert explain.dependence == 4
    assert explain.titles == ()
    assert explain.n_local == 3
    assert explain.n_repeats == 10
    custom = config_from_dict({"explain": {"models": ["lightgbm"], "max_rows": None}})
    assert custom.explain.models == ("lightgbm",)
    assert custom.explain.max_rows is None
    titles = config_from_dict({"explain": {"titles": ["Halo 3", "Wii Sports"]}})
    assert titles.explain.titles == ("Halo 3", "Wii Sports")


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"explain": {"models": []}}, ValueError),
        ({"explain": {"models": ["lightgbm", "lightgbm"]}}, ValueError),
        ({"explain": {"max_rows": 0}}, ValueError),
        ({"explain": {"max_rows": 10.5}}, TypeError),
        ({"explain": {"top": 0}}, ValueError),
        ({"explain": {"top": True}}, TypeError),
        ({"explain": {"rows": "holdout"}}, ValueError),
        ({"explain": {"dependence": -1}}, ValueError),
        ({"explain": {"n_local": 1.0}}, TypeError),
        ({"explain": {"titles": ["Halo", " "]}}, TypeError),
        ({"explain": {"titles": [3]}}, TypeError),
        ({"explain": {"n_repeats": 0}}, ValueError),
    ],
)
def test_invalid_explain_section(raw: dict, error: type) -> None:
    with pytest.raises(error):
        config_from_dict(raw)


def test_drift_section_defaults_match_the_report_settings() -> None:
    from dataclasses import asdict

    from vgsales.monitoring.report import DriftSettings

    drift = load_config().drift
    assert asdict(drift) == asdict(DriftSettings())
    custom = config_from_dict({"drift": {"max_categories": None, "alpha": 0.01}})
    assert custom.drift.max_categories is None
    assert DriftSettings(**asdict(custom.drift)).alpha == 0.01


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"drift": {"n_bins": 1}}, ValueError),
        ({"drift": {"n_bins": 10.0}}, TypeError),
        ({"drift": {"max_categories": 0}}, ValueError),
        ({"drift": {"smoothing": -0.5}}, ValueError),
        ({"drift": {"min_expected": 0}}, ValueError),
        ({"drift": {"alpha": 1.0}}, ValueError),
        ({"drift": {"alpha": "0.05"}}, TypeError),
        ({"drift": {"moderate": 0.3, "major": 0.2}}, ValueError),
        ({"drift": {"threshold": 0.1}}, ValueError),
    ],
)
def test_invalid_drift_section(raw: dict, error: type) -> None:
    with pytest.raises(error):
        config_from_dict(raw)
