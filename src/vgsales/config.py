"""Typed configuration loaded from YAML."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from vgsales.data.schema import assert_no_leakage
from vgsales.evaluation.metrics import METRIC_NAMES, PRIMARY_METRIC, ROW_LOSS_METRICS
from vgsales.models.forecasting import FORECASTER_NAMES
from vgsales.models.tail import PARETO, TAIL_MODELS

if TYPE_CHECKING:
    from vgsales.evaluation.simulation import SimulationDesign

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"

TARGET_TRANSFORMS = ("log1p", "identity")
RETRANSFORMS = ("naive", "smearing")
# Interval methods a serving bundle can carry. Weighted intervals need the
# forecast batch at calibration time, and quantile regression and CQR have
# their own point forecast, so neither fits a bundle around one point model.
BUNDLE_INTERVAL_METHODS = ("conformal", "mondrian", "normalized")
# Interval methods with a full predictive distribution, which the quantile
# average can combine.
DISTRIBUTION_METHODS = (
    "gaussian",
    "student_t",
    "recalibrated",
    "conformal_distribution",
    "quantile_grid",
    "mlp_quantile_grid",
    "mlp_mixture",
)
# Methods from which the decision-based evaluation reads quantiles at the
# critical fractiles.
DECISION_METHODS = (*DISTRIBUTION_METHODS, "quantile_average")
# Weightings of the quantile average.
AVERAGE_WEIGHTINGS = ("mean", "stacked")
# Base distributions of the recalibrated interval method.
RECALIBRATION_BASES = ("gaussian", "student_t")
# Links between the prediction of the scale model and the residual scale.
IDENTITY_LINK = "identity"
LOG_LINK = "log"
SCALE_LINKS = (IDENTITY_LINK, LOG_LINK)
# Registered models whose name starts with this prefix combine the forecasts
# of the models in the combination section.
COMBINATION_PREFIX = "combination_"


def _require_int(name: str, value: Any, minimum: int | None = None) -> None:
    # bool is a subclass of int and is rejected explicitly.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


@dataclass(frozen=True)
class DataConfig:
    """Location and scope of the raw data."""

    raw_path: str = "data/raw/vgchartz-2024.csv"
    snapshot_date: str | None = None
    min_release_year: int = 1980
    max_release_year: int | None = None
    censoring_window_years: int = 2

    def __post_init__(self) -> None:
        _require_int("data.min_release_year", self.min_release_year)
        _require_int("data.censoring_window_years", self.censoring_window_years, 0)
        if self.max_release_year is not None:
            _require_int("data.max_release_year", self.max_release_year)
            if self.max_release_year < self.min_release_year:
                raise ValueError(
                    "data.max_release_year must not precede data.min_release_year"
                )
        if self.snapshot_date is not None:
            # YAML parses unquoted ISO dates into datetime.date objects.
            iso = date.fromisoformat(str(self.snapshot_date)).isoformat()
            object.__setattr__(self, "snapshot_date", iso)


@dataclass(frozen=True)
class TargetConfig:
    r"""Target column, its variance-stabilising transform and the way back.

    ``retransform`` selects how ``log1p`` forecasts return to units:
    ``naive`` applies :math:`e^{\hat z} - 1`, ``smearing`` multiplies
    :math:`1 + \hat y` by the smearing factor estimated on the latest
    ``smearing_years`` of the training rows, or on in-sample residuals when
    ``smearing_years`` is None (:mod:`vgsales.models.target`).
    """

    column: str = "total_sales"
    transform: str = "log1p"
    retransform: str = "naive"
    smearing_years: int | None = 2

    def __post_init__(self) -> None:
        if self.transform not in TARGET_TRANSFORMS:
            raise ValueError(
                f"target.transform must be one of {TARGET_TRANSFORMS}, "
                f"got {self.transform!r}"
            )
        if self.retransform not in RETRANSFORMS:
            raise ValueError(
                f"target.retransform must be one of {RETRANSFORMS}, "
                f"got {self.retransform!r}"
            )
        if self.retransform == "smearing" and self.transform != "log1p":
            raise ValueError("target.retransform smearing needs the log1p transform")
        if self.smearing_years is not None:
            _require_int("target.smearing_years", self.smearing_years, 1)


@dataclass(frozen=True)
class SplitConfig:
    """Release-year holdout and expanding-window cross-validation settings."""

    holdout_years: int = 3
    cv_folds: int = 5
    min_train_years: int = 10
    gap_years: int = 0

    def __post_init__(self) -> None:
        _require_int("split.holdout_years", self.holdout_years, 1)
        _require_int("split.cv_folds", self.cv_folds, 2)
        _require_int("split.min_train_years", self.min_train_years, 1)
        _require_int("split.gap_years", self.gap_years, 0)


@dataclass(frozen=True)
class FeatureConfig:
    """Input columns and encoder hyperparameters.

    ``categorical`` columns are one-hot encoded with categories rarer than
    ``min_category_count`` pooled. ``high_cardinality`` columns are encoded by
    their training frequency and by the temporal target mean. ``numeric``
    columns are imputed and passed through.
    """

    categorical: tuple[str, ...] = ("console", "genre")
    high_cardinality: tuple[str, ...] = ("publisher", "developer", "franchise_key")
    numeric: tuple[str, ...] = (
        "release_year",
        "release_month",
        "release_quarter",
        "holiday_season",
        "platform_age_years",
        "n_platforms",
        "is_port",
        "critic_score",
        "critic_missing",
        "prior_franchise_titles",
        "franchise_gap_years",
        "is_sequel",
    )
    min_category_count: int = 5
    target_encoding_smoothing: float = 20.0

    def __post_init__(self) -> None:
        groups = ("categorical", "high_cardinality", "numeric")
        for name in groups:
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for i, first in enumerate(groups):
            for second in groups[i + 1 :]:
                overlap = set(getattr(self, first)) & set(getattr(self, second))
                if overlap:
                    raise ValueError(
                        f"columns listed as {first} and {second}: {sorted(overlap)}"
                    )
        assert_no_leakage(self.categorical + self.high_cardinality + self.numeric)
        _require_int("features.min_category_count", self.min_category_count, 1)
        if float(self.target_encoding_smoothing) < 0:
            raise ValueError("features.target_encoding_smoothing must be >= 0")


def _boosting_params(**params: Any) -> dict[str, Any]:
    return {
        "n_estimators": 2000,
        "learning_rate": 0.05,
        "early_stopping_rounds": 100,
        "validation_years": 2,
        **params,
    }


def _default_model_params() -> dict[str, dict[str, Any]]:
    return {
        "group_median": {"min_count": 5},
        "ridge": {"alpha": 1.0},
        "xgboost": _boosting_params(
            max_depth=6, min_child_weight=5.0, subsample=0.8, colsample_bytree=0.8
        ),
        "lightgbm": _boosting_params(
            num_leaves=31, min_child_samples=20, min_data_per_group=50
        ),
        "catboost": _boosting_params(depth=6, l2_leaf_reg=3.0),
        "mlp": {
            "hidden": [128, 64],
            "dropout": 0.1,
            "learning_rate": 1e-3,
            "weight_decay": 1e-5,
            "batch_size": 256,
            "max_epochs": 200,
            "patience": 20,
            "validation_years": 2,
        },
    }


@dataclass(frozen=True)
class ModelConfig:
    """Models to compare and to fit, with their hyperparameters.

    ``evaluate`` lists the models compared under cross-validation and
    ``train`` names the model fitted on all development years. ``params``
    maps a model name to keyword arguments of its estimator, and the key
    ``half_life`` fits the model with recency weights of that half-life in
    years (:mod:`vgsales.models.weighting`). When ``params`` is omitted, the
    default parameters of the listed models are used. Names are checked
    against the model registry when the models are built. Names that start
    with ``combination_`` are forecast combinations of the models in
    :class:`CombinationConfig`.
    """

    evaluate: tuple[str, ...] = (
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
    train: str = "ridge"
    params: dict[str, dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "evaluate", tuple(self.evaluate))
        if not self.evaluate:
            raise ValueError("models.evaluate must name at least one model")
        if len(set(self.evaluate)) != len(self.evaluate):
            raise ValueError(f"models.evaluate has duplicates: {self.evaluate}")
        if not isinstance(self.train, str) or not self.train:
            raise TypeError("models.train must be a model name")
        if self.params is None:
            listed = {*self.evaluate, self.train}
            defaults = _default_model_params()
            object.__setattr__(
                self, "params", {k: v for k, v in defaults.items() if k in listed}
            )
        if not isinstance(self.params, Mapping):
            raise TypeError("models.params must be a mapping")
        params = {}
        for name, values in self.params.items():
            if not isinstance(values, Mapping):
                raise TypeError(f"models.params.{name} must be a mapping")
            params[name] = dict(values)
        unused = sorted(set(params) - {*self.evaluate, self.train})
        if unused:
            raise ValueError(f"models.params given for unlisted models: {unused}")
        object.__setattr__(self, "params", params)

    def params_for(self, name: str) -> dict[str, Any]:
        """Return a copy of the keyword arguments configured for ``name``."""
        return dict((self.params or {}).get(name, {}))


def _default_series_params() -> dict[str, dict[str, Any]]:
    return {
        "gru": {
            "input_length": 24,
            "hidden_size": 32,
            "segment_dim": 4,
            "dropout": 0.1,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "batch_size": 128,
            "max_epochs": 100,
            "patience": 15,
            "validation_months": 24,
        },
    }


@dataclass(frozen=True)
class SeriesConfig:
    """Monthly aggregate series and their rolling-origin evaluation.

    The series sum the sales of tracked titles by release month for each
    segment defined by ``by`` (see :mod:`vgsales.data.series`), from
    ``start`` to the last month before the censoring window. Segments with
    fewer than ``min_titles`` titles are dropped. ``models`` are refitted at
    ``n_origins`` origins ``origin_step`` months apart, the first with at
    least ``min_history`` months, and forecast ``horizon`` months; skill is
    reported against ``reference``. ``params`` holds keyword arguments of the
    forecasters, as for :class:`ModelConfig`.
    """

    by: tuple[str, ...] = ("genre", "platform_family")
    start: str | None = "1995-01-01"
    min_titles: int = 50
    horizon: int = 12
    n_origins: int = 5
    origin_step: int = 12
    min_history: int = 60
    season: int = 12
    models: tuple[str, ...] = ("seasonal_naive", "ses", "ets", "gru")
    reference: str = "seasonal_naive"
    params: dict[str, dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        for name in ("by", "models"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not self.by:
            raise ValueError("series.by must name at least one column")
        assert_no_leakage(self.by)
        if self.start is not None:
            iso = date.fromisoformat(str(self.start)).isoformat()
            object.__setattr__(self, "start", iso)
        for name in ("min_titles", "horizon", "n_origins", "origin_step"):
            _require_int(f"series.{name}", getattr(self, name), 1)
        _require_int("series.min_history", self.min_history, 2)
        _require_int("series.season", self.season, 1)
        unknown = sorted(set(self.models) - set(FORECASTER_NAMES))
        if not self.models or unknown:
            raise ValueError(
                f"series.models must name forecasters from {FORECASTER_NAMES}, "
                f"got unknown {unknown}"
            )
        if self.reference not in self.models:
            raise ValueError("series.reference must be one of series.models")
        if self.params is None:
            defaults = _default_series_params()
            object.__setattr__(
                self, "params", {k: v for k, v in defaults.items() if k in self.models}
            )
        if not isinstance(self.params, Mapping):
            raise TypeError("series.params must be a mapping")
        params = {}
        for name, values in self.params.items():
            if not isinstance(values, Mapping):
                raise TypeError(f"series.params.{name} must be a mapping")
            params[name] = dict(values)
        unused = sorted(set(params) - set(self.models))
        if unused:
            raise ValueError(f"series.params given for unlisted models: {unused}")
        object.__setattr__(self, "params", params)

    def params_for(self, name: str) -> dict[str, Any]:
        """Return a copy of the keyword arguments configured for ``name``."""
        return dict((self.params or {}).get(name, {}))


@dataclass(frozen=True)
class TuningConfig:
    """Hyperparameter search on the expanding-window folds.

    Each search runs ``n_trials`` trials, or until ``timeout`` seconds have
    passed when ``n_trials`` is None, and minimizes or maximizes the fold
    mean of ``metric``. Trials are pruned by the median rule after
    ``n_startup_trials`` completed trials, never before ``n_warmup_steps``
    folds have been scored (:mod:`vgsales.tuning.search`).
    """

    n_trials: int | None = 50
    timeout: float | None = None
    metric: str = PRIMARY_METRIC
    n_startup_trials: int = 5
    n_warmup_steps: int = 1

    def __post_init__(self) -> None:
        if self.n_trials is None and self.timeout is None:
            raise ValueError("tuning needs n_trials, timeout or both")
        if self.n_trials is not None:
            _require_int("tuning.n_trials", self.n_trials, 1)
        if self.timeout is not None:
            timeout = self.timeout
            if isinstance(timeout, bool) or not isinstance(timeout, int | float):
                raise TypeError(f"tuning.timeout must be a number, got {timeout!r}")
            if timeout <= 0:
                raise ValueError("tuning.timeout must be positive")
        if self.metric not in METRIC_NAMES:
            raise ValueError(
                f"tuning.metric must be one of {METRIC_NAMES}, got {self.metric!r}"
            )
        _require_int("tuning.n_startup_trials", self.n_startup_trials, 0)
        _require_int("tuning.n_warmup_steps", self.n_warmup_steps, 0)


@dataclass(frozen=True)
class RecencyConfig:
    """Selection of the recency half-life by ``vgsales recency``.

    Each model in ``models`` is cross-validated on the expanding-window folds
    with recency weights at every half-life in ``candidates`` (years) and
    with equal weights, and the half-life with the best fold mean of
    ``metric`` is reported (:mod:`vgsales.evaluation.recency`). A selected
    half-life is applied as ``models.params.<name>.half_life``.
    """

    models: tuple[str, ...] = ("ridge", "lightgbm")
    candidates: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0)
    metric: str = PRIMARY_METRIC

    def __post_init__(self) -> None:
        object.__setattr__(self, "models", tuple(self.models))
        object.__setattr__(self, "candidates", tuple(self.candidates))
        if not self.models:
            raise ValueError("recency.models must name at least one model")
        if len(set(self.models)) != len(self.models):
            raise ValueError(f"recency.models has duplicates: {self.models}")
        if not self.candidates:
            raise ValueError("recency.candidates must hold at least one half-life")
        values = []
        for value in self.candidates:
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"recency.candidates must be numbers, got {value!r}")
            if not 0.0 < value < float("inf"):
                raise ValueError(
                    f"recency.candidates must be positive and finite, got {value}"
                )
            values.append(float(value))
        if len(set(values)) != len(values):
            raise ValueError(f"recency.candidates has duplicates: {self.candidates}")
        object.__setattr__(self, "candidates", tuple(values))
        if self.metric not in METRIC_NAMES:
            raise ValueError(
                f"recency.metric must be one of {METRIC_NAMES}, got {self.metric!r}"
            )


@dataclass(frozen=True)
class ChallengerConfig:
    """Champion and challenger comparison of ``vgsales challenge``.

    Both models are fitted on all development years with their
    ``models.params`` and the retransformation of ``target.retransform``.
    Their holdout differences of ``metrics`` (challenger minus champion) are
    bootstrapped over title groups with ``n_resamples`` replicates and
    percentile intervals at ``level``
    (:mod:`vgsales.evaluation.bootstrap`). The verdict rests on the first
    metric. When ``champion`` is None it is ``models.train``, the model of
    ``vgsales train`` and of the serving bundle.
    """

    champion: str | None = None
    challenger: str = "lightgbm"
    metrics: tuple[str, ...] = ("rmsle", "mae_log", "rmse", "mae")
    n_resamples: int = 2000
    level: float = 0.95

    def __post_init__(self) -> None:
        for name in ("champion", "challenger"):
            value = getattr(self, name)
            if value is None and name == "champion":
                continue
            if not isinstance(value, str) or not value:
                raise TypeError(f"challenger.{name} must be a model name")
        if self.champion == self.challenger:
            raise ValueError("the champion and the challenger must be different models")
        object.__setattr__(self, "metrics", tuple(self.metrics))
        if not self.metrics:
            raise ValueError("challenger.metrics must name at least one metric")
        if len(set(self.metrics)) != len(self.metrics):
            raise ValueError(f"challenger.metrics has duplicates: {self.metrics}")
        unknown = sorted(set(self.metrics) - set(METRIC_NAMES))
        if unknown:
            raise ValueError(
                f"challenger.metrics has unknown metrics {unknown}; "
                f"choose from {METRIC_NAMES}"
            )
        _require_int("challenger.n_resamples", self.n_resamples, 1)
        level = self.level
        if isinstance(level, bool) or not isinstance(level, int | float):
            raise TypeError(f"challenger.level must be a number, got {level!r}")
        if not 0.0 < level < 1.0:
            raise ValueError(f"challenger.level must lie in (0, 1), got {level}")
        object.__setattr__(self, "level", float(level))


@dataclass(frozen=True)
class ModelSetConfig:
    """Model confidence sets of ``vgsales evaluate`` and ``vgsales intervals``.

    The set contains the best model with probability ``1 - alpha``
    (:mod:`vgsales.evaluation.model_set`). Title groups are resampled
    ``n_resamples`` times. Point models are compared by ``metric``, one of
    :data:`vgsales.evaluation.metrics.ROW_LOSS_METRICS`, and interval methods
    by their interval score on the log scale.
    """

    alpha: float = 0.1
    n_resamples: int = 2000
    metric: str = PRIMARY_METRIC

    def __post_init__(self) -> None:
        alpha = self.alpha
        if isinstance(alpha, bool) or not isinstance(alpha, int | float):
            raise TypeError(f"model_set.alpha must be a number, got {alpha!r}")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"model_set.alpha must lie in (0, 1), got {alpha}")
        object.__setattr__(self, "alpha", float(alpha))
        _require_int("model_set.n_resamples", self.n_resamples, 2)
        if self.metric not in ROW_LOSS_METRICS:
            raise ValueError(
                f"model_set.metric must be one of {ROW_LOSS_METRICS}, "
                f"got {self.metric!r}"
            )


@dataclass(frozen=True)
class CombinationConfig:
    """Components of the registered forecast combinations.

    ``combination_mean`` and ``combination_stacked`` combine the
    modelling-scale forecasts of ``components``, each built with its
    ``models.params`` (:mod:`vgsales.models.combination`). The first weights
    the components equally; the second fits simplex weights on the
    out-of-fold forecasts of the latest ``inner_folds`` training years, each
    inner fold trained on at least ``min_train_years`` earlier years. A
    component cannot itself be a combination. When a combination is listed in
    ``models.evaluate`` or is ``models.train``, its components must be listed
    in ``models.evaluate``; other names are checked against the registry when
    the model is built.
    """

    components: tuple[str, ...] = ("ridge", "lightgbm", "catboost")
    inner_folds: int = 3
    min_train_years: int = 5

    def __post_init__(self) -> None:
        object.__setattr__(self, "components", tuple(self.components))
        if not all(isinstance(m, str) and m for m in self.components):
            raise TypeError("combination.components must be model names")
        if len(self.components) < 2:
            raise ValueError("combination.components must name at least two models")
        if len(set(self.components)) != len(self.components):
            raise ValueError(
                f"combination.components has duplicates: {self.components}"
            )
        nested = [m for m in self.components if m.startswith(COMBINATION_PREFIX)]
        if nested:
            raise ValueError(f"combination.components cannot be combinations: {nested}")
        _require_int("combination.inner_folds", self.inner_folds, 1)
        _require_int("combination.min_train_years", self.min_train_years, 1)


@dataclass(frozen=True)
class StabilityConfig:
    """Seed stability check of ``vgsales seeds``.

    Each model of ``models`` is cross-validated on the expanding-window
    folds and fitted on all development years once per seed, with
    ``n_seeds`` consecutive seeds starting at the global ``seed``, and the
    spread of its fold scores and holdout forecasts across seeds is reported
    (:mod:`vgsales.evaluation.stability`), ``metric`` first. That the models
    are boosting or neural models, whose fit depends on a seed, is checked
    when the command runs.
    """

    models: tuple[str, ...] = ("xgboost", "lightgbm", "catboost")
    n_seeds: int = 5
    metric: str = PRIMARY_METRIC

    def __post_init__(self) -> None:
        object.__setattr__(self, "models", tuple(self.models))
        if not self.models:
            raise ValueError("stability.models must name at least one model")
        if not all(isinstance(m, str) and m for m in self.models):
            raise TypeError("stability.models must be model names")
        if len(set(self.models)) != len(self.models):
            raise ValueError(f"stability.models has duplicates: {self.models}")
        _require_int("stability.n_seeds", self.n_seeds, 2)
        if self.metric not in METRIC_NAMES:
            raise ValueError(
                f"stability.metric must be one of {METRIC_NAMES}, got {self.metric!r}"
            )


def _default_constraints() -> dict[str, int]:
    return {"critic_score": 1}


def _default_fixed() -> dict[str, Any]:
    return {"critic_missing": 0}


@dataclass(frozen=True)
class MonotoneConfig:
    """Constrained against unconstrained fits in ``vgsales monotone``.

    Each model of ``models`` is cross-validated on the expanding-window
    folds without monotone constraints and with ``constraints``, which map
    model columns to 1 (non-decreasing) or -1 (non-increasing). The
    prediction paths of ``column``, one of the constrained columns, are
    checked on the validation rows of every fold over ``n_grid`` quantiles
    of its training values, with the columns of ``fixed`` held at their
    values (:mod:`vgsales.evaluation.monotonicity`); ``metric`` compares the
    two fits. That the models take constraints is checked when the command
    runs.
    """

    models: tuple[str, ...] = ("xgboost", "lightgbm", "catboost")
    constraints: dict[str, int] = field(default_factory=_default_constraints)
    column: str = "critic_score"
    fixed: dict[str, Any] = field(default_factory=_default_fixed)
    n_grid: int = 20
    metric: str = PRIMARY_METRIC

    def __post_init__(self) -> None:
        object.__setattr__(self, "models", tuple(self.models))
        if not self.models:
            raise ValueError("monotone.models must name at least one model")
        if not all(isinstance(m, str) and m for m in self.models):
            raise TypeError("monotone.models must be model names")
        if len(set(self.models)) != len(self.models):
            raise ValueError(f"monotone.models has duplicates: {self.models}")
        if not isinstance(self.constraints, Mapping) or not self.constraints:
            raise ValueError("monotone.constraints must map at least one column")
        for column, direction in self.constraints.items():
            if isinstance(direction, bool) or direction not in (-1, 1):
                raise ValueError(
                    f"monotone.constraints.{column} must be 1 or -1, got {direction!r}"
                )
        assert_no_leakage(tuple(self.constraints))
        object.__setattr__(self, "constraints", dict(self.constraints))
        if self.column not in self.constraints:
            raise ValueError(
                f"monotone.column {self.column!r} must be one of the constraints"
            )
        if not isinstance(self.fixed, Mapping):
            raise TypeError("monotone.fixed must map columns to values")
        if self.column in self.fixed:
            raise ValueError("monotone.fixed must not hold monotone.column")
        object.__setattr__(self, "fixed", dict(self.fixed))
        _require_int("monotone.n_grid", self.n_grid, 2)
        if self.metric not in METRIC_NAMES:
            raise ValueError(
                f"monotone.metric must be one of {METRIC_NAMES}, got {self.metric!r}"
            )


@dataclass(frozen=True)
class CensoringConfig:
    """Treatments of incomplete sales compared by ``vgsales censoring``.

    Each model of ``models``, one that reads the censoring flags, is
    cross-validated on the expanding-window folds with the training releases
    inside ``data.censoring_window_years`` of the snapshot of each fold
    censored artificially, their recorded sales being the share
    :math:`1 - 2^{-a/h}` of their final sales at age :math:`a`, for every
    half-life :math:`h` (years) of ``half_lives``
    (:mod:`vgsales.evaluation.censored_cv`). The treatments are compared by
    ``metric``, one of :data:`vgsales.evaluation.metrics.ROW_LOSS_METRICS`,
    with the settings of the ``model_set`` section. That the models read the
    flags is checked when the command runs.
    """

    models: tuple[str, ...] = ("tobit", "xgboost_aft")
    half_lives: tuple[float, ...] = (0.25, 0.5, 1.0)
    metric: str = PRIMARY_METRIC

    def __post_init__(self) -> None:
        object.__setattr__(self, "models", tuple(self.models))
        if not self.models:
            raise ValueError("censoring.models must name at least one model")
        if not all(isinstance(m, str) and m for m in self.models):
            raise TypeError("censoring.models must be model names")
        if len(set(self.models)) != len(self.models):
            raise ValueError(f"censoring.models has duplicates: {self.models}")
        object.__setattr__(self, "half_lives", tuple(self.half_lives))
        if not self.half_lives:
            raise ValueError("censoring.half_lives must hold at least one value")
        values = []
        for value in self.half_lives:
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"censoring.half_lives must be numbers, got {value!r}")
            if not 0.0 < value < float("inf"):
                raise ValueError(
                    f"censoring.half_lives must be positive and finite, got {value}"
                )
            values.append(float(value))
        if len(set(values)) != len(values):
            raise ValueError(f"censoring.half_lives has duplicates: {self.half_lives}")
        object.__setattr__(self, "half_lives", tuple(values))
        if self.metric not in ROW_LOSS_METRICS:
            raise ValueError(
                f"censoring.metric must be one of {ROW_LOSS_METRICS}, "
                f"got {self.metric!r}"
            )


def _default_ablation_groups() -> dict[str, tuple[str, ...]]:
    return {
        "platform": ("console", "platform_age_years"),
        "genre": ("genre",),
        "studio": ("publisher", "developer"),
        "trend": ("release_year",),
        "season": ("release_month", "release_quarter", "holiday_season"),
        "critic": ("critic_score", "critic_missing"),
        "footprint": ("n_platforms", "is_port"),
        "franchise": (
            "franchise_key",
            "prior_franchise_titles",
            "franchise_gap_years",
            "is_sequel",
        ),
    }


def _default_ablation_variants() -> dict[str, tuple[str, ...]]:
    return {"launch_day": ("critic", "footprint")}


def _name_lists(section: str, values: Any) -> dict[str, tuple[str, ...]]:
    if not isinstance(values, Mapping):
        raise TypeError(f"{section} must be a mapping of names to lists")
    out = {}
    for name, items in values.items():
        if not isinstance(name, str) or not name:
            raise TypeError(f"{section} keys must be names, got {name!r}")
        if isinstance(items, str) or not all(isinstance(i, str) and i for i in items):
            raise TypeError(f"{section}.{name} must be a list of names")
        items = tuple(items)
        if not items or len(set(items)) != len(items):
            raise ValueError(f"{section}.{name} must list distinct names")
        out[name] = items
    return out


@dataclass(frozen=True)
class AblationConfig:
    """Feature group ablation of ``vgsales ablation``.

    ``model`` (``models.train`` when None) is cross-validated on the
    expanding-window folds with all configured features, without each group
    of ``groups`` and without the groups of each variant of ``variants``,
    and the differences of ``metric`` are reported
    (:mod:`vgsales.evaluation.ablation`). Groups hold disjoint columns; that
    they are configured features is checked when the command runs.
    """

    model: str | None = None
    groups: dict[str, tuple[str, ...]] = field(default_factory=_default_ablation_groups)
    variants: dict[str, tuple[str, ...]] = field(
        default_factory=_default_ablation_variants
    )
    metric: str = PRIMARY_METRIC

    def __post_init__(self) -> None:
        if self.model is not None and (
            not isinstance(self.model, str) or not self.model
        ):
            raise TypeError("ablation.model must be a model name")
        groups = _name_lists("ablation.groups", self.groups)
        variants = _name_lists("ablation.variants", self.variants)
        if not groups:
            raise ValueError("ablation.groups must define at least one group")
        columns = [c for group in groups.values() for c in group]
        if len(set(columns)) != len(columns):
            raise ValueError("ablation.groups must hold disjoint columns")
        assert_no_leakage(columns)
        for name, members in variants.items():
            unknown = sorted(set(members) - set(groups))
            if unknown:
                raise ValueError(f"ablation.variants.{name} names unknown {unknown}")
            if name in groups or name == "full" or name.startswith("without "):
                raise ValueError(f"ablation variant name {name!r} is reserved")
        object.__setattr__(self, "groups", groups)
        object.__setattr__(self, "variants", variants)
        if self.metric not in METRIC_NAMES:
            raise ValueError(
                f"ablation.metric must be one of {METRIC_NAMES}, got {self.metric!r}"
            )


def _default_quantile_params() -> dict[str, Any]:
    return _boosting_params(num_leaves=31, min_child_samples=20, min_data_per_group=50)


@dataclass(frozen=True)
class IntervalConfig:
    """Central prediction intervals and their cross-validated evaluation.

    Intervals have nominal coverage ``1 - alpha``; ``methods`` lists the
    interval methods compared on the same folds
    (:mod:`vgsales.models.intervals`), checked when they are built.
    ``quantile_params`` holds the keyword arguments of the LightGBM quantile
    models of :class:`vgsales.models.quantile.QuantileIntervalRegressor`:
    the wrapper arguments of the boosting models and booster parameters, as
    for ``models.params.lightgbm``. The quantile level of each model follows
    from ``alpha`` and cannot be set here. Split conformal intervals are
    centred on ``point_model``, a registered model built with its
    ``models.params``. Split conformal, Mondrian and conformalized quantile
    intervals are calibrated on the latest ``calibration_years`` of each
    training window. Mondrian intervals compute one conformal quantile per
    category of the ``mondrian_by`` columns (``platform_family`` and
    ``platform_generation`` are derived from the console) that has at least
    ``min_group_size`` calibration rows, and the pooled quantile otherwise.
    Group conformal intervals regress the scores on an intercept and the
    indicators of the categories of the ``group_by`` columns and of
    ``group_forecast_bins`` ranges of the point forecast (none when zero) that
    have at least ``min_group_size`` calibration rows, so that coverage holds
    within each of these overlapping groups.
    Weighted conformal intervals reweight the calibration scores by
    likelihood ratios from an L2-penalised logistic regression, with inverse
    penalty ``weighted_C``, of calibration against forecast rows on the
    one-hot ``weighted_categorical`` and standardised ``weighted_numeric``
    columns. Its probabilities are clipped to ``[weighted_clip,
    1 - weighted_clip]``, and batches of fewer than ``weighted_min_batch``
    rows receive equal weights. The release year is not allowed as a
    classifier column because it separates the two sets by construction.
    Normalized conformal intervals divide the calibration residuals by the
    prediction of ``scale_model``, a registered model built with its
    ``models.params`` and fitted on the absolute residuals of the point
    model; the residuals are cross-fitted over ``scale_folds`` title folds,
    or in-sample when it is None, and the scale is floored at
    ``scale_floor`` times their mean. With ``scale_link`` ``log``, one of
    :data:`SCALE_LINKS`, the scale model is fitted on the log of the floored
    residuals and its exponential is the scale. The Gaussian predictive
    distribution uses the same point model, scale model and settings, always
    with the log link, and its factor is estimated on the calibration years;
    the Student-t distribution also
    estimates its degrees of freedom there. The recalibrated distribution
    reads the quantiles of the ``recalibration_base`` distribution, one of
    :data:`RECALIBRATION_BASES`, at the levels given by the empirical
    quantile function of its PIT values on the calibration years. The
    conformal predictive distribution places the signed calibration
    residuals of ``point_model`` around its forecast, divided by the scale of
    the normalized method when ``conformal_distribution_scaled`` is True.
    Beyond the largest residual its exceedance probabilities follow
    ``conformal_distribution_tail``, one of
    :data:`vgsales.models.tail.TAIL_MODELS` fitted to the
    largest ``tail_share`` of the residuals, or stay constant when it is None.
    Predictive distributions, of the parametric methods and of LightGBM
    quantile regression, the multi-quantile network, the recalibrated and
    the conformal distributions on a grid, are scored on the grid of ``n_levels`` levels
    :math:`k / (n + 1)`; a grid method must contain the median and the
    bounds of the interval, which is checked when the method is built. The
    multi-quantile network and the mixture density network use the
    ``models.params`` of ``mlp``; the mixture has ``mixture_components``
    Gaussian components whose scales are floored at ``mixture_min_scale`` on
    the modelling scale. The quantile average combines the quantiles of
    ``average_components``, at least two of :data:`DISTRIBUTION_METHODS`
    built with the settings above, with equal weights when
    ``average_weighting`` is ``mean`` and, when it is ``stacked``, with the
    simplex weights that minimize the grid CRPS on the out-of-fold quantiles
    of the latest ``average_inner_folds`` training years, each inner fold
    trained on at least ``average_min_train_years`` earlier years.
    ``bundle_method``, one of
    :data:`BUNDLE_INTERVAL_METHODS`, is the interval method of the serving
    bundle, built around the bundle's own point model with the settings
    above, and ``bundle_gamma`` the positive step size with which
    ``vgsales bundle --update-level`` corrects the bundle's working level
    from the sales of later release years. Adaptive conformal inference is
    evaluated over the last
    ``adaptive_years`` development years, one year per step, with split
    conformal intervals around ``point_model`` refitted for every year and
    the working level updated with each step size in ``adaptive_gammas``;
    None skips the evaluation. Coverage across the range of the forecast is
    reported on ``forecast_bins`` equal-size bins of the point forecast of
    each method.
    """

    alpha: float = 0.1
    methods: tuple[str, ...] = ("quantile", "conformal", "cqr")
    quantile_params: dict[str, Any] = field(default_factory=_default_quantile_params)
    point_model: str = "lightgbm"
    calibration_years: int = 2
    mondrian_by: tuple[str, ...] = ("genre",)
    min_group_size: int = 50
    group_by: tuple[str, ...] = ("genre", "platform_generation")
    group_forecast_bins: int = 3
    weighted_categorical: tuple[str, ...] = ("console", "genre")
    weighted_numeric: tuple[str, ...] = (
        "release_month",
        "platform_age_years",
        "n_platforms",
        "is_port",
        "critic_score",
        "critic_missing",
    )
    weighted_C: float = 1.0
    weighted_clip: float = 0.01
    weighted_min_batch: int = 10
    scale_model: str = "ridge"
    scale_folds: int | None = 3
    scale_floor: float = 0.05
    scale_link: str = IDENTITY_LINK
    n_levels: int = 19
    recalibration_base: str = "student_t"
    mixture_components: int = 3
    mixture_min_scale: float = 0.01
    conformal_distribution_scaled: bool = True
    conformal_distribution_tail: str | None = PARETO
    tail_share: float = 0.1
    average_components: tuple[str, ...] = (
        "student_t",
        "conformal_distribution",
        "quantile_grid",
    )
    average_weighting: str = "stacked"
    average_inner_folds: int = 3
    average_min_train_years: int = 5
    bundle_method: str = "conformal"
    bundle_gamma: float = 0.25
    adaptive_years: int | None = 10
    adaptive_gammas: tuple[float, ...] = (0.1, 0.25, 0.5)
    forecast_bins: int = 5

    def __post_init__(self) -> None:
        _require_int("intervals.forecast_bins", self.forecast_bins, 2)
        if self.bundle_method not in BUNDLE_INTERVAL_METHODS:
            raise ValueError(
                f"intervals.bundle_method must be one of {BUNDLE_INTERVAL_METHODS}, "
                f"got {self.bundle_method!r}"
            )
        object.__setattr__(self, "methods", tuple(self.methods))
        object.__setattr__(self, "mondrian_by", tuple(self.mondrian_by))
        if not self.mondrian_by or not all(
            isinstance(c, str) and c for c in self.mondrian_by
        ):
            raise ValueError("intervals.mondrian_by must name at least one column")
        assert_no_leakage(self.mondrian_by)
        _require_int("intervals.min_group_size", self.min_group_size, 1)
        self._check_groups()
        self._check_weighted()
        self._check_scale()
        self._check_average()
        self._check_adaptive()
        if not self.methods:
            raise ValueError("intervals.methods must name at least one method")
        if len(set(self.methods)) != len(self.methods):
            raise ValueError(f"intervals.methods has duplicates: {self.methods}")
        if not isinstance(self.point_model, str) or not self.point_model:
            raise TypeError("intervals.point_model must be a model name")
        _require_int("intervals.calibration_years", self.calibration_years, 1)
        _require_int("intervals.n_levels", self.n_levels, 1)
        alpha = self.alpha
        if isinstance(alpha, bool) or not isinstance(alpha, int | float):
            raise TypeError(f"intervals.alpha must be a number, got {alpha!r}")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"intervals.alpha must lie in (0, 1), got {alpha}")
        object.__setattr__(self, "alpha", float(alpha))
        if not isinstance(self.quantile_params, Mapping):
            raise TypeError("intervals.quantile_params must be a mapping")
        reserved = sorted({"alpha", "quantile"} & set(self.quantile_params))
        if reserved:
            raise ValueError(
                f"intervals.quantile_params must not set {reserved}; the quantile "
                "levels follow from intervals.alpha"
            )
        object.__setattr__(self, "quantile_params", dict(self.quantile_params))

    def _check_groups(self) -> None:
        object.__setattr__(self, "group_by", tuple(self.group_by))
        if not all(isinstance(c, str) and c for c in self.group_by):
            raise TypeError("intervals.group_by must be column names")
        if len(set(self.group_by)) != len(self.group_by):
            raise ValueError(f"intervals.group_by has duplicates: {self.group_by}")
        if "forecast" in self.group_by:
            raise ValueError(
                "intervals.group_by must not hold 'forecast'; set "
                "intervals.group_forecast_bins for ranges of the forecast"
            )
        assert_no_leakage(self.group_by)
        _require_int("intervals.group_forecast_bins", self.group_forecast_bins, 0)
        if self.group_forecast_bins == 1:
            raise ValueError("intervals.group_forecast_bins must be 0 or at least 2")
        if not self.group_by and not self.group_forecast_bins:
            raise ValueError(
                "intervals.group_by or intervals.group_forecast_bins must define groups"
            )

    def _check_adaptive(self) -> None:
        if self.adaptive_years is not None:
            _require_int("intervals.adaptive_years", self.adaptive_years, 1)
        gammas = tuple(self.adaptive_gammas)
        for gamma in gammas:
            if isinstance(gamma, bool) or not isinstance(gamma, int | float):
                raise TypeError(
                    f"intervals.adaptive_gammas must hold numbers, got {gamma!r}"
                )
            if not 0.0 < gamma < float("inf"):
                raise ValueError(
                    f"intervals.adaptive_gammas must be positive, got {gamma}"
                )
        if not gammas:
            raise ValueError("intervals.adaptive_gammas must hold a step size")
        if len(set(gammas)) != len(gammas):
            raise ValueError(f"intervals.adaptive_gammas has duplicates: {gammas}")
        object.__setattr__(self, "adaptive_gammas", tuple(float(g) for g in gammas))
        gamma = self.bundle_gamma
        if isinstance(gamma, bool) or not isinstance(gamma, int | float):
            raise TypeError(f"intervals.bundle_gamma must be a number, got {gamma!r}")
        if not 0.0 < gamma < float("inf"):
            raise ValueError(f"intervals.bundle_gamma must be positive, got {gamma}")
        object.__setattr__(self, "bundle_gamma", float(gamma))

    def _check_scale(self) -> None:
        if not isinstance(self.scale_model, str) or not self.scale_model:
            raise TypeError("intervals.scale_model must be a model name")
        if self.scale_folds is not None:
            _require_int("intervals.scale_folds", self.scale_folds, 2)
        floor = self.scale_floor
        if isinstance(floor, bool) or not isinstance(floor, int | float):
            raise TypeError(f"intervals.scale_floor must be a number, got {floor!r}")
        if not 0.0 < floor <= 1.0:
            raise ValueError(f"intervals.scale_floor must lie in (0, 1], got {floor}")
        object.__setattr__(self, "scale_floor", float(floor))
        if self.scale_link not in SCALE_LINKS:
            raise ValueError(
                f"intervals.scale_link must be one of {SCALE_LINKS}, "
                f"got {self.scale_link!r}"
            )
        if self.recalibration_base not in RECALIBRATION_BASES:
            raise ValueError(
                "intervals.recalibration_base must be one of "
                f"{RECALIBRATION_BASES}, got {self.recalibration_base!r}"
            )
        _require_int("intervals.mixture_components", self.mixture_components, 1)
        scale = self.mixture_min_scale
        if isinstance(scale, bool) or not isinstance(scale, int | float):
            raise TypeError(
                f"intervals.mixture_min_scale must be a number, got {scale!r}"
            )
        if not 0.0 < scale < float("inf"):
            raise ValueError(
                f"intervals.mixture_min_scale must be positive and finite, got {scale}"
            )
        object.__setattr__(self, "mixture_min_scale", float(scale))
        if not isinstance(self.conformal_distribution_scaled, bool):
            raise TypeError(
                "intervals.conformal_distribution_scaled must be a boolean, got "
                f"{self.conformal_distribution_scaled!r}"
            )
        tail = self.conformal_distribution_tail
        if tail is not None and tail not in TAIL_MODELS:
            raise ValueError(
                "intervals.conformal_distribution_tail must be null or one of "
                f"{TAIL_MODELS}, got {tail!r}"
            )
        share = self.tail_share
        if isinstance(share, bool) or not isinstance(share, int | float):
            raise TypeError(f"intervals.tail_share must be a number, got {share!r}")
        if not 0.0 < share <= 0.5:
            raise ValueError(f"intervals.tail_share must lie in (0, 0.5], got {share}")
        object.__setattr__(self, "tail_share", float(share))

    def _check_average(self) -> None:
        components = tuple(self.average_components)
        object.__setattr__(self, "average_components", components)
        unknown = [c for c in components if c not in DISTRIBUTION_METHODS]
        if unknown:
            raise ValueError(
                f"intervals.average_components {unknown} must be among "
                f"{DISTRIBUTION_METHODS}"
            )
        if len(components) < 2:
            raise ValueError(
                "intervals.average_components must name at least two methods"
            )
        if len(set(components)) != len(components):
            raise ValueError(f"intervals.average_components repeat: {components}")
        if self.average_weighting not in AVERAGE_WEIGHTINGS:
            raise ValueError(
                f"intervals.average_weighting must be one of {AVERAGE_WEIGHTINGS}, "
                f"got {self.average_weighting!r}"
            )
        _require_int("intervals.average_inner_folds", self.average_inner_folds, 1)
        _require_int(
            "intervals.average_min_train_years", self.average_min_train_years, 1
        )

    def _check_weighted(self) -> None:
        categorical = tuple(self.weighted_categorical)
        numeric = tuple(self.weighted_numeric)
        object.__setattr__(self, "weighted_categorical", categorical)
        object.__setattr__(self, "weighted_numeric", numeric)
        columns = categorical + numeric
        if not columns:
            raise ValueError("the weighted classifier needs at least one column")
        if not all(isinstance(c, str) and c for c in columns):
            raise TypeError("intervals.weighted_* columns must be column names")
        if len(set(columns)) != len(columns):
            raise ValueError(f"intervals.weighted_* columns repeat: {columns}")
        if "release_year" in columns:
            raise ValueError(
                "release_year separates calibration and forecast rows by "
                "construction and cannot be a classifier column"
            )
        assert_no_leakage(columns)
        for name in ("weighted_C", "weighted_clip"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"intervals.{name} must be a number, got {value!r}")
            object.__setattr__(self, name, float(value))
        if not 0.0 < self.weighted_C < float("inf"):
            raise ValueError(
                f"intervals.weighted_C must be positive, got {self.weighted_C}"
            )
        if not 0.0 < self.weighted_clip < 0.5:
            raise ValueError(
                "intervals.weighted_clip must lie in (0, 0.5), "
                f"got {self.weighted_clip}"
            )
        _require_int("intervals.weighted_min_batch", self.weighted_min_batch, 1)


@dataclass(frozen=True)
class SlateConfig:
    """Slate forecasts of ``vgsales slate``.

    The releases of each validation year of the expanding-window folds form
    one slate, whose total is drawn ``n_draws`` times from the Gaussian
    predictive distributions of the ``gaussian`` interval method, built
    with the ``intervals`` settings, with and without a year effect shared
    by the releases of one year (:mod:`vgsales.evaluation.slate`). The
    variance of the year effect is estimated in every fold from the
    out-of-sample residuals of ``intervals.point_model`` on the latest
    ``year_effect_years`` training years, each predicted by a fit on
    strictly earlier years that span at least ``min_train_years`` years.
    """

    year_effect_years: int = 8
    min_train_years: int = 5
    n_draws: int = 10_000

    def __post_init__(self) -> None:
        _require_int("slate.year_effect_years", self.year_effect_years, 2)
        _require_int("slate.min_train_years", self.min_train_years, 1)
        _require_int("slate.n_draws", self.n_draws, 100)


@dataclass(frozen=True)
class DecisionConfig:
    """Decision-based evaluation of ``vgsales decisions``.

    Each predictive distribution of ``methods`` (from
    :data:`DECISION_METHODS`, built with the ``intervals`` settings) sets the
    quantity of a release at the critical fractile
    :math:`c_u / (c_u + c_o)` of each underage cost :math:`c_u` in
    ``underage_costs``, with overage cost :math:`c_o` = ``overage_cost``.
    The quantities are compared on the expanding-window folds with the point
    forecast of ``intervals.point_model`` and with that forecast raised by a
    markup from the residuals of the latest ``intervals.calibration_years``
    (:mod:`vgsales.evaluation.decisions`). Costs are per million units. The
    Murphy diagrams of the rules at each fractile are evaluated on
    ``n_thresholds`` thresholds.
    """

    methods: tuple[str, ...] = ("gaussian", "student_t")
    underage_costs: tuple[float, ...] = (1.0, 3.0, 9.0)
    overage_cost: float = 1.0
    n_thresholds: int = 200

    def __post_init__(self) -> None:
        for name in ("methods", "underage_costs"):
            value = getattr(self, name)
            if isinstance(value, str) or not isinstance(value, Sequence):
                raise TypeError(f"decisions.{name} must be a list")
            object.__setattr__(self, name, tuple(value))
        if not self.methods:
            raise ValueError("decisions.methods must name at least one method")
        unknown = sorted(set(self.methods) - set(DECISION_METHODS))
        if unknown:
            raise ValueError(
                f"decisions.methods {unknown} give no predictive distribution; "
                f"choose from {DECISION_METHODS}"
            )
        if len(set(self.methods)) != len(self.methods):
            raise ValueError(f"decisions.methods has duplicates: {self.methods}")
        if not self.underage_costs:
            raise ValueError("decisions.underage_costs must hold at least one cost")
        for value in (*self.underage_costs, self.overage_cost):
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"decisions costs must be numbers, got {value!r}")
            if not 0.0 < float(value) < float("inf"):
                raise ValueError(f"decisions costs must be positive, got {value}")
        costs = tuple(float(c) for c in self.underage_costs)
        if len(set(costs)) != len(costs):
            raise ValueError(f"decisions.underage_costs has duplicates: {costs}")
        object.__setattr__(self, "underage_costs", costs)
        object.__setattr__(self, "overage_cost", float(self.overage_cost))
        _require_int("decisions.n_thresholds", self.n_thresholds, 2)


@dataclass(frozen=True)
class EventConfig:
    """Event forecasts of ``vgsales events``.

    Each predictive distribution of ``methods`` (from
    :data:`DECISION_METHODS`, built with the ``intervals`` settings) gives the
    probability that the sales of a release exceed each volume in
    ``thresholds``, in millions of units. The probabilities are scored on the
    expanding-window folds by the Brier score against the event frequency of
    the training years (:mod:`vgsales.evaluation.event_cv`). The reliability
    diagrams show the pointwise range of calibrated forecasts at the level
    ``band_level``, from ``n_resamples`` resamples.
    """

    methods: tuple[str, ...] = ("gaussian", "student_t", "conformal_distribution")
    thresholds: tuple[float, ...] = (0.1, 0.5, 1.0)
    band_level: float = 0.9
    n_resamples: int = 200

    def __post_init__(self) -> None:
        for name in ("methods", "thresholds"):
            value = getattr(self, name)
            if isinstance(value, str) or not isinstance(value, Sequence):
                raise TypeError(f"events.{name} must be a list")
            object.__setattr__(self, name, tuple(value))
        if not self.methods:
            raise ValueError("events.methods must name at least one method")
        unknown = sorted(set(self.methods) - set(DECISION_METHODS))
        if unknown:
            raise ValueError(
                f"events.methods {unknown} give no predictive distribution; "
                f"choose from {DECISION_METHODS}"
            )
        if len(set(self.methods)) != len(self.methods):
            raise ValueError(f"events.methods has duplicates: {self.methods}")
        if not self.thresholds:
            raise ValueError("events.thresholds must hold at least one volume")
        for value in (*self.thresholds, self.band_level):
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"events settings must be numbers, got {value!r}")
        volumes = tuple(float(t) for t in self.thresholds)
        if not all(0.0 <= t < float("inf") for t in volumes):
            raise ValueError(f"events.thresholds must be non-negative, got {volumes}")
        if list(volumes) != sorted(set(volumes)):
            raise ValueError(f"events.thresholds must increase, got {volumes}")
        object.__setattr__(self, "thresholds", volumes)
        if not 0.0 < self.band_level < 1.0:
            raise ValueError(
                f"events.band_level must lie in (0, 1), got {self.band_level}"
            )
        _require_int("events.n_resamples", self.n_resamples, 2)


@dataclass(frozen=True)
class SimulationConfig:
    """Coverage simulation of ``vgsales simulate``.

    ``n_replications`` replications of the data-generating process of
    :class:`vgsales.evaluation.simulation.SimulationDesign`, whose other
    parameters are the remaining keys. The conformal methods are run with
    the ``intervals`` settings: ``alpha``, ``calibration_years``,
    ``min_group_size``, ``scale_folds``, ``scale_floor``, ``scale_link`` and
    ``adaptive_gammas``. ``noise_df`` is None for Gaussian noise.
    """

    n_replications: int = 500
    n_train: int = 500
    n_calibration: int = 400
    n_test: int = 1000
    group_scales: tuple[float, ...] = (0.5, 1.0, 2.0)
    group_shares: tuple[float, ...] = (0.5, 0.3, 0.2)
    heteroscedasticity: float = 0.3
    noise_df: float | None = 5.0
    shift: float = 1.5
    n_steps: int = 20
    n_per_year: int = 100
    drift: float = 1.05

    def __post_init__(self) -> None:
        _require_int("simulation.n_replications", self.n_replications, 2)
        for name in ("n_train", "n_calibration", "n_test", "n_steps", "n_per_year"):
            _require_int(f"simulation.{name}", getattr(self, name), 1)
        for name in ("group_scales", "group_shares"):
            value = getattr(self, name)
            if isinstance(value, str) or not isinstance(value, Sequence):
                raise TypeError(f"simulation.{name} must be a list of numbers")
            object.__setattr__(self, name, tuple(value))
        try:
            self.design()
        except (TypeError, ValueError) as error:
            raise type(error)(f"simulation: {error}") from error

    def design(self) -> SimulationDesign:
        """Return the :class:`vgsales.evaluation.simulation.SimulationDesign`."""
        # Imported here: the evaluation package imports this module.
        from vgsales.evaluation.simulation import SimulationDesign

        values = {f.name: getattr(self, f.name) for f in fields(self)}
        values.pop("n_replications")
        return SimulationDesign(**values)


@dataclass(frozen=True)
class ExplainConfig:
    """TreeSHAP explanations of the boosting models.

    ``vgsales explain`` fits each model in ``models`` on all development
    years with its ``models.params`` and explains at most ``max_rows``
    development rows (all of them when None). Figures show the ``top`` most
    important columns. The models are checked to be boosting models when
    the command runs. For the first available model, the command also plots
    the dependence of the ``dependence`` most important ordered columns and
    decomposes the predictions of the development rows of ``titles``, or,
    when no titles are given, of ``n_local`` rows at evenly spaced ranks of
    the predicted sales. With ``--holdout``, the permutation importance of
    that model on the holdout is averaged over ``n_repeats`` permutations.
    """

    models: tuple[str, ...] = ("xgboost", "lightgbm", "catboost")
    max_rows: int | None = 2000
    top: int = 15
    dependence: int = 4
    titles: tuple[str, ...] = ()
    n_local: int = 3
    n_repeats: int = 10

    def __post_init__(self) -> None:
        object.__setattr__(self, "models", tuple(self.models))
        object.__setattr__(self, "titles", tuple(self.titles))
        if not self.models:
            raise ValueError("explain.models must name at least one model")
        if len(set(self.models)) != len(self.models):
            raise ValueError(f"explain.models has duplicates: {self.models}")
        if self.max_rows is not None:
            _require_int("explain.max_rows", self.max_rows, 1)
        _require_int("explain.top", self.top, 1)
        _require_int("explain.dependence", self.dependence, 0)
        _require_int("explain.n_local", self.n_local, 0)
        _require_int("explain.n_repeats", self.n_repeats, 1)
        for title in self.titles:
            if not isinstance(title, str) or not title.strip():
                raise TypeError(f"explain.titles must hold titles, got {title!r}")


@dataclass(frozen=True)
class DriftConfig:
    """Drift statistics of ``vgsales drift`` (:mod:`vgsales.monitoring`).

    Numeric columns are binned at ``n_bins`` reference quantiles and
    categorical columns keep their ``max_categories`` most frequent reference
    categories (all of them when None) for the population stability index,
    whose bins receive a pseudo-count of ``smoothing``. The chi-square test
    merges categories with expected counts below ``min_expected``. A column
    is flagged as a moderate (major) shift when its index reaches
    ``moderate`` (``major``) and its Holm-adjusted p-value is below
    ``alpha``.
    """

    n_bins: int = 10
    max_categories: int | None = 20
    smoothing: float = 0.5
    min_expected: float = 5.0
    alpha: float = 0.05
    moderate: float = 0.1
    major: float = 0.25

    def __post_init__(self) -> None:
        _require_int("drift.n_bins", self.n_bins, 2)
        if self.max_categories is not None:
            _require_int("drift.max_categories", self.max_categories, 1)
        for name in ("smoothing", "min_expected", "alpha", "moderate", "major"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"drift.{name} must be a number, got {value!r}")
        if self.smoothing < 0:
            raise ValueError("drift.smoothing must be non-negative")
        if self.min_expected <= 0:
            raise ValueError("drift.min_expected must be positive")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("drift.alpha must lie in (0, 1)")
        if not 0.0 < self.moderate <= self.major:
            raise ValueError("drift thresholds must satisfy 0 < moderate <= major")


@dataclass(frozen=True)
class TrackingConfig:
    """MLflow experiment tracking (:mod:`vgsales.tracking`).

    Tracking is off unless ``enabled`` is true. Runs go to the experiment
    ``experiment`` in the backend store ``tracking_uri`` (the MLflow default
    when None); a new experiment stores its artifacts under
    ``artifact_location``, or where MLflow chooses when None. ``vgsales
    train`` adds the fitted model as a new version of ``registered_model``
    in the model registry, or only logs it when that is None.
    """

    enabled: bool = False
    tracking_uri: str | None = "sqlite:///mlflow.db"
    experiment: str = "vgsales"
    artifact_location: str | None = None
    registered_model: str | None = "vgsales"

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError(
                f"tracking.enabled must be true or false, got {self.enabled!r}"
            )
        if not isinstance(self.experiment, str) or not self.experiment.strip():
            raise TypeError("tracking.experiment must be a non-empty name")
        for name in ("tracking_uri", "artifact_location", "registered_model"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise TypeError(f"tracking.{name} must be a non-empty string or null")


@dataclass(frozen=True)
class OutputConfig:
    """Directories for fitted models, generated reports and tuned parameters."""

    model_dir: str = "models"
    report_dir: str = "reports"
    tuned_dir: str = "configs/tuned"


@dataclass(frozen=True)
class Config:
    """Full pipeline configuration."""

    seed: int = 42
    data: DataConfig = DataConfig()
    target: TargetConfig = TargetConfig()
    split: SplitConfig = SplitConfig()
    features: FeatureConfig = FeatureConfig()
    models: ModelConfig = field(default_factory=ModelConfig)
    series: SeriesConfig = field(default_factory=SeriesConfig)
    tuning: TuningConfig = TuningConfig()
    recency: RecencyConfig = RecencyConfig()
    model_set: ModelSetConfig = ModelSetConfig()
    challenger: ChallengerConfig = ChallengerConfig()
    combination: CombinationConfig = CombinationConfig()
    stability: StabilityConfig = StabilityConfig()
    monotone: MonotoneConfig = field(default_factory=MonotoneConfig)
    censoring: CensoringConfig = CensoringConfig()
    ablation: AblationConfig = field(default_factory=AblationConfig)
    intervals: IntervalConfig = field(default_factory=IntervalConfig)
    slate: SlateConfig = SlateConfig()
    decisions: DecisionConfig = DecisionConfig()
    events: EventConfig = EventConfig()
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    explain: ExplainConfig = ExplainConfig()
    drift: DriftConfig = DriftConfig()
    tracking: TrackingConfig = TrackingConfig()
    output: OutputConfig = OutputConfig()

    def __post_init__(self) -> None:
        # A combination builds its components with their models.params, which
        # may only be given for listed models, and is compared with them on
        # the same folds, so its components must be evaluated as well.
        listed = (*self.models.evaluate, self.models.train)
        if any(name.startswith(COMBINATION_PREFIX) for name in listed):
            missing = [
                name
                for name in self.combination.components
                if name not in self.models.evaluate
            ]
            if missing:
                raise ValueError(
                    f"combination.components {missing} must be listed in "
                    "models.evaluate when a combination is evaluated or trained"
                )

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as plain Python types."""
        return asdict(self)


_SECTIONS: dict[str, type] = {
    "data": DataConfig,
    "target": TargetConfig,
    "split": SplitConfig,
    "features": FeatureConfig,
    "models": ModelConfig,
    "series": SeriesConfig,
    "tuning": TuningConfig,
    "recency": RecencyConfig,
    "model_set": ModelSetConfig,
    "challenger": ChallengerConfig,
    "combination": CombinationConfig,
    "stability": StabilityConfig,
    "monotone": MonotoneConfig,
    "censoring": CensoringConfig,
    "ablation": AblationConfig,
    "intervals": IntervalConfig,
    "slate": SlateConfig,
    "decisions": DecisionConfig,
    "events": EventConfig,
    "simulation": SimulationConfig,
    "explain": ExplainConfig,
    "drift": DriftConfig,
    "tracking": TrackingConfig,
    "output": OutputConfig,
}


def _build_section(cls: type, values: Any, name: str) -> Any:
    if values is None:
        values = {}
    if not isinstance(values, dict):
        raise TypeError(f"section '{name}' must be a mapping")
    allowed = {f.name for f in fields(cls)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"unknown keys in section '{name}': {sorted(unknown)}")
    return cls(**values)


def config_from_dict(raw: dict[str, Any]) -> Config:
    """Build a validated configuration from a nested mapping.

    Parameters
    ----------
    raw : dict
        Mapping with optional keys ``seed``, ``data``, ``target``, ``split``,
        ``features``, ``models``, ``series``, ``tuning``, ``recency``,
        ``model_set``, ``challenger``, ``combination``, ``stability``,
        ``monotone``, ``censoring``, ``ablation``, ``intervals``, ``slate``,
        ``decisions``, ``events``, ``simulation``, ``explain``, ``drift``,
        ``tracking`` and ``output``. Missing keys take their default values.

    Returns
    -------
    Config
        Immutable configuration object.

    Raises
    ------
    ValueError
        If a key is unknown or a value is out of range.
    TypeError
        If a value has the wrong type.
    """
    unknown = set(raw) - {"seed", *_SECTIONS}
    if unknown:
        raise ValueError(f"unknown top-level keys: {sorted(unknown)}")
    seed = raw.get("seed", 42)
    _require_int("seed", seed, 0)
    sections = {
        name: _build_section(cls, raw.get(name), name)
        for name, cls in _SECTIONS.items()
    }
    return Config(seed=seed, **sections)


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    """Load and validate a YAML configuration file.

    Parameters
    ----------
    path : str or Path, optional
        Path to the YAML file. Defaults to ``configs/default.yaml``.

    Returns
    -------
    Config
        Validated configuration.
    """
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return config_from_dict(raw)
