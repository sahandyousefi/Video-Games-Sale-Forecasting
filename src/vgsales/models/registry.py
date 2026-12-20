"""Registry of the models that the command line can compare and train.

Every model is built from its name and the pipeline configuration, takes the
pre-release feature frame as input and is fitted on the modelling scale of
the target, so that any two models can be cross-validated on identical folds
by :func:`vgsales.evaluation.cv.compare_models`. Models whose library is an
optional dependency name the module they need, and :func:`is_available`
reports whether it can be imported. The PyTorch modules are imported only
when a neural model is built, so the registry loads without ``torch``.

Every model takes the parameter ``half_life``. When it is set, the model is
fitted with the exponential recency weights of
:mod:`vgsales.models.weighting`; models whose final estimator does not accept
sample weights (``group_median``, ``mlp`` and the combinations) reject it.

The combinations ``combination_mean`` and ``combination_stacked`` combine
the forecasts of the registered models listed in ``combination.components``
(:mod:`vgsales.models.combination`). They need the optional libraries of
their components, so their availability depends on the configuration.

``tobit`` and ``xgboost_aft`` take the recorded sales of censored training rows as
lower bounds (:mod:`vgsales.models.censored`, :mod:`vgsales.models.aft`). The
default configuration does not compare them: with ``split.holdout_years`` above
``data.censoring_window_years`` the development rows hold no censored release, and
they coincide with ``ridge`` and ``xgboost``.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Final

from sklearn.base import BaseEstimator

from vgsales.config import Config
from vgsales.models.baselines import make_baseline
from vgsales.models.boosting import make_boosting
from vgsales.models.censored import make_censored
from vgsales.models.combination import CombinedRegressor, combination_method
from vgsales.models.weighting import (
    RecencyWeightedRegressor,
    accepts_sample_weight,
    check_half_life,
)


@dataclass(frozen=True)
class ModelSpec:
    """Description of a registered model.

    Attributes
    ----------
    name : str
        Name used in the configuration and on the command line.
    family : {"baseline", "censored", "boosting", "neural", "combination"}
        Factory that builds the model.
    requires : str or None
        Module of an optional dependency, or None for core dependencies only.
    extra : str or None
        Optional-dependency group of ``pyproject.toml`` that installs it.
    summary : str
        One-line description.
    seeded : bool, default False
        Whether the fit depends on a seed, given as ``random_state``.
    """

    name: str
    family: str
    requires: str | None
    extra: str | None
    summary: str
    seeded: bool = False


REGISTRY: Final[dict[str, ModelSpec]] = {
    spec.name: spec
    for spec in (
        ModelSpec(
            "global_median",
            "baseline",
            None,
            None,
            "median of the training target",
        ),
        ModelSpec(
            "group_median",
            "baseline",
            None,
            None,
            "median by genre and console with back-off",
        ),
        ModelSpec(
            "ridge",
            "baseline",
            None,
            None,
            "ridge regression on the standardized features",
        ),
        ModelSpec(
            "tobit",
            "censored",
            None,
            None,
            "ridge regression with the sales of recent releases as lower bounds",
        ),
        ModelSpec(
            "xgboost_aft",
            "censored",
            "xgboost",
            "gbm",
            "XGBoost with the sales of recent releases as lower bounds",
            seeded=True,
        ),
        ModelSpec(
            "xgboost",
            "boosting",
            "xgboost",
            "gbm",
            "XGBoost on one-hot and target-encoded features",
            seeded=True,
        ),
        ModelSpec(
            "lightgbm",
            "boosting",
            "lightgbm",
            "gbm",
            "LightGBM with native categorical splits",
            seeded=True,
        ),
        ModelSpec(
            "catboost",
            "boosting",
            "catboost",
            "gbm",
            "CatBoost with ordered target statistics in release order",
            seeded=True,
        ),
        ModelSpec(
            "mlp",
            "neural",
            "torch",
            "dl",
            "MLP on entity embeddings with temporal early stopping",
            seeded=True,
        ),
        ModelSpec(
            "combination_mean",
            "combination",
            None,
            None,
            "equal-weight combination of the configured components",
        ),
        ModelSpec(
            "combination_stacked",
            "combination",
            None,
            None,
            "simplex-weighted combination stacked on inner out-of-fold forecasts",
        ),
    )
}

HALF_LIFE: Final = "half_life"

MODEL_NAMES: Final = tuple(REGISTRY)


def get_spec(name: str) -> ModelSpec:
    """Return the specification of model ``name``.

    Raises
    ------
    ValueError
        If ``name`` is not registered.
    """
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}") from None


def component_names(name: str, config: Config | None = None) -> tuple[str, ...]:
    """Return the registered models whose forecasts model ``name`` uses.

    Parameters
    ----------
    name : str
        Registered model name.
    config : Config, optional
        Configuration whose ``combination.components`` a combination uses;
        the default configuration when None.

    Returns
    -------
    tuple of str
        The configured components of a combination, else ``(name,)``.

    Raises
    ------
    ValueError
        If ``name`` is not registered.
    """
    if get_spec(name).family != "combination":
        return (name,)
    return (config or Config()).combination.components


def required_modules(name: str, config: Config | None = None) -> tuple[str, ...]:
    """Return the optional modules that model ``name`` imports.

    Parameters are as for :func:`component_names`.
    """
    modules = (get_spec(c).requires for c in component_names(name, config))
    return tuple(dict.fromkeys(m for m in modules if m is not None))


def _install_hint(name: str) -> str | None:
    spec = get_spec(name)
    if spec.requires is None or importlib.util.find_spec(spec.requires) is not None:
        return None
    return f"{spec.requires} is not installed (pip install 'vgsales[{spec.extra}]')"


def missing_dependency(name: str, config: Config | None = None) -> str | None:
    """Return an install hint when a library of ``name`` is missing, else None.

    A combination is unavailable when any of its components is. ``config``
    is as for :func:`component_names`.
    """
    if get_spec(name).family != "combination":
        return _install_hint(name)
    for component in component_names(name, config):
        hint = _install_hint(component)
        if hint is not None:
            return f"component {component}: {hint}"
    return None


def is_available(name: str, config: Config | None = None) -> bool:
    """Return whether model ``name`` can be built and fitted."""
    return missing_dependency(name, config) is None


def model_params(name: str, config: Config, **overrides: Any) -> dict[str, Any]:
    """Resolve the keyword arguments with which model ``name`` is built.

    Configured parameters are updated with ``overrides``. Seeded models
    receive ``config.seed`` as ``random_state`` unless one is given.

    Raises
    ------
    ValueError
        If ``name`` is not registered.
    """
    spec = get_spec(name)
    params = {**config.models.params_for(name), **overrides}
    if spec.seeded:
        params.setdefault("random_state", config.seed)
    return params


def _combination(name: str, config: Config, params: dict[str, Any]) -> BaseEstimator:
    settings = config.combination
    estimators = []
    for component in settings.components:
        if get_spec(component).family == "combination":
            raise ValueError(f"component {component!r} of {name!r} is a combination")
        estimators.append((component, make_model(component, config)))
    kwargs = {
        "inner_folds": settings.inner_folds,
        "min_train_years": settings.min_train_years,
        **params,
    }
    return CombinedRegressor(estimators, method=combination_method(name), **kwargs)


def _build(name: str, config: Config, params: dict[str, Any]) -> BaseEstimator:
    family = get_spec(name).family
    if family == "combination":
        return _combination(name, config, params)
    if family == "boosting":
        return make_boosting(name, config.features, **params)
    if family == "censored":
        return make_censored(name, config.features, **params)
    if family == "neural":
        from vgsales.models.neural.regressor import EmbeddingMLPRegressor

        return EmbeddingMLPRegressor(config=config.features, **params)
    return make_baseline(name, config.features, **params)


def make_model(name: str, config: Config, **overrides: Any) -> BaseEstimator:
    """Build the unfitted model ``name`` with its configured parameters.

    Parameters
    ----------
    name : str
        Registered model name.
    config : Config
        Pipeline configuration. ``features`` configures the preprocessing and
        the parameters are resolved by :func:`model_params`.
    **overrides
        Keyword arguments that replace the configured ones.

    Returns
    -------
    estimator
        Unfitted estimator that takes the pre-release feature frame. With a
        ``half_life`` parameter it is a
        :class:`vgsales.models.weighting.RecencyWeightedRegressor` around the
        model. A combination is a
        :class:`vgsales.models.combination.CombinedRegressor` of its
        components, each built by this function; its ``models.params`` and
        ``overrides`` replace the settings of the ``combination`` section.

    Raises
    ------
    ValueError
        If ``name`` is not registered, or ``half_life`` is not positive or
        is set for a model that does not accept sample weights.
    ImportError
        If the optional library of the model is not installed.
    """
    params = model_params(name, config, **overrides)
    half_life = check_half_life(params.pop(HALF_LIFE, None))
    hint = missing_dependency(name, config)
    if hint is not None:
        raise ImportError(f"model {name!r} is unavailable: {hint}")
    estimator = _build(name, config, params)
    if half_life is None:
        return estimator
    if not accepts_sample_weight(estimator):
        raise ValueError(
            f"model {name!r} does not accept sample weights; remove its "
            f"{HALF_LIFE} parameter"
        )
    return RecencyWeightedRegressor(estimator, half_life)


def supports_recency_weights(name: str, config: Config) -> bool:
    """Return whether model ``name`` can be fitted with recency weights.

    Raises
    ------
    ValueError
        If ``name`` is not registered.
    ImportError
        If the optional library of the model is not installed.
    """
    return accepts_sample_weight(make_model(name, config, **{HALF_LIFE: None}))
