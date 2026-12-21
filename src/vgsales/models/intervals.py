r"""Registry of the prediction interval methods.

Every method returns an unfitted estimator with ``predict`` and
``predict_interval`` that takes the pre-release feature frame and the
modelling-scale target, at the nominal level ``intervals.alpha``, so that
all methods can be cross-validated on identical folds by
:func:`vgsales.evaluation.interval_cv.compare_intervals`.

- ``quantile``: LightGBM quantile regression at the levels
  :math:`\alpha / 2`, :math:`1 / 2` and :math:`1 - \alpha / 2`
  (:mod:`vgsales.models.quantile`).
- ``conformal``: split conformal intervals around ``intervals.point_model``
  (:mod:`vgsales.models.conformal`).
- ``mondrian``: split conformal intervals around the same point model with
  one conformal quantile per category of ``intervals.mondrian_by``
  (:mod:`vgsales.models.mondrian`).
- ``group_conformal``: split conformal intervals around the same point model
  whose threshold is a quantile regression of the scores on the indicators of
  the categories of ``intervals.group_by`` and of
  ``intervals.group_forecast_bins`` ranges of the point forecast, with
  coverage within each of these overlapping groups
  (:mod:`vgsales.models.group_conformal`).
- ``weighted``: split conformal intervals around the same point model with
  calibration scores weighted by the estimated likelihood ratio of the
  forecast batch against the calibration rows, from the classifier settings
  ``intervals.weighted_*`` (:mod:`vgsales.models.weighted_conformal`).
- ``normalized``: split conformal intervals around the same point model with
  calibration residuals divided by the prediction of
  ``intervals.scale_model``, fitted on the absolute residuals of the point
  model or, with ``intervals.scale_link: log``, on their logarithm
  (:mod:`vgsales.models.normalized`).
- ``gaussian``: a Gaussian predictive distribution of the modelling-scale
  target around the same point model, with the scale model of the
  ``normalized`` method and its factor estimated on the calibration years
  (:mod:`vgsales.models.gaussian`). Its interval is the central Gaussian
  interval, and the full distribution is scored by
  :func:`vgsales.evaluation.interval_cv.cross_validate_intervals`.
- ``student_t``: a location-scale Student-t distribution with the point and
  scale models of ``gaussian``, whose scale factor and degrees of freedom
  are estimated by maximum likelihood on the calibration years
  (:mod:`vgsales.models.student_t`).
- ``recalibrated``: the distribution named by ``intervals.recalibration_base``
  with its quantiles read on the grid of ``intervals.n_levels`` levels at the
  levels given by the empirical quantile function of its PIT values on the
  calibration years (:mod:`vgsales.models.recalibration`).
- ``conformal_distribution``: a split conformal predictive distribution, the
  forecast of ``intervals.point_model`` plus the signed residuals of the
  calibration years, divided by the scale of the ``normalized`` method when
  ``intervals.conformal_distribution_scaled`` is True, with quantiles on the
  grid of ``intervals.n_levels`` levels and a randomized PIT
  (:mod:`vgsales.models.conformal_distribution`).
- ``quantile_grid``: LightGBM quantile regression at the ``intervals.n_levels``
  levels :math:`k / (K + 1)`, whose quantiles describe the predictive
  distribution and include the median and the bounds of the interval.
- ``mlp_quantile_grid``: an entity-embedding network with one output per
  level of the same grid, non-crossing by construction and trained on the
  pinball loss averaged over the grid, with the ``models.params`` of ``mlp``
  (:mod:`vgsales.models.neural.quantile`).
- ``mlp_mixture``: a mixture density network on the same embeddings, with
  ``intervals.mixture_components`` Gaussian components of the modelling-scale
  target trained on the negative log-likelihood and quantiles on the grid
  found by bisection, with the ``models.params`` of ``mlp``
  (:mod:`vgsales.models.neural.mixture`).
- ``quantile_average``: the average of the quantiles of
  ``intervals.average_components``, built as above, on the grid of
  ``intervals.n_levels`` levels, with equal weights or the simplex weights
  that minimize the CRPS on the grid over out-of-fold rows of the latest
  training years (:mod:`vgsales.models.quantile_average`).
- ``cqr``: conformalized quantile regression, the ``quantile`` models fitted
  on the earlier training years and calibrated on the latest
  ``intervals.calibration_years``.

:func:`conformal_interval` wraps any point model in one of the split
conformal methods, as the serving bundle does with its own point model.
"""

from __future__ import annotations

from typing import Any, Final

from sklearn.base import BaseEstimator

from vgsales.config import Config
from vgsales.models.conformal import (
    ConformalQuantileRegressor,
    SplitConformalRegressor,
)
from vgsales.models.conformal_distribution import ConformalDistributionRegressor
from vgsales.models.gaussian import GaussianRegressor
from vgsales.models.group_conformal import GroupConformalRegressor
from vgsales.models.mondrian import MondrianConformalRegressor
from vgsales.models.normalized import NormalizedConformalRegressor
from vgsales.models.quantile import (
    grid_interval_index,
    make_quantile_grid,
    make_quantile_interval,
)
from vgsales.models.quantile_average import QuantileAverageRegressor
from vgsales.models.recalibration import RecalibratedRegressor
from vgsales.models.registry import make_model, missing_dependency, model_params
from vgsales.models.student_t import StudentTRegressor
from vgsales.models.weighted_conformal import (
    WeightedConformalRegressor,
    make_domain_classifier,
)

INTERVAL_METHODS: Final = (
    "quantile",
    "conformal",
    "mondrian",
    "group_conformal",
    "weighted",
    "normalized",
    "gaussian",
    "student_t",
    "recalibrated",
    "conformal_distribution",
    "quantile_grid",
    "mlp_quantile_grid",
    "mlp_mixture",
    "quantile_average",
    "cqr",
)
# Methods built from intervals.point_model and intervals.scale_model.
SCALE_MODEL_METHODS: Final = ("normalized", "gaussian", "student_t", "recalibrated")
POINT_MODEL_METHODS: Final = (
    "conformal",
    "mondrian",
    "group_conformal",
    "weighted",
    "normalized",
)
METHOD_SUMMARIES: Final = {
    "quantile": "LightGBM quantile regression at the levels alpha/2, 1/2 and "
    "1 - alpha/2, fitted on all training years",
    "conformal": "split conformal interval of constant log width around the "
    "point model, calibrated on the latest training years",
    "mondrian": "split conformal interval around the point model with one "
    "conformal quantile per category, calibrated on the latest training years",
    "group_conformal": "split conformal interval around the point model whose "
    "threshold is a quantile regression of the calibration scores on group "
    "indicators, with coverage in every group of several overlapping "
    "partitions, calibrated on the latest training years",
    "weighted": "split conformal interval around the point model with "
    "calibration scores weighted by the estimated likelihood ratio of the "
    "forecast rows, calibrated on the latest training years",
    "normalized": "split conformal interval around the point model whose width "
    "is proportional to a fitted model of the absolute residual, calibrated on "
    "the latest training years",
    "gaussian": "Gaussian predictive distribution of log(1 + sales) around the "
    "point model, with a standard deviation proportional to the exponential of "
    "a fitted model of the log absolute residual and its factor estimated on "
    "the latest training years",
    "student_t": "Student-t predictive distribution of log(1 + sales) around "
    "the point model, with the scale of the gaussian method and the scale "
    "factor and degrees of freedom estimated by maximum likelihood on the "
    "latest training years",
    "recalibrated": "parametric predictive distribution of log(1 + sales) with "
    "its quantiles read at the levels given by the empirical distribution of its "
    "PIT values on the latest training years, on an equally spaced grid",
    "conformal_distribution": "split conformal predictive distribution of "
    "log(1 + sales), the point model plus the signed residuals of the latest "
    "training years, on an equally spaced grid, with a randomized PIT that is "
    "uniform when the calibration and forecast years are exchangeable",
    "quantile_grid": "LightGBM quantile regression on an equally spaced grid "
    "of levels, rearranged, with the median and the interval read from the "
    "grid, fitted on all training years",
    "mlp_quantile_grid": "entity-embedding network with one output per level of "
    "an equally spaced grid, increasing by construction and trained on the "
    "pinball loss averaged over the grid, with the median and the interval "
    "read from the grid, fitted on all training years",
    "mlp_mixture": "mixture density network on entity embeddings that predicts "
    "the weights, means and scales of Gaussian components of log(1 + sales), "
    "trained on the negative log-likelihood, with quantiles on the grid found by "
    "bisection of the mixture distribution function and the median and the "
    "interval read from the grid, fitted on all training years",
    "quantile_average": "weighted average of the quantiles of several predictive "
    "distributions of log(1 + sales) at the levels of an equally spaced grid, "
    "with the components refitted on all training years",
    "cqr": "conformalized quantile regression, with the quantile models fitted "
    "on the earlier training years and calibrated on the latest ones",
}


def _check_method(method: str) -> None:
    if method not in INTERVAL_METHODS:
        raise ValueError(
            f"unknown interval method {method!r}; choose from {INTERVAL_METHODS}"
        )


def interval_dependency(method: str, config: Config) -> str | None:
    """Return an install hint when ``method`` needs a missing library, else None.

    Raises
    ------
    ValueError
        If ``method`` is unknown or the point or scale model is not registered.
    """
    _check_method(method)
    if method == "conformal_distribution":
        hint = missing_dependency(config.intervals.point_model, config)
        if hint is None and config.intervals.conformal_distribution_scaled:
            hint = missing_dependency(config.intervals.scale_model, config)
        return hint
    if method in SCALE_MODEL_METHODS:
        return missing_dependency(config.intervals.point_model, config) or (
            missing_dependency(config.intervals.scale_model, config)
        )
    if method in POINT_MODEL_METHODS:
        return missing_dependency(config.intervals.point_model, config)
    if method in ("mlp_quantile_grid", "mlp_mixture"):
        return missing_dependency("mlp")
    if method == "quantile_average":
        hints = (
            interval_dependency(component, config)
            for component in config.intervals.average_components
        )
        return next((hint for hint in hints if hint is not None), None)
    return missing_dependency("lightgbm")


def conformal_interval(
    method: str,
    point: BaseEstimator,
    config: Config,
    scale: BaseEstimator | None = None,
) -> SplitConformalRegressor:
    """Wrap a point model in a split conformal interval method.

    Parameters
    ----------
    method : str
        Name from :data:`POINT_MODEL_METHODS`.
    point : estimator
        Unfitted point model on the modelling scale.
    config : Config
        Pipeline configuration; ``intervals`` sets the level, the
        calibration years and the parameters of the method.
    scale : estimator, optional
        Unfitted scale model of the ``normalized`` method. Defaults to
        ``intervals.scale_model`` with its ``models.params``.

    Returns
    -------
    SplitConformalRegressor
        Unfitted interval model; the Mondrian, group, weighted and normalized
        methods are subclasses.

    Raises
    ------
    ValueError
        If ``method`` does not wrap a point model.
    """
    if method not in POINT_MODEL_METHODS:
        raise ValueError(
            f"interval method {method!r} does not wrap a point model; choose "
            f"from {POINT_MODEL_METHODS}"
        )
    settings = config.intervals
    common: dict[str, Any] = {
        "alpha": settings.alpha,
        "calibration_years": settings.calibration_years,
    }
    if method == "mondrian":
        return MondrianConformalRegressor(
            point,
            by=settings.mondrian_by,
            min_group_size=settings.min_group_size,
            **common,
        )
    if method == "group_conformal":
        return GroupConformalRegressor(
            point,
            by=settings.group_by,
            forecast_bins=settings.group_forecast_bins,
            min_group_size=settings.min_group_size,
            **common,
        )
    if method == "weighted":
        classifier = make_domain_classifier(
            settings.weighted_categorical,
            settings.weighted_numeric,
            C=settings.weighted_C,
        )
        return WeightedConformalRegressor(
            point,
            classifier=classifier,
            clip=settings.weighted_clip,
            min_batch=settings.weighted_min_batch,
            **common,
        )
    if method == "normalized":
        return NormalizedConformalRegressor(
            point,
            scale if scale is not None else make_model(settings.scale_model, config),
            scale_folds=settings.scale_folds,
            scale_floor=settings.scale_floor,
            scale_link=settings.scale_link,
            **common,
        )
    return SplitConformalRegressor(point, **common)


def make_interval_model(method: str, config: Config) -> BaseEstimator:
    """Build the unfitted interval model of ``method`` from the configuration.

    Parameters
    ----------
    method : str
        Name from :data:`INTERVAL_METHODS`.
    config : Config
        Pipeline configuration; ``intervals`` sets the level and the
        method parameters, ``features`` the preprocessing and ``seed`` the
        random state of the boosting models.

    Returns
    -------
    estimator
        Unfitted interval model.

    Raises
    ------
    ValueError
        If ``method`` is unknown.
    ImportError
        If a library the method needs is not installed.
    """
    hint = interval_dependency(method, config)
    if hint is not None:
        raise ImportError(f"interval method {method!r} is unavailable: {hint}")
    settings = config.intervals
    if method in POINT_MODEL_METHODS:
        return conformal_interval(
            method, make_model(settings.point_model, config), config
        )
    if method == "recalibrated":
        base = make_interval_model(settings.recalibration_base, config)
        return RecalibratedRegressor(
            base, n_levels=settings.n_levels, alpha=settings.alpha
        )
    if method == "quantile_average":
        grid_interval_index(settings.n_levels, settings.alpha)
        return QuantileAverageRegressor(
            [
                (name, make_interval_model(name, config))
                for name in settings.average_components
            ],
            method=settings.average_weighting,
            n_levels=settings.n_levels,
            alpha=settings.alpha,
            inner_folds=settings.average_inner_folds,
            min_train_years=settings.average_min_train_years,
        )
    if method == "conformal_distribution":
        grid_interval_index(settings.n_levels, settings.alpha)
        scale = (
            make_model(settings.scale_model, config)
            if settings.conformal_distribution_scaled
            else None
        )
        return ConformalDistributionRegressor(
            make_model(settings.point_model, config),
            scale,
            n_levels=settings.n_levels,
            alpha=settings.alpha,
            calibration_years=settings.calibration_years,
            scale_folds=settings.scale_folds,
            scale_floor=settings.scale_floor,
            random_state=config.seed,
            tail=settings.conformal_distribution_tail,
            tail_share=settings.tail_share,
            scale_link=settings.scale_link,
        )
    if method in ("gaussian", "student_t"):
        distribution = GaussianRegressor if method == "gaussian" else StudentTRegressor
        return distribution(
            make_model(settings.point_model, config),
            make_model(settings.scale_model, config),
            alpha=settings.alpha,
            calibration_years=settings.calibration_years,
            scale_folds=settings.scale_folds,
            scale_floor=settings.scale_floor,
        )
    if method == "mlp_quantile_grid":
        from vgsales.models.neural.quantile import QuantileMLPRegressor

        grid_interval_index(settings.n_levels, settings.alpha)
        return QuantileMLPRegressor(
            n_levels=settings.n_levels,
            alpha=settings.alpha,
            config=config.features,
            **model_params("mlp", config),
        )
    if method == "mlp_mixture":
        from vgsales.models.neural.mixture import MixtureMLPRegressor

        grid_interval_index(settings.n_levels, settings.alpha)
        return MixtureMLPRegressor(
            n_components=settings.mixture_components,
            min_scale=settings.mixture_min_scale,
            n_levels=settings.n_levels,
            alpha=settings.alpha,
            config=config.features,
            **model_params("mlp", config),
        )
    params = {"random_state": config.seed, **settings.quantile_params}
    if method == "quantile_grid":
        return make_quantile_grid(
            settings.n_levels, settings.alpha, config.features, **params
        )
    quantile = make_quantile_interval(settings.alpha, config.features, **params)
    if method == "quantile":
        return quantile
    return ConformalQuantileRegressor(
        quantile, alpha=settings.alpha, calibration_years=settings.calibration_years
    )
