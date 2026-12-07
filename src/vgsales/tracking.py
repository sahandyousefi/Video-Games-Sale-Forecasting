"""Experiment tracking with MLflow behind an optional-dependency guard.

MLflow is installed with ``pip install "vgsales[track]"`` and imported only
when tracking is enabled in the ``tracking`` configuration section. The
commands talk to a :class:`Tracker`; when tracking is disabled they receive
the base class, whose methods do nothing, so that the code paths are the
same with and without MLflow.

Parameters are flattened to dotted keys (``models.params.lightgbm.num_leaves``)
and converted to strings. Non-finite metrics, such as the spread of a single
fold, are not logged, because MLflow stores them inconsistently across
backends. Recent MLflow releases refuse the file-based store, so the default
backend is a local SQLite database.

The helpers at the end of the module map the results of the commands onto
runs. Per-fold scores are logged as the steps of ``fold_<metric>``, with the
fold index as the step, and their aggregates as ``<metric>_mean``,
``<metric>_std`` and ``<metric>_pooled``. A search logs the objective of each
completed trial as the steps of ``trial_<metric>``, with the trial number as
the step. Fitted models are logged in the scikit-learn flavour of MLflow and
can be added to the model registry. They are serialized with cloudpickle
because the skops format does not accept the estimators of this package, so a
registered model should be loaded only from a trusted registry, in an
environment where ``vgsales`` is installed.
"""

from __future__ import annotations

import importlib.util
import math
import re
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd

from vgsales.config import TrackingConfig

if TYPE_CHECKING:
    from vgsales.evaluation.cv import CVResult
    from vgsales.tuning.search import TuningResult

MAX_PARAM_LENGTH: Final = 6000
MODEL_ARTIFACT: Final = "model"
CORE_REQUIREMENTS: Final = (
    "scikit-learn",
    "numpy",
    "pandas",
    "scipy",
    "joblib",
    "cloudpickle",
)
CV_AGGREGATES: Final = ("mean", "std", "pooled")
_INVALID_KEY = re.compile(r"[^\w\-. /]")


def mlflow_available() -> bool:
    """Return whether MLflow can be imported."""
    return importlib.util.find_spec("mlflow") is not None


def _mlflow() -> Any:
    try:
        import mlflow
    except ImportError as error:
        raise ImportError(
            'experiment tracking needs MLflow: pip install "vgsales[track]"'
        ) from error
    return mlflow


def clean_key(key: str) -> str:
    """Replace characters that MLflow does not accept in keys with ``_``."""
    return _INVALID_KEY.sub("_", str(key))


def _text(value: Any) -> str:
    if isinstance(value, list | tuple):
        value = [_text(item) for item in value]
    text = str(value)
    if len(text) > MAX_PARAM_LENGTH:
        text = text[: MAX_PARAM_LENGTH - 3] + "..."
    return text


def flatten_params(params: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten a nested mapping into dotted keys with string values.

    Parameters
    ----------
    params : mapping
        Possibly nested parameters, such as ``Config.to_dict()``.
    prefix : str, optional
        Prefix of every key.

    Returns
    -------
    dict of str to str
        Keys cleaned by :func:`clean_key`; values longer than the MLflow
        limit of 6000 characters are truncated. Empty mappings are kept as
        ``"{}"`` so that the key remains visible.
    """
    flat: dict[str, str] = {}
    for key, value in params.items():
        name = clean_key(f"{prefix}.{key}" if prefix else str(key))
        if isinstance(value, Mapping) and value:
            flat.update(flatten_params(value, name))
        elif isinstance(value, Mapping):
            flat[name] = "{}"
        else:
            flat[name] = _text(value)
    return flat


def finite_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Keep the finite numeric metrics, with cleaned keys and float values.

    Booleans and values that cannot be converted to float are left out.
    """
    out = {}
    for key, value in metrics.items():
        if isinstance(value, bool | np.bool_):
            continue
        if not isinstance(value, int | float):
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
        if math.isfinite(value):
            out[clean_key(key)] = float(value)
    return out


class Tracker:
    """Tracker that records nothing; the interface used by the commands."""

    enabled: bool = False

    @contextmanager
    def run(
        self,
        name: str,
        tags: Mapping[str, Any] | None = None,
        nested: bool = False,
    ) -> Iterator[Tracker]:
        """Open a run for the duration of a ``with`` block."""
        yield self

    @property
    def run_id(self) -> str | None:
        """Identifier of the active run, or None."""
        return None

    def log_params(self, params: Mapping[str, Any], prefix: str = "") -> None:
        """Log possibly nested parameters."""

    def log_metrics(self, metrics: Mapping[str, Any], step: int | None = None) -> None:
        """Log the finite metrics, optionally at a step such as a fold index."""

    def set_tags(self, tags: Mapping[str, Any]) -> None:
        """Set tags on the active run."""

    def log_artifact(self, path: str | Path, directory: str | None = None) -> None:
        """Copy a file into the artifacts of the active run."""

    def log_text(self, text: str, artifact_file: str) -> None:
        """Store ``text`` as the artifact ``artifact_file`` of the active run."""

    def log_model(
        self,
        model: Any,
        X: pd.DataFrame,
        *,
        registered_model: str | None = None,
        requirements: Sequence[str] | None = None,
        tags: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Log a fitted model and optionally register it.

        Parameters
        ----------
        model : estimator
            Fitted scikit-learn compatible estimator.
        X : pandas.DataFrame
            Input rows from which the model signature is inferred.
        registered_model : str, optional
            Registered model to which a new version is added; the model is
            only logged when None.
        requirements : sequence of str, optional
            Pip requirements stored with the model.
        tags : mapping, optional
            Tags of the new model version.

        Returns
        -------
        str or None
            The registered version, or None when nothing was registered.
        """
        return None


class MlflowTracker(Tracker):
    """Tracker that records runs in an MLflow experiment.

    Parameters
    ----------
    experiment : str
        Experiment name; created when it does not exist.
    tracking_uri : str, optional
        Backend store, for example ``sqlite:///mlflow.db``. When None the
        MLflow default applies, which honours ``MLFLOW_TRACKING_URI``.
    artifact_location : str, optional
        Artifact root of a new experiment; MLflow chooses one when None.

    Raises
    ------
    ImportError
        If MLflow is not installed.
    """

    enabled = True

    def __init__(
        self,
        experiment: str,
        tracking_uri: str | None = None,
        artifact_location: str | None = None,
    ) -> None:
        self._mlflow = _mlflow()
        if tracking_uri is not None:
            self._mlflow.set_tracking_uri(tracking_uri)
        if self._mlflow.get_experiment_by_name(experiment) is None:
            self._mlflow.create_experiment(
                experiment, artifact_location=artifact_location
            )
        self.experiment_id = self._mlflow.set_experiment(experiment).experiment_id

    @contextmanager
    def run(
        self,
        name: str,
        tags: Mapping[str, Any] | None = None,
        nested: bool = False,
    ) -> Iterator[Tracker]:
        cleaned = {clean_key(k): _text(v) for k, v in (tags or {}).items()}
        with self._mlflow.start_run(run_name=name, tags=cleaned, nested=nested):
            yield self

    @property
    def run_id(self) -> str | None:
        run = self._mlflow.active_run()
        return None if run is None else run.info.run_id

    def log_params(self, params: Mapping[str, Any], prefix: str = "") -> None:
        flat = flatten_params(params, prefix)
        if flat:
            self._mlflow.log_params(flat)

    def log_metrics(self, metrics: Mapping[str, Any], step: int | None = None) -> None:
        finite = finite_metrics(metrics)
        if finite:
            self._mlflow.log_metrics(finite, step=step)

    def set_tags(self, tags: Mapping[str, Any]) -> None:
        self._mlflow.set_tags({clean_key(k): _text(v) for k, v in tags.items()})

    def log_artifact(self, path: str | Path, directory: str | None = None) -> None:
        self._mlflow.log_artifact(str(path), artifact_path=directory)

    def log_text(self, text: str, artifact_file: str) -> None:
        self._mlflow.log_text(text, artifact_file)

    def log_model(
        self,
        model: Any,
        X: pd.DataFrame,
        *,
        registered_model: str | None = None,
        requirements: Sequence[str] | None = None,
        tags: Mapping[str, Any] | None = None,
    ) -> str | None:
        from mlflow.models import infer_signature

        with warnings.catch_warnings():
            # The calendar columns are integers that are never missing.
            warnings.filterwarnings(
                "ignore", message="Hint: Inferred schema contains integer"
            )
            signature = infer_signature(X, np.asarray(model.predict(X)))
        info = self._mlflow.sklearn.log_model(
            model,
            name=MODEL_ARTIFACT,
            signature=signature,
            serialization_format="cloudpickle",
            pip_requirements=list(requirements) if requirements else None,
            registered_model_name=registered_model,
        )
        if registered_model is None:
            return None
        version = str(info.registered_model_version)
        client = self._mlflow.MlflowClient()
        for key, value in (tags or {}).items():
            client.set_model_version_tag(
                registered_model, version, clean_key(key), _text(value)
            )
        return version


def make_tracker(config: TrackingConfig) -> Tracker:
    """Build the tracker described by the ``tracking`` configuration.

    Parameters
    ----------
    config : TrackingConfig
        Tracking settings.

    Returns
    -------
    Tracker
        An :class:`MlflowTracker` when tracking is enabled, otherwise a
        :class:`Tracker` that records nothing.

    Raises
    ------
    ImportError
        If tracking is enabled and MLflow is not installed.
    """
    if not config.enabled:
        return Tracker()
    return MlflowTracker(
        config.experiment,
        tracking_uri=config.tracking_uri,
        artifact_location=config.artifact_location,
    )


def model_requirements(*requires: str | None) -> list[str]:
    """Pin the installed versions of the libraries a logged model needs.

    Parameters
    ----------
    *requires : str or None
        Distributions of the model's optional libraries, for example
        ``"lightgbm"`` (:func:`vgsales.models.registry.required_modules`).
        None entries are ignored.

    Returns
    -------
    list of str
        ``name==version`` for the core libraries and ``requires``; libraries
        that are not installed are left out.
    """
    optional = [name for name in requires if name and name not in CORE_REQUIREMENTS]
    names = [*CORE_REQUIREMENTS, *dict.fromkeys(optional)]
    pinned = []
    for name in names:
        try:
            pinned.append(f"{name}=={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            continue
    return pinned


def log_cv_result(tracker: Tracker, result: CVResult) -> None:
    """Log the per-fold scores and their aggregates for one model.

    Parameters
    ----------
    tracker : Tracker
        Tracker with an active run.
    result : CVResult
        Cross-validation result of the model.
    """
    columns = [*result.metrics, "fit_seconds"]
    for row in result.per_fold.to_dict("records"):
        fold_metrics = {f"fold_{name}": row[name] for name in columns if name in row}
        tracker.log_metrics(fold_metrics, step=int(row["fold"]))
    summary = result.summary()
    tracker.log_metrics(
        {
            f"{metric}_{aggregate}": summary.loc[aggregate, metric]
            for aggregate in CV_AGGREGATES
            for metric in result.metrics
        }
    )
    tracker.log_text(result.per_fold.to_csv(index=False), "cv_folds.csv")


def log_tuning_result(tracker: Tracker, result: TuningResult) -> None:
    """Log the outcome of a hyperparameter search.

    Fixed and best parameters are logged under the prefixes ``fixed`` and
    ``best``, the per-fold scores of the best trial as the steps of
    ``best_fold_<metric>`` and the trial table as ``trials.csv``.
    """
    metric = result.metric
    tracker.log_params(result.fixed_params, prefix="fixed")
    tracker.log_params(result.best_params, prefix="best")
    tracker.log_metrics(
        {
            f"best_{metric}": result.best_value,
            "n_trials": result.n_trials(),
            "n_complete": result.n_trials("complete"),
            "n_pruned": result.n_trials("pruned"),
        }
    )
    for fold, score in enumerate(result.best_fold_scores):
        tracker.log_metrics({f"best_fold_{metric}": score}, step=fold)
    completed = result.trials.loc[result.trials["state"] == "complete"]
    for number, value in zip(completed["number"], completed["value"], strict=True):
        tracker.log_metrics({f"trial_{metric}": value}, step=int(number))
    tracker.log_text(result.trials.to_csv(index=False), "trials.csv")


def log_holdout_scores(
    tracker: Tracker, scores: Mapping[str, Mapping[str, float]]
) -> None:
    """Log holdout scores by subset as ``holdout_<subset>_<metric>``.

    Parameters
    ----------
    tracker : Tracker
        Tracker with an active run.
    scores : mapping
        Metrics by subset of the holdout, for example ``"all"`` and
        ``"uncensored"``.
    """
    tracker.log_metrics(
        {
            f"holdout_{subset}_{metric}": value
            for subset, values in scores.items()
            for metric, value in values.items()
        }
    )
