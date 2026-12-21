r"""Self-contained model bundle for serving pre-release forecasts.

A bundle holds everything needed to turn the description of a planned
release into a point forecast and a prediction interval:

- the fitted model: the configured point model inside the split conformal
  interval method ``intervals.bundle_method``
  (:func:`vgsales.models.intervals.conformal_interval`), wrapped with the
  target transform. The point model is fitted on the earlier release years of
  the fitting rows and calibrated on the latest ``intervals.calibration_years``;
  it is not refitted on the calibration years, which would make the
  calibration residuals in-sample;
- the interval method, the conformal quantile :math:`\hat q` and the level
  :math:`1 - \alpha`;
- feature metadata: the input columns, the categories seen during fitting
  and the range of release years;
- the release reference (normalised title, console and release date of every
  loaded release), from which the platform features of a request are
  computed exactly as for the training rows;
- the package version and the provenance of the fitting data, including
  the SHA-256 fingerprints of the extract and of the configuration, and the
  Python and library versions of the fit (:mod:`vgsales.provenance`).

For a request with point prediction :math:`\hat z` on the log scale, the
bundle returns :math:`\hat y = e^{\hat z} - 1` and the interval
:math:`[(1 + \hat y) e^{-h(x)} - 1, (1 + \hat y) e^{h(x)} - 1]` in millions of
units, with negative values clipped at zero. The half-width :math:`h(x)` on
the log scale depends on the method:

- ``conformal``: :math:`h(x) = \hat q`, the same for every request;
- ``mondrian``: :math:`h(x) = \hat q_g` for a request in category :math:`g`
  of ``intervals.mondrian_by`` with enough calibration rows, and the pooled
  :math:`\hat q` otherwise (:mod:`vgsales.models.mondrian`);
- ``normalized``: :math:`h(x) = \hat q \, \hat\sigma(x)`, with
  :math:`\hat\sigma` the floored prediction of the scale model and
  :math:`\hat q` the conformal quantile of the normalized scores
  (:mod:`vgsales.models.normalized`).

The coverage guarantee of the interval assumes that the request and the
calibration rows are exchangeable (within a category for ``mondrian``); for
releases after the fitting years it holds only to the extent that the sales
distribution does not drift.

Once the sales of a release year after the fitting years are observed, the
bundle can update the working level of its intervals with the adaptive
conformal rule of :mod:`vgsales.models.adaptive`
(:meth:`ModelBundle.update_level`). With :math:`\alpha_t` the level at which
the intervals of year :math:`t` were served and :math:`\mathrm{err}_t` the
share of its releases outside them, the next level is
:math:`\alpha_{t+1} = \alpha_t + \gamma (\alpha - \mathrm{err}_t)`, and the
quantiles :math:`\hat q` (and :math:`\hat q_g`) are recomputed at
:math:`\alpha_{t+1}` from the stored calibration scores. The point model and
the calibration rows are not changed. Each update is recorded in
:attr:`ModelBundle.level_history`, so the sequence of levels, and the bound
on the long-run miscoverage that it implies, can be audited.

A request row describes one release with the columns of
:data:`REQUEST_COLUMNS`. Text is normalised as in cleaning, so that
categories match the fitted encoders. The platform features of a request
count the other platforms of its title among the reference rows and the
other rows of the same request, so a batch can describe a multi-platform
launch.

Bundles are written with joblib, which unpickles arbitrary objects when
loading. :meth:`ModelBundle.save` therefore writes a manifest with the SHA-256
digest of the file next to it, signed when ``VGSALES_BUNDLE_KEY`` holds a key,
and :meth:`ModelBundle.load` checks the file against the manifest before it
unpickles it (:mod:`vgsales.serving.manifest`). Load bundles only from trusted
locations, and with the library versions recorded in the bundle; loading under
other versions raises a warning that lists them.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from numbers import Number
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor

from vgsales import __version__
from vgsales.config import BUNDLE_INTERVAL_METHODS, Config
from vgsales.data.cleaning import normalise_text
from vgsales.data.schema import CATEGORICAL, VALUE_RANGES
from vgsales.data.temporal import CENSORED, RELEASE_YEAR
from vgsales.features.prerelease import build_prerelease_features
from vgsales.models.adaptive import long_run_bound, update_level
from vgsales.models.conformal import SplitConformalRegressor
from vgsales.models.intervals import conformal_interval
from vgsales.models.mondrian import MondrianConformalRegressor
from vgsales.models.normalized import NormalizedConformalRegressor
from vgsales.models.quantile import predict_sales_interval
from vgsales.models.registry import make_model, missing_dependency
from vgsales.models.target import with_target_transform
from vgsales.provenance import ENVIRONMENT, environment, environment_differences
from vgsales.serving.manifest import verify_manifest, write_manifest

BUNDLE_FORMAT: Final = 1
REFERENCE_COLUMNS: Final = ("title", "console", "release_date")
REQUIRED_COLUMNS: Final = ("title", "console", "genre", "release_date")
REQUEST_COLUMNS: Final = (
    "title",
    "console",
    "genre",
    "publisher",
    "developer",
    "release_date",
    "critic_score",
)
PREDICTION_COLUMNS: Final = ("prediction", "lower", "upper")
HALF_WIDTH: Final = "half_width"
TEXT_COLUMNS: Final = ("title", *CATEGORICAL)


@dataclass(frozen=True)
class FeatureMetadata:
    """Input columns and observed categories of the fitting rows.

    Attributes
    ----------
    columns : tuple of str
        Columns of the feature frame the model was fitted on, in order,
        without the ``censored`` flag, which is read while fitting only and
        does not exist for a request.
    categories : mapping of str to tuple of str
        Sorted categories of each categorical column seen during fitting.
    release_years : tuple of int
        First and last release year of the fitting rows.
    n_rows : int
        Number of fitting rows.
    """

    columns: tuple[str, ...]
    categories: Mapping[str, tuple[str, ...]]
    release_years: tuple[int, int]
    n_rows: int

    @classmethod
    def from_frame(cls, X: pd.DataFrame) -> FeatureMetadata:
        """Describe the feature frame ``X`` of the fitting rows."""
        if RELEASE_YEAR not in X.columns or X.empty:
            raise ValueError(f"X must be a non-empty frame with '{RELEASE_YEAR}'")
        categories = {
            column: tuple(sorted(X[column].dropna().astype(str).unique()))
            for column in CATEGORICAL
            if column in X.columns
        }
        years = X[RELEASE_YEAR]
        return cls(
            columns=tuple(column for column in X.columns if column != CENSORED),
            categories=categories,
            release_years=(int(years.min()), int(years.max())),
            n_rows=len(X),
        )

    def check_columns(self, X: pd.DataFrame) -> None:
        """Raise ValueError if ``X`` lacks a column the model was fitted on."""
        missing = [column for column in self.columns if column not in X.columns]
        if missing:
            raise ValueError(f"feature frame is missing columns: {missing}")

    def unseen_mask(self, X: pd.DataFrame) -> pd.DataFrame:
        """Flag the cells of ``X`` that hold a category not seen during fitting.

        Returns
        -------
        pandas.DataFrame
            Boolean frame with the index of ``X`` and one column per
            categorical column present in ``X``.
        """
        flags = {
            column: X[column].notna() & ~X[column].astype(str).isin(seen)
            for column, seen in self.categories.items()
            if column in X.columns
        }
        return pd.DataFrame(flags, index=X.index)

    def unseen(self, X: pd.DataFrame) -> dict[str, list[str]]:
        """Return the categories of ``X`` that were not seen during fitting.

        Unseen categories are encoded like rare ones, so their predictions
        rest on the numeric features and the pooled category only.
        """
        out = {}
        for column, seen in self.categories.items():
            if column not in X.columns:
                continue
            values = set(X[column].dropna().astype(str)) - set(seen)
            if values:
                out[column] = sorted(values)
        return out

    def to_dict(self) -> dict[str, Any]:
        """Summarise the metadata as plain Python types."""
        return {
            "columns": list(self.columns),
            "n_categories": {k: len(v) for k, v in self.categories.items()},
            "release_years": list(self.release_years),
            "n_rows": self.n_rows,
        }


def _check_reference(reference: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(REFERENCE_COLUMNS) - set(reference.columns))
    if missing:
        raise ValueError(f"reference is missing columns: {missing}")
    if not pd.api.types.is_datetime64_any_dtype(reference["release_date"]):
        raise TypeError("reference.release_date must be a datetime column")
    kept = reference.loc[reference["release_date"].notna(), list(REFERENCE_COLUMNS)]
    return kept.reset_index(drop=True)


def _parse_dates(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Parse release dates one by one; return the dates and a time-zone flag.

    Element-wise parsing behaves the same under pandas 2 and 3 when a batch
    mixes formats or time zones. Numbers are not read as dates, since pandas
    would take them as nanoseconds since the epoch. Unparsable and zoned
    values become NaT.
    """
    parsed, zoned = [], []
    for value in values:
        try:
            stamp = pd.NaT if isinstance(value, Number) else pd.Timestamp(value)
        except (TypeError, ValueError):
            stamp = pd.NaT
        has_zone = stamp is not pd.NaT and stamp.tzinfo is not None
        zoned.append(has_zone)
        parsed.append(pd.NaT if has_zone else stamp)
    dates = pd.Series(pd.to_datetime(parsed), index=values.index)
    return dates, pd.Series(zoned, index=values.index, dtype=bool)


class InvalidRequest(ValueError):
    """Request rows that fail a check.

    Attributes
    ----------
    column : str
        Request column that failed.
    rows : list of int
        Positions of the failing rows.
    problem : str
        Description of the failure.
    """

    def __init__(self, column: str, rows: list[int], problem: str) -> None:
        self.column = column
        self.rows = list(rows)
        self.problem = problem
        super().__init__(f"{problem} in rows {self.rows}")


def _reject(mask: pd.Series, column: str, problem: str) -> None:
    if mask.any():
        rows = [int(i) for i in np.flatnonzero(mask.to_numpy())]
        raise InvalidRequest(column, rows, problem)


def prepare_requests(requests: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalise request rows.

    Parameters
    ----------
    requests : pandas.DataFrame
        One row per release with the columns of :data:`REQUEST_COLUMNS`.
        ``publisher``, ``developer`` and ``critic_score`` may be missing or
        absent; ``release_date`` holds dates or ISO date strings.

    Returns
    -------
    pandas.DataFrame
        The request columns with normalised text, a datetime
        ``release_date`` and a float ``critic_score``, with the index of
        ``requests``.

    Raises
    ------
    InvalidRequest
        If a required value is missing in a row, a release date cannot be
        parsed or carries a time zone, or a critic score is not a number in
        its valid range. The error names the column and the positions of the
        offending rows.
    ValueError
        If ``requests`` is empty or a required column is absent.
    """
    if not isinstance(requests, pd.DataFrame) or requests.empty:
        raise ValueError("requests must be a non-empty DataFrame")
    absent = [column for column in REQUIRED_COLUMNS if column not in requests.columns]
    if absent:
        raise ValueError(f"requests are missing columns: {absent}")
    frame = pd.DataFrame(index=requests.index)
    for column in TEXT_COLUMNS:
        if column in requests.columns:
            frame[column] = normalise_text(requests[column])
        else:
            frame[column] = pd.Series(np.nan, index=requests.index, dtype=object)
    raw_dates = requests["release_date"]
    frame["release_date"], zoned = _parse_dates(raw_dates)
    if "critic_score" in requests.columns:
        frame["critic_score"] = pd.to_numeric(requests["critic_score"], errors="coerce")
    else:
        frame["critic_score"] = np.nan
    frame["critic_score"] = frame["critic_score"].astype("float64")

    for column in REQUIRED_COLUMNS:
        empty = frame[column].isna()
        if column == "release_date":
            empty &= raw_dates.isna()
        _reject(empty, column, f"{column} is missing")
    no_zone = "release_date must be a calendar date without a time zone"
    _reject(zoned, "release_date", no_zone)
    invalid = frame["release_date"].isna()
    _reject(invalid, "release_date", "release_date is not a valid date")
    score = frame["critic_score"]
    if "critic_score" in requests.columns:
        given = requests["critic_score"].notna()
        _reject(score.isna() & given, "critic_score", "critic_score is not numeric")
    low, high = VALUE_RANGES["critic_score"]
    outside = score.notna() & ~score.between(low, high)
    _reject(outside, "critic_score", f"critic_score must lie in [{low:g}, {high:g}]")
    return frame.loc[:, list(REQUEST_COLUMNS)]


def _conformal_part(model: BaseEstimator) -> SplitConformalRegressor:
    inner = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    if not isinstance(inner, SplitConformalRegressor):
        raise TypeError("the bundle model must be a fitted SplitConformalRegressor")
    return inner


def _with_conformal_part(
    model: BaseEstimator, part: SplitConformalRegressor
) -> BaseEstimator:
    """Return ``model`` with its conformal part replaced, without changing it."""
    if not isinstance(model, TransformedTargetRegressor):
        return part
    wrapper = copy.copy(model)
    wrapper.regressor_ = part
    return wrapper


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class LevelUpdate:
    """One update of the working level of a bundle.

    Attributes
    ----------
    release_year : int
        Release year whose observed sales were scored.
    n : int
        Releases of that year scored.
    level : float
        Working level :math:`\\alpha_t` of the intervals that were scored.
    miscoverage : float
        Share :math:`\\mathrm{err}_t` of the releases outside their intervals.
    gamma : float
        Step size of the update.
    next_level : float
        Working level :math:`\\alpha_{t+1}` after the update.
    quantile : float
        Conformal quantile served at ``next_level`` (the pooled one for
        ``mondrian``).
    capped : bool
        True when a quantile at ``next_level`` was clipped to the calibration
        scores, because the level prescribes the whole real line or the
        empty set.
    created : str
        UTC time of the update in ISO format.
    """

    release_year: int
    n: int
    level: float
    miscoverage: float
    gamma: float
    next_level: float
    quantile: float
    capped: bool
    created: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        """Return the update as plain Python types."""
        return asdict(self)


@dataclass(frozen=True, eq=False)
class ModelBundle:
    """Fitted forecasting model with its interval calibration and metadata.

    Attributes
    ----------
    model : estimator
        Fitted model whose ``predict`` returns sales in millions of units:
        a :class:`SplitConformalRegressor` or one of its Mondrian and
        normalized subclasses, wrapped by
        :func:`vgsales.models.target.with_target_transform` unless the
        transform is the identity.
    model_name : str
        Registered name of the point model.
    transform : str
        Target transform the model was fitted with.
    alpha : float
        Nominal miscoverage of the interval.
    quantile : float
        Conformal quantile :math:`\\hat q` at the working level: the
        half-width on the modelling scale for ``conformal``, the pooled
        fallback half-width for ``mondrian``, and the quantile of the
        normalized scores, which multiplies the scale, for ``normalized``.
    calibration_years : tuple of int
        First and last release year of the calibration rows.
    n_train, n_calibration : int
        Rows used to fit the point model and to calibrate the interval.
    features : FeatureMetadata
        Description of the fitting rows.
    reference : pandas.DataFrame
        Release reference used to compute the platform features.
    version : str
        Package version that built the bundle.
    created : str
        UTC creation time in ISO format.
    metadata : dict
        Provenance, such as the data source and the dataset summary.
    interval_method : str
        Interval method, one of
        :data:`vgsales.config.BUNDLE_INTERVAL_METHODS`.
    scale_model : str or None
        Registered name of the scale model of the ``normalized`` method.
    working_level : float or None
        Working miscoverage of the intervals after the latest level update;
        None until the first update, when the intervals use ``alpha``.
    level_history : tuple of LevelUpdate
        Level updates in the order they were applied.
    """

    model: BaseEstimator
    model_name: str
    transform: str
    alpha: float
    quantile: float
    calibration_years: tuple[int, int]
    n_train: int
    n_calibration: int
    features: FeatureMetadata
    reference: pd.DataFrame
    version: str = __version__
    created: str = field(default_factory=_now)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Plain defaults stay class attributes, so bundles saved before these
    # fields existed load as split conformal bundles at the nominal level.
    interval_method: str = "conformal"
    scale_model: str | None = None
    working_level: float | None = None
    level_history: tuple[LevelUpdate, ...] = ()

    @property
    def level(self) -> float:
        """Working miscoverage at which the intervals are served."""
        return self.alpha if self.working_level is None else self.working_level

    def level_bound(self) -> float | None:
        """Bound on the mean miscoverage of the updated years.

        Returns
        -------
        float or None
            :func:`vgsales.models.adaptive.long_run_bound` for the updates so
            far, or None before the first update, when the step size changed
            between updates, or when it is zero (no bound).
        """
        gammas = {step.gamma for step in self.level_history}
        if len(gammas) != 1:
            return None
        gamma = gammas.pop()
        if gamma == 0.0:
            return None
        return long_run_bound(self.alpha, gamma, len(self.level_history))

    def update_level(self, X: pd.DataFrame, y: ArrayLike, gamma: float) -> ModelBundle:
        """Update the working level from the observed sales of a later year.

        The intervals of the releases in ``X`` are computed at the current
        working level and compared with their observed sales. The share
        outside them updates the level by the adaptive conformal rule, and the
        quantiles are recomputed at the new level from the stored calibration
        scores.

        Parameters
        ----------
        X : pandas.DataFrame
            Feature frame of the releases of one release year, after the
            fitting years and after the year of the latest update. Releases
            whose sales are still accumulating should be left out, since
            their observed sales understate the lifetime total.
        y : array-like of float
            Observed sales in millions of units.
        gamma : float
            Step size of the update, at least zero.

        Returns
        -------
        ModelBundle
            A new bundle with the updated level and the update appended to
            :attr:`level_history`; this bundle is not changed.

        Raises
        ------
        ValueError
            If ``X`` spans several release years or a year that is not after
            the fitting years and the latest update, or ``y`` does not hold
            one finite non-negative value per row.
        """
        self.features.check_columns(X)
        years = pd.unique(X[RELEASE_YEAR])
        if len(years) != 1:
            raise ValueError(
                "a level update takes the releases of one release year, got "
                f"{sorted(int(year) for year in years)}"
            )
        year = int(years[0])
        last = self.features.release_years[1]
        if self.level_history:
            last = max(last, self.level_history[-1].release_year)
        if year <= last:
            raise ValueError(
                f"release year {year} is not after the fitting years and the "
                f"latest level update (up to {last})"
            )
        sales = np.asarray(y, dtype=np.float64)
        if sales.shape != (len(X),) or not np.isfinite(sales).all():
            raise ValueError(f"y must hold {len(X)} finite values")
        if (sales < 0).any():
            raise ValueError("y must hold non-negative sales")
        predicted = self.predict_features(X)
        lower = predicted["lower"].to_numpy()
        upper = predicted["upper"].to_numpy()
        miscoverage = float(np.mean((sales < lower) | (sales > upper)))
        next_level = update_level(self.level, self.alpha, miscoverage, gamma)
        part = _conformal_part(self.model).at_level(next_level)
        step = LevelUpdate(
            release_year=year,
            n=len(X),
            level=self.level,
            miscoverage=miscoverage,
            gamma=float(gamma),
            next_level=next_level,
            quantile=float(part.quantile_),
            capped=bool(part.capped_),
        )
        return replace(
            self,
            model=_with_conformal_part(self.model, part),
            quantile=float(part.quantile_),
            working_level=next_level,
            level_history=(*self.level_history, step),
        )

    def build_features(self, requests: pd.DataFrame) -> pd.DataFrame:
        """Compute the pre-release feature frame of request rows.

        Parameters
        ----------
        requests : pandas.DataFrame
            Request rows, see :func:`prepare_requests`.

        Returns
        -------
        pandas.DataFrame
            Feature frame with the columns the model was fitted on and the
            index of ``requests``.
        """
        frame = prepare_requests(requests)
        own = frame.loc[:, list(REFERENCE_COLUMNS)].reset_index(drop=True)
        reference = pd.concat([self.reference, own], ignore_index=True)
        features = build_prerelease_features(frame, reference=reference)
        self.features.check_columns(features)
        return features.loc[:, list(self.features.columns)]

    def predict_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Point forecasts and interval bounds for a feature frame.

        Returns
        -------
        pandas.DataFrame
            Columns ``prediction``, ``lower`` and ``upper`` in millions of
            units, clipped at zero, with the index of ``X``.
        """
        self.features.check_columns(X)
        X = X.loc[:, list(self.features.columns)]
        prediction = np.asarray(self.model.predict(X), dtype=np.float64)
        lower, upper = predict_sales_interval(self.model, X)
        values = np.column_stack([prediction, lower, upper])
        return pd.DataFrame(
            np.maximum(values, 0.0), index=X.index, columns=list(PREDICTION_COLUMNS)
        )

    def predict(self, requests: pd.DataFrame) -> pd.DataFrame:
        """Point forecasts and intervals for request rows.

        Parameters
        ----------
        requests : pandas.DataFrame
            Request rows, see :func:`prepare_requests`.

        Returns
        -------
        pandas.DataFrame
            See :meth:`predict_features`.
        """
        return self.predict_features(self.build_features(requests))

    def interval_terms(self, X: pd.DataFrame) -> pd.DataFrame:
        """Calibration applied to the interval of each row of a feature frame.

        Parameters
        ----------
        X : pandas.DataFrame
            Feature frame, for example from :meth:`build_features`.

        Returns
        -------
        pandas.DataFrame
            Index of ``X`` and the column :data:`HALF_WIDTH`, the half-width
            :math:`h(x)` of the interval on the modelling scale. Mondrian
            bundles add ``category`` and ``pooled`` (True when the category
            has too few calibration rows and receives the pooled quantile);
            normalized bundles add ``scale``, the floored scale
            :math:`\\hat\\sigma(x)`.
        """
        self.features.check_columns(X)
        X = X.loc[:, list(self.features.columns)]
        fitted = _conformal_part(self.model)
        if isinstance(fitted, MondrianConformalRegressor):
            terms = {
                HALF_WIDTH: fitted.interval_quantiles(X),
                "category": fitted.categories(X),
                "pooled": ~fitted.calibrated(X),
            }
        elif isinstance(fitted, NormalizedConformalRegressor):
            scale = fitted.predict_scale(X)
            terms = {HALF_WIDTH: fitted.quantile_ * scale, "scale": scale}
        else:
            terms = {HALF_WIDTH: np.full(len(X), fitted.quantile_)}
        return pd.DataFrame(terms, index=X.index)

    def interval_details(self) -> dict[str, Any]:
        """Describe the calibration of the interval method as plain data.

        Returns
        -------
        dict
            Empty for ``conformal``. For ``mondrian``: the grouping columns,
            the minimum group size, the numbers of calibration categories and
            of categories with their own quantile, and the range of those
            quantiles. For ``normalized``: the scale model, the cross-fitting
            folds, the floor as a fraction and in log units, the link of the
            scale model and the mean absolute residual of the scale target.
        """
        fitted = _conformal_part(self.model)
        if isinstance(fitted, MondrianConformalRegressor):
            own = fitted.group_quantiles_
            return {
                "by": list(fitted.by),
                "min_group_size": int(fitted.min_group_size),
                "n_categories": len(fitted.group_sizes_),
                "n_calibrated": len(own),
                "quantile_min": float(own.min()) if len(own) else None,
                "quantile_max": float(own.max()) if len(own) else None,
            }
        if isinstance(fitted, NormalizedConformalRegressor):
            return {
                "scale_model": self.scale_model,
                "scale_folds": fitted.scale_folds,
                "scale_floor": float(fitted.scale_floor),
                "scale_floor_value": float(fitted.scale_floor_),
                "scale_link": fitted.scale_link,
                "mean_abs_residual": float(fitted.mean_abs_residual_),
            }
        return {}

    @property
    def fingerprints(self) -> dict[str, str | None]:
        """Digests of the extract and configuration, empty when not recorded."""
        return dict(self.metadata.get("fingerprints") or {})

    @property
    def environment(self) -> dict[str, Any]:
        """Python and library versions of the fit, empty when not recorded."""
        return dict(self.metadata.get(ENVIRONMENT) or {})

    def summary(self) -> dict[str, Any]:
        """Describe the bundle as plain Python types."""
        return {
            "model": self.model_name,
            "version": self.version,
            "created": self.created,
            "transform": self.transform,
            "interval_method": self.interval_method,
            "interval": self.interval_details(),
            "alpha": self.alpha,
            "nominal_coverage": 1.0 - self.alpha,
            "working_level": self.level,
            "level_history": [step.to_dict() for step in self.level_history],
            "level_bound": self.level_bound(),
            "quantile": self.quantile,
            "calibration_years": list(self.calibration_years),
            "n_train": self.n_train,
            "n_calibration": self.n_calibration,
            "features": self.features.to_dict(),
            "n_reference": len(self.reference),
            "fingerprints": self.fingerprints,
            "environment": self.environment,
        }

    def save(self, path: str | Path) -> Path:
        """Write the bundle with joblib and its manifest, and return its path.

        The manifest (:func:`vgsales.serving.manifest.write_manifest`) is
        signed when ``VGSALES_BUNDLE_KEY`` is set.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"format": BUNDLE_FORMAT, "bundle": self}, path)
        write_manifest(path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> ModelBundle:
        """Read a bundle written by :meth:`save`.

        The file is checked against its manifest before it is unpickled
        (:func:`vgsales.serving.manifest.verify_manifest`).

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist.
        vgsales.serving.manifest.ManifestError
            If the manifest is missing or the file does not match it.
        ValueError
            If the file does not hold a bundle of the current format.
        """
        verify_manifest(path)
        payload = joblib.load(path)
        if (
            not isinstance(payload, dict)
            or payload.get("format") != BUNDLE_FORMAT
            or not isinstance(payload.get("bundle"), cls)
        ):
            raise ValueError(f"{path} is not a model bundle of format {BUNDLE_FORMAT}")
        bundle = payload["bundle"]
        if bundle.version != __version__:
            warnings.warn(
                f"bundle built with vgsales {bundle.version}, loaded with "
                f"{__version__}",
                UserWarning,
                stacklevel=2,
            )
        changes = environment_differences(bundle.environment, environment())
        if bundle.environment and changes:
            warnings.warn(
                "bundle built under other library versions: " + "; ".join(changes),
                UserWarning,
                stacklevel=2,
            )
        return bundle


def fit_bundle(
    name: str,
    config: Config,
    X: pd.DataFrame,
    y: ArrayLike,
    reference: pd.DataFrame,
    *,
    params: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    method: str | None = None,
) -> ModelBundle:
    """Fit a model bundle on the given rows.

    Parameters
    ----------
    name : str
        Registered point model.
    config : Config
        Pipeline configuration; ``intervals`` sets the level, the
        calibration years and the settings of the interval method, and
        ``target.transform`` the modelling scale.
    X : pandas.DataFrame
        Pre-release feature frame of the fitting rows, with ``release_year``
        and ``title_key``.
    y : array-like of float
        Observed sales in millions of units.
    reference : pandas.DataFrame
        Release reference with ``title``, ``console`` and datetime
        ``release_date``, normalised as in cleaning, for example
        :attr:`vgsales.dataset.Dataset.reference`.
    params : mapping, optional
        Parameters of the point model that replace the configured ones, such
        as tuned parameters.
    metadata : mapping, optional
        Provenance stored with the bundle.
    method : str, optional
        Interval method from :data:`vgsales.config.BUNDLE_INTERVAL_METHODS`;
        defaults to ``intervals.bundle_method``.

    Returns
    -------
    ModelBundle
        The fitted bundle.

    Raises
    ------
    ValueError
        If ``method`` cannot be served.
    ImportError
        If the scale model of the ``normalized`` method is unavailable.
    """
    settings = config.intervals
    method = method or settings.bundle_method
    if method not in BUNDLE_INTERVAL_METHODS:
        raise ValueError(
            f"a bundle serves one of {BUNDLE_INTERVAL_METHODS}, got {method!r}"
        )
    scale_model = settings.scale_model if method == "normalized" else None
    if scale_model is not None and missing_dependency(scale_model, config):
        raise ImportError(
            f"scale model {scale_model!r} is unavailable: "
            f"{missing_dependency(scale_model, config)}"
        )
    point = make_model(name, config, **dict(params or {}))
    interval = conformal_interval(method, point, config)
    model = with_target_transform(interval, config.target.transform)
    model.fit(X, np.asarray(y, dtype=np.float64))
    fitted = _conformal_part(model)
    return ModelBundle(
        model=model,
        model_name=name,
        transform=config.target.transform,
        alpha=float(settings.alpha),
        quantile=float(fitted.quantile_),
        calibration_years=fitted.calibration_years_,
        n_train=fitted.n_train_,
        n_calibration=fitted.n_calibration_,
        features=FeatureMetadata.from_frame(X),
        reference=_check_reference(reference),
        metadata=dict(metadata or {}),
        interval_method=method,
        scale_model=scale_model,
    )
