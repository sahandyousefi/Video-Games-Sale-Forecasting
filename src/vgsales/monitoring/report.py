"""Drift of model inputs and predictions between a reference window and a batch.

The reference window is typically the fitting rows of a serving bundle and the
current batch a set of new requests or a later range of release years. Each
monitored input column and, when given, the predicted sales are compared with
the statistics of :mod:`vgsales.monitoring.drift`: the population stability
index for every column, the Kolmogorov-Smirnov test for numeric columns and
the chi-square test of homogeneity for categorical columns. Numeric columns
with at most ``n_bins`` distinct reference values (flags, quarters, counts)
are tested with the chi-square test on their values instead, because the
Kolmogorov-Smirnov test is conservative for discrete data. The p-values of
the input columns are adjusted for multiple testing with the procedure of
Holm (1979); the prediction is tested on its own.

A column is flagged when its index reaches a threshold (0.1 for a moderate
and 0.25 for a major shift by default) and its adjusted p-value is below
``alpha``. The second condition guards against small batches, whose index
is inflated by sampling error (the column ``psi_expected`` gives its size);
the first ignores differences that are significant only because the samples
are large. The release year is not monitored by default: it is the time
index of the split, so a later batch differs from the reference by
construction. Predictions are compared on their own scale; the index and the
Kolmogorov-Smirnov statistic are invariant under strictly monotone
transforms, so the log scale gives the same values.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from vgsales.data.schema import CATEGORICAL
from vgsales.evaluation.significance import holm_adjust
from vgsales.features.prerelease import NUMERIC_FEATURES
from vgsales.monitoring.drift import (
    MAX_CATEGORIES,
    MIN_EXPECTED,
    MISSING,
    N_BINS,
    OTHER,
    SMOOTHING,
    categorical_counts,
    categorical_psi,
    category_levels,
    chi_square_test,
    ks_test,
    numeric_psi,
)

PREDICTION: Final = "prediction"
STATUSES: Final = ("stable", "moderate", "major")
DRIFT_COLUMNS: Final = (
    "kind",
    "n_reference",
    "n_current",
    "missing_reference",
    "missing_current",
    "unseen_current",
    "median_reference",
    "median_current",
    "largest_change",
    "psi",
    "psi_expected",
    "bins",
    "test",
    "statistic",
    "dof",
    "effect",
    "p_value",
    "p_holm",
    "status",
)
_LEVEL_NAMES: Final = {OTHER: "other", MISSING: "missing"}


@dataclass(frozen=True)
class DriftSettings:
    """Parameters of the drift statistics and of the flagging rule.

    Attributes
    ----------
    n_bins : int
        Quantile bins of numeric columns before ties are merged.
    max_categories : int or None
        Reference categories kept for categorical columns; the others are
        pooled.
    smoothing : float
        Pseudo-count added to each bin of the population stability index.
    min_expected : float
        Smallest expected count of a category in the chi-square test.
    alpha : float
        Level of the Holm-adjusted tests.
    moderate, major : float
        Index thresholds of a moderate and of a major shift.
    """

    n_bins: int = N_BINS
    max_categories: int | None = MAX_CATEGORIES
    smoothing: float = SMOOTHING
    min_expected: float = MIN_EXPECTED
    alpha: float = 0.05
    moderate: float = 0.1
    major: float = 0.25

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        if not 0.0 < self.moderate <= self.major:
            raise ValueError("thresholds must satisfy 0 < moderate <= major")

    def status(self, psi: float, p_value: float) -> str:
        """Classify a column from its index and adjusted p-value."""
        if not p_value < self.alpha:
            return "stable"
        if psi >= self.major:
            return "major"
        return "moderate" if psi >= self.moderate else "stable"


def _missing_share(values: pd.Series) -> float:
    return float(values.isna().mean())


def _as_float(values: pd.Series) -> pd.Series:
    numbers = pd.to_numeric(values).to_numpy(dtype=float, na_value=np.nan)
    return pd.Series(numbers)


def _numeric_test(
    reference: pd.Series, current: pd.Series, settings: DriftSettings
) -> dict[str, Any]:
    if reference.nunique() > settings.n_bins:
        ks = ks_test(reference, current)
        return {
            "test": "ks",
            "statistic": ks.statistic,
            "effect": ks.statistic,
            "p_value": ks.p_value,
        }
    # Float values keep the categories of integer and float frames equal.
    chi2 = chi_square_test(reference, current, None, settings.min_expected)
    return {
        "test": "chi2",
        "statistic": chi2.statistic,
        "dof": chi2.dof,
        "effect": chi2.cramers_v,
        "p_value": chi2.p_value,
    }


def _numeric_row(
    reference: pd.Series, current: pd.Series, settings: DriftSettings
) -> dict[str, Any]:
    reference, current = _as_float(reference), _as_float(current)
    psi = numeric_psi(reference, current, settings.n_bins, settings.smoothing)
    return {
        "median_reference": float(reference.median()),
        "median_current": float(current.median()),
        "psi": psi.value,
        "psi_expected": psi.expected,
        "bins": psi.n_bins,
        **_numeric_test(reference, current, settings),
    }


def largest_change(
    reference: pd.Series, current: pd.Series, max_categories: int | None
) -> str:
    """Describe the category whose share changed most, as ``name: q to p``."""
    levels = category_levels(reference, max_categories)
    q = categorical_counts(reference, levels) / len(reference)
    p = categorical_counts(current, levels) / len(current)
    names = [*levels, OTHER, MISSING]
    i = int(np.argmax(np.abs(p - q)))
    name = _LEVEL_NAMES.get(names[i], names[i])
    return f"{name}: {q[i]:.3f} to {p[i]:.3f}"


def unseen_share(reference: pd.Series, current: pd.Series) -> float:
    """Share of observed current values whose category is absent from the reference."""
    observed = current.dropna().astype(str)
    if observed.empty:
        return float("nan")
    seen = set(reference.dropna().astype(str))
    return float((~observed.isin(seen)).mean())


def _categorical_row(
    reference: pd.Series, current: pd.Series, settings: DriftSettings
) -> dict[str, Any]:
    psi = categorical_psi(
        reference, current, settings.max_categories, settings.smoothing
    )
    chi2 = chi_square_test(
        reference, current, settings.max_categories, settings.min_expected
    )
    return {
        "unseen_current": unseen_share(reference, current),
        "largest_change": largest_change(reference, current, settings.max_categories),
        "psi": psi.value,
        "psi_expected": psi.expected,
        "bins": psi.n_bins,
        "test": "chi2",
        "statistic": chi2.statistic,
        "dof": chi2.dof,
        "effect": chi2.cramers_v,
        "p_value": chi2.p_value,
    }


def column_drift(
    reference: ArrayLike,
    current: ArrayLike,
    kind: str,
    settings: DriftSettings | None = None,
) -> dict[str, Any]:
    """Drift statistics of one column.

    Parameters
    ----------
    reference, current : array-like
        Values of the column in the reference window and the current batch.
    kind : {"numeric", "categorical", "prediction"}
        Predictions are treated as a numeric column.
    settings : DriftSettings, optional
        Statistic parameters; the defaults when omitted.

    Returns
    -------
    dict
        Values of :data:`DRIFT_COLUMNS` except ``p_holm`` and ``status``;
        statistics that do not apply to the kind are NaN.
    """
    settings = settings or DriftSettings()
    reference, current = pd.Series(reference), pd.Series(current)
    if kind in ("numeric", PREDICTION):
        stats = _numeric_row(reference, current, settings)
    elif kind == "categorical":
        stats = _categorical_row(reference, current, settings)
    else:
        raise ValueError(f"unknown column kind '{kind}'")
    row = {column: np.nan for column in DRIFT_COLUMNS}
    row.update(
        kind=kind,
        n_reference=len(reference),
        n_current=len(current),
        missing_reference=_missing_share(reference),
        missing_current=_missing_share(current),
        largest_change="",
    )
    row.update(stats)
    del row["p_holm"], row["status"]
    return row


@dataclass(frozen=True)
class DriftReport:
    """Drift of the monitored columns and the predictions.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per monitored column, then a ``prediction`` row when
        predictions were compared, with the columns of :data:`DRIFT_COLUMNS`.
    reference, current : str
        Descriptions of the reference window and the current batch.
    settings : DriftSettings
        Parameters of the statistics and of the flagging rule.
    """

    table: pd.DataFrame
    reference: str
    current: str
    settings: DriftSettings

    @property
    def n_reference(self) -> int:
        """Rows of the reference window."""
        return int(self.table["n_reference"].iloc[0])

    @property
    def n_current(self) -> int:
        """Rows of the current batch."""
        return int(self.table["n_current"].iloc[0])

    def flagged(self) -> pd.DataFrame:
        """Rows with a moderate or major shift, largest index first."""
        rows = self.table.loc[self.table["status"] != "stable"]
        return rows.sort_values("psi", ascending=False)

    def summary(self) -> dict[str, Any]:
        """Counts by status and the flagged columns, as plain Python types."""
        inputs = self.table.loc[self.table["kind"] != PREDICTION]
        flagged = self.flagged()
        prediction = None
        if PREDICTION in self.table.index:
            prediction = str(self.table.loc[PREDICTION, "status"])
        return {
            "reference": self.reference,
            "current": self.current,
            "n_reference": self.n_reference,
            "n_current": self.n_current,
            "n_columns": len(inputs),
            "status_counts": {
                status: int((inputs["status"] == status).sum()) for status in STATUSES
            },
            "flagged": [str(name) for name in flagged.index if name != PREDICTION],
            "prediction": prediction,
            "settings": asdict(self.settings),
        }


def _check_columns(frame: pd.DataFrame, columns: Sequence[str], name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} frame is missing columns: {missing}")


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    numeric: Sequence[str] = NUMERIC_FEATURES,
    categorical: Sequence[str] = CATEGORICAL,
    reference_predictions: ArrayLike | None = None,
    current_predictions: ArrayLike | None = None,
    settings: DriftSettings | None = None,
    reference_label: str = "reference",
    current_label: str = "current",
) -> DriftReport:
    """Compare the inputs and predictions of a batch with a reference window.

    Parameters
    ----------
    reference, current : pandas.DataFrame
        Feature frames of the reference window and the current batch.
    numeric, categorical : sequence of str
        Monitored columns of each kind. The defaults are the pre-release
        numeric features and the categorical columns, without the release
        year.
    reference_predictions, current_predictions : array-like, optional
        Predicted sales of the rows of each frame. Prediction drift is
        reported when both are given.
    settings : DriftSettings, optional
        Statistic parameters and flagging rule.
    reference_label, current_label : str
        Descriptions used in the report.

    Returns
    -------
    DriftReport
        The drift table with Holm-adjusted p-values and a status per row.
    """
    settings = settings or DriftSettings()
    if reference.empty or current.empty:
        raise ValueError("the reference and current frames need at least one row")
    for frame, name in ((reference, "reference"), (current, "current")):
        _check_columns(frame, [*numeric, *categorical], name)
    if (reference_predictions is None) != (current_predictions is None):
        raise ValueError("give predictions for both frames or for neither")

    rows = {}
    for kind, columns in (("numeric", numeric), ("categorical", categorical)):
        for column in columns:
            rows[column] = column_drift(
                reference[column], current[column], kind, settings
            )
    adjusted = holm_adjust([row["p_value"] for row in rows.values()])
    for row, p_holm in zip(rows.values(), adjusted, strict=True):
        row["p_holm"] = float(p_holm)

    if reference_predictions is not None:
        ref_pred = np.asarray(reference_predictions, dtype=float)
        cur_pred = np.asarray(current_predictions, dtype=float)
        if ref_pred.shape != (len(reference),) or cur_pred.shape != (len(current),):
            raise ValueError("predictions must align with the rows of their frame")
        row = column_drift(ref_pred, cur_pred, PREDICTION, settings)
        rows[PREDICTION] = {**row, "p_holm": row["p_value"]}

    if not rows:
        raise ValueError("no columns to monitor")
    table = pd.DataFrame.from_dict(rows, orient="index")
    table["status"] = [
        settings.status(float(psi), float(p))
        for psi, p in zip(table["psi"], table["p_holm"], strict=True)
    ]
    table = table.loc[:, list(DRIFT_COLUMNS)]
    table.index.name = "column"
    return DriftReport(table, reference_label, current_label, settings)
