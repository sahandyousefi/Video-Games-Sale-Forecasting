r"""Classifier two-sample test of the joint distribution of the inputs.

The statistics of :mod:`vgsales.monitoring.drift` compare one column at a time.
A change in the joint distribution of the inputs, such as a genre that moves
to a new console generation while the shares of genres and generations stay
the same, leaves every margin unchanged and is not detected by them. Lopez-Paz
and Oquab (2017) test the equality of two multivariate distributions with a
classifier: if a classifier trained to tell the samples apart does better than
chance on rows it was not trained on, the distributions differ.

The rows of the reference window receive the label :math:`L = 0` and the rows
of the current batch :math:`L = 1`. A gradient boosting classifier is
cross-fitted over :math:`K` folds stratified by the label, and every row
receives the score :math:`\hat p(x)` of the model that did not see it. The
statistic is the area under the ROC curve of these out-of-fold scores,

.. math::

    \mathrm{AUC} = P\bigl(\hat p(X_1) > \hat p(X_0)\bigr)
    + \tfrac{1}{2} P\bigl(\hat p(X_1) = \hat p(X_0)\bigr),

estimated over all pairs of a current row :math:`X_1` and a reference row
:math:`X_0`. It is 1/2 when the classifier cannot separate the samples and does
not depend on their relative sizes. Under the hypothesis that both samples come
from one distribution the rows are exchangeable, so the labels can be permuted.
The whole procedure, folds and fits included, is repeated for :math:`B` random
permutations of the labels, and

.. math::

    p = \frac{1 + \#\{b : \mathrm{AUC}^{*}_b \ge \mathrm{AUC}\}}{1 + B}

is a valid p-value in finite samples. The test costs :math:`K (B + 1)` fits.

The inputs that carry the separation are found by permuting one input at a
time among the out-of-fold rows of every fold and scoring the fold models
again: the decrease of the pooled AUC measures how much the classifier relies
on that input, given the others. Correlated inputs can stand in for each
other, so a small decrease does not show that an input is unchanged.

Categorical inputs keep their ``max_categories`` most frequent reference
levels, pool the others into one level and keep missing values as missing, as
the population stability index of :mod:`vgsales.monitoring.drift` does.
Numeric inputs enter unchanged, with missing values handled by the classifier.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from vgsales.data.schema import CATEGORICAL
from vgsales.features.prerelease import NUMERIC_FEATURES
from vgsales.monitoring.drift import MAX_CATEGORIES, category_levels

__all__ = [
    "ClassifierTestResult",
    "classifier_two_sample_test",
    "default_classifier",
    "encode_samples",
]

N_SPLITS: Final = 5
N_PERMUTATIONS: Final = 99


def default_classifier(random_state: int | None = 0) -> BaseEstimator:
    """Gradient boosting classifier with shallow trees and no early stopping."""
    return HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.1,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        early_stopping=False,
        random_state=random_state,
    )


def _codes(values: pd.Series, levels: list[str]) -> np.ndarray:
    # Kept levels map to 0..k-1, pooled levels to k and missing values to NaN.
    codes = np.full(len(values), float(len(levels)))
    observed = values.notna().to_numpy()
    position = {level: float(i) for i, level in enumerate(levels)}
    mapped = values[observed].astype(str).map(position)
    codes[observed] = mapped.fillna(float(len(levels))).to_numpy()
    codes[~observed] = np.nan
    return codes


def encode_samples(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric: Sequence[str],
    categorical: Sequence[str],
    max_categories: int | None = MAX_CATEGORIES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack both samples into one model matrix with their labels.

    Parameters
    ----------
    reference, current : pandas.DataFrame
        Rows of the reference window and of the current batch.
    numeric, categorical : sequence of str
        Columns of each kind.
    max_categories : int or None
        Reference levels kept for each categorical column; None keeps all.

    Returns
    -------
    X : numpy.ndarray
        Numeric columns, then the codes of the categorical columns, reference
        rows first.
    labels : numpy.ndarray
        0 for reference rows and 1 for current rows.
    categorical_mask : numpy.ndarray
        True for the columns of ``X`` that hold category codes.

    Raises
    ------
    ValueError
        If a column is missing from either frame, or a categorical column has
        more levels than the classifier can split on.
    """
    columns = [*numeric, *categorical]
    for frame, name in ((reference, "reference"), (current, "current")):
        missing = [column for column in columns if column not in frame.columns]
        if missing:
            raise ValueError(f"{name} frame is missing columns: {missing}")
    blocks = [
        np.concatenate(
            [
                pd.to_numeric(reference[column], errors="coerce").to_numpy(float),
                pd.to_numeric(current[column], errors="coerce").to_numpy(float),
            ]
        )
        for column in numeric
    ]
    for column in categorical:
        levels = category_levels(reference[column], max_categories)
        if len(levels) >= 254:
            raise ValueError(
                f"{column} has {len(levels)} reference levels; set max_categories "
                "below 254"
            )
        blocks.append(
            np.concatenate(
                [_codes(reference[column], levels), _codes(current[column], levels)]
            )
        )
    n = len(reference) + len(current)
    X = np.column_stack(blocks) if blocks else np.empty((n, 0))
    labels = np.concatenate(
        [np.zeros(len(reference), dtype=int), np.ones(len(current), dtype=int)]
    )
    mask = np.array([False] * len(numeric) + [True] * len(categorical))
    return X, labels, mask


def _with_mask(classifier: BaseEstimator, mask: np.ndarray) -> BaseEstimator:
    model = clone(classifier)
    if "categorical_features" in model.get_params():
        model.set_params(categorical_features=mask if mask.any() else None)
    return model


def _cross_fit(
    classifier: BaseEstimator,
    X: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
    n_splits: int,
    random_state: int | None,
) -> tuple[np.ndarray, list[tuple[BaseEstimator, np.ndarray]]]:
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=random_state)
    scores = np.empty(len(labels))
    fitted = []
    for train, test in folds.split(X, labels):
        model = _with_mask(classifier, mask).fit(X[train], labels[train])
        scores[test] = model.predict_proba(X[test])[:, 1]
        fitted.append((model, test))
    return scores, fitted


def _input_importance(
    fitted: list[tuple[BaseEstimator, np.ndarray]],
    X: np.ndarray,
    labels: np.ndarray,
    auc: float,
    names: Sequence[str],
    rng: np.random.Generator,
) -> pd.Series:
    drops = {}
    for j, name in enumerate(names):
        scores = np.empty(len(labels))
        for model, test in fitted:
            permuted = X[test].copy()
            permuted[:, j] = permuted[rng.permutation(len(test)), j]
            scores[test] = model.predict_proba(permuted)[:, 1]
        drops[name] = auc - float(roc_auc_score(labels, scores))
    series = pd.Series(drops, name="auc_drop", dtype=float)
    series.index.name = "column"
    return series.sort_values(ascending=False, kind="stable")


@dataclass(frozen=True)
class ClassifierTestResult:
    """Outcome of the classifier two-sample test.

    Attributes
    ----------
    auc : float
        Cross-fitted AUC of the classifier that separates the samples.
    null_auc : numpy.ndarray
        AUC under each permutation of the labels.
    importance : pandas.Series
        Decrease of the AUC when each input is permuted, largest first.
    current_scores : numpy.ndarray
        Out-of-fold score of each current row, the estimated probability that
        it belongs to the current batch rather than the reference window.
    n_reference, n_current : int
        Rows of each sample.
    n_splits : int
        Folds of the cross-fitting.
    """

    auc: float
    null_auc: np.ndarray
    importance: pd.Series
    current_scores: np.ndarray
    n_reference: int
    n_current: int
    n_splits: int

    @property
    def n_permutations(self) -> int:
        """Number of label permutations."""
        return int(self.null_auc.size)

    @property
    def p_value(self) -> float:
        """Permutation p-value of the AUC, NaN without permutations."""
        if self.null_auc.size == 0:
            return float("nan")
        exceed = int(np.count_nonzero(self.null_auc >= self.auc))
        return (1 + exceed) / (1 + self.null_auc.size)

    def summary(self) -> dict[str, Any]:
        """AUC, p-value, sizes and quantiles of the permutation distribution."""
        null = self.null_auc
        return {
            "auc": self.auc,
            "p_value": self.p_value,
            "null_auc_mean": float(null.mean()) if null.size else float("nan"),
            "null_auc_q95": float(np.quantile(null, 0.95))
            if null.size
            else float("nan"),
            "n_reference": self.n_reference,
            "n_current": self.n_current,
            "n_splits": self.n_splits,
            "n_permutations": self.n_permutations,
        }


def classifier_two_sample_test(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    numeric: Sequence[str] = NUMERIC_FEATURES,
    categorical: Sequence[str] = CATEGORICAL,
    classifier: BaseEstimator | None = None,
    n_splits: int = N_SPLITS,
    n_permutations: int = N_PERMUTATIONS,
    max_categories: int | None = MAX_CATEGORIES,
    random_state: int | None = 0,
) -> ClassifierTestResult:
    """Test whether the inputs of a batch and a reference window differ jointly.

    Parameters
    ----------
    reference, current : pandas.DataFrame
        Feature frames of the reference window and the current batch.
    numeric, categorical : sequence of str
        Inputs of each kind. The defaults are those of the drift report, which
        leave out the release year.
    classifier : estimator, optional
        Unfitted probabilistic classifier. Defaults to
        :func:`default_classifier`, which splits natively on the categorical
        codes.
    n_splits : int, default 5
        Folds of the cross-fitting, stratified by sample.
    n_permutations : int, default 99
        Label permutations of the p-value; 0 skips the test and returns the
        AUC only.
    max_categories : int or None, default 20
        Reference levels kept for each categorical input.
    random_state : int or None, default 0
        Seed of the folds, the permutations and the default classifier.

    Returns
    -------
    ClassifierTestResult
        AUC, permutation distribution, input importance and the scores of the
        current rows.

    Raises
    ------
    ValueError
        If no input is given, a parameter is out of range, or a sample has
        fewer rows than ``n_splits``.
    """
    if not [*numeric, *categorical]:
        raise ValueError("at least one input column is needed")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if n_permutations < 0:
        raise ValueError("n_permutations must not be negative")
    if min(len(reference), len(current)) < n_splits:
        raise ValueError(f"each sample needs at least n_splits={n_splits} rows")
    X, labels, mask = encode_samples(
        reference, current, numeric, categorical, max_categories
    )
    classifier = default_classifier(random_state) if classifier is None else classifier
    scores, fitted = _cross_fit(classifier, X, labels, mask, n_splits, random_state)
    auc = float(roc_auc_score(labels, scores))
    rng = np.random.default_rng(random_state)
    null = np.empty(n_permutations)
    for b in range(n_permutations):
        permuted = rng.permutation(labels)
        null_scores, _ = _cross_fit(
            classifier, X, permuted, mask, n_splits, random_state
        )
        null[b] = roc_auc_score(permuted, null_scores)
    importance = _input_importance(
        fitted, X, labels, auc, [*numeric, *categorical], rng
    )
    return ClassifierTestResult(
        auc=auc,
        null_auc=null,
        importance=importance,
        current_scores=scores[labels == 1],
        n_reference=len(reference),
        n_current=len(current),
        n_splits=n_splits,
    )
