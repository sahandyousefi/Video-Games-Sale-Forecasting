import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from vgsales.monitoring.classifier import (
    ClassifierTestResult,
    classifier_two_sample_test,
    encode_samples,
)
from vgsales.monitoring.report import drift_report

GENRES = ("Action", "Sports")
GENERATIONS = ("gen7", "gen8")


def _fast() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=20, max_leaf_nodes=7, early_stopping=False, random_state=0
    )


def _frame(n: int, coupled: bool, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    genre = rng.integers(0, 2, n)
    generation = genre if coupled else rng.integers(0, 2, n)
    return pd.DataFrame(
        {
            "genre": np.asarray(GENRES)[genre],
            "generation": np.asarray(GENERATIONS)[generation],
            "score": rng.normal(size=n),
        }
    )


def _test(reference, current, **kwargs) -> ClassifierTestResult:
    params = {
        "numeric": ["score"],
        "categorical": ["genre", "generation"],
        "classifier": _fast(),
        "n_permutations": 19,
    }
    return classifier_two_sample_test(reference, current, **{**params, **kwargs})


def test_same_distribution_is_not_rejected() -> None:
    result = _test(_frame(300, False, 1), _frame(300, False, 2))
    assert abs(result.auc - 0.5) < 0.08
    assert result.p_value > 0.05
    assert result.n_permutations == 19
    assert result.null_auc.shape == (19,)
    assert result.current_scores.shape == (300,)


def test_joint_shift_with_stable_margins_is_detected() -> None:
    reference, current = _frame(400, False, 3), _frame(400, True, 4)
    univariate = drift_report(
        reference, current, numeric=["score"], categorical=["genre", "generation"]
    )
    assert (univariate.table["status"] == "stable").all()
    result = _test(reference, current)
    # The best attainable AUC is 0.75: coupled pairs make up half the reference.
    assert result.auc > 0.65
    assert result.p_value == pytest.approx(1 / 20)
    assert set(result.importance.index[:2]) == {"genre", "generation"}
    assert result.importance["score"] < result.importance["genre"]


def test_p_value_counts_ties_and_handles_no_permutations() -> None:
    result = ClassifierTestResult(
        auc=0.6,
        null_auc=np.array([0.5, 0.6, 0.7, 0.55]),
        importance=pd.Series(dtype=float),
        current_scores=np.empty(0),
        n_reference=10,
        n_current=10,
        n_splits=2,
    )
    assert result.p_value == pytest.approx(3 / 5)
    assert result.summary()["null_auc_q95"] == pytest.approx(0.685)
    empty = _test(_frame(50, False, 5), _frame(50, True, 6), n_permutations=0)
    assert np.isnan(empty.p_value)
    assert np.isnan(empty.summary()["null_auc_mean"])


def test_results_repeat_under_a_seed() -> None:
    reference, current = _frame(200, False, 7), _frame(200, True, 8)
    first, second = _test(reference, current), _test(reference, current)
    np.testing.assert_array_equal(first.null_auc, second.null_auc)
    assert first.auc == second.auc
    pd.testing.assert_series_equal(first.importance, second.importance)


def test_classifier_without_categorical_support() -> None:
    reference, current = _frame(200, False, 9), _frame(200, False, 10)
    current["score"] += 1.5
    result = _test(
        reference, current, classifier=LogisticRegression(), n_permutations=9
    )
    assert result.auc > 0.8
    assert result.importance.index[0] == "score"


def test_encoding_pools_rare_levels_and_keeps_missing() -> None:
    reference = pd.DataFrame(
        {"genre": ["a", "a", "b", "c", None], "x": [1, 2, 3, 4, 5]}
    )
    current = pd.DataFrame({"genre": ["a", "d", None], "x": [1.0, None, 3.0]})
    X, labels, mask = encode_samples(reference, current, ["x"], ["genre"], 2)
    np.testing.assert_array_equal(labels, [0, 0, 0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(mask, [False, True])
    np.testing.assert_array_equal(X[:, 1], [0, 0, 1, 2, np.nan, 0, 2, np.nan])
    assert np.isnan(X[6, 0])


def test_invalid_inputs_are_rejected() -> None:
    reference, current = _frame(20, False, 11), _frame(4, False, 12)
    with pytest.raises(ValueError, match="at least n_splits"):
        _test(reference, current)
    with pytest.raises(ValueError, match="missing columns"):
        _test(reference, _frame(20, False, 13).drop(columns="genre"))
    with pytest.raises(ValueError, match="n_splits"):
        _test(reference, reference, n_splits=1)
    with pytest.raises(ValueError, match="n_permutations"):
        _test(reference, reference, n_permutations=-1)
    with pytest.raises(ValueError, match="at least one input"):
        _test(reference, reference, numeric=[], categorical=[])
