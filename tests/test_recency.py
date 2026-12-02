import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from vgsales.config import load_config
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import prepare_dataset
from vgsales.evaluation.cv import cross_validate
from vgsales.evaluation.recency import (
    UNWEIGHTED,
    candidate_half_lives,
    fold_effective_share,
    select_half_life,
)
from vgsales.evaluation.reports import (
    RECENCY_JSON,
    RECENCY_MARKDOWN,
    SYNTHETIC,
    write_recency_report,
)
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.registry import make_model


class Constant(RegressorMixin, BaseEstimator):
    """Predicts zero on the modelling scale and ignores its weights."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight=None) -> "Constant":
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(X))


@pytest.fixture(scope="module")
def development() -> tuple[pd.DataFrame, np.ndarray, ExpandingWindowSplit]:
    config = load_config()
    raw = make_synthetic(SyntheticSpec(n_titles=1200), seed=config.seed)
    X, y = prepare_dataset(raw, config).development()
    cv = ExpandingWindowSplit(n_splits=3, min_train_years=8, group_column=GROUP_COLUMN)
    return X, y, cv


def test_candidates_start_with_equal_weights() -> None:
    assert candidate_half_lives([8, 2, 2.0, math.inf]) == [UNWEIGHTED, 2.0, 8.0]
    with pytest.raises(ValueError, match="at least one"):
        candidate_half_lives([])
    with pytest.raises(ValueError, match="positive"):
        candidate_half_lives([4, -1])


def test_selection_scores_every_candidate_on_shared_folds(development) -> None:
    X, y, cv = development
    ridge = make_model("ridge", load_config())
    selection = select_half_life(ridge, X, y, cv, [2, 8])
    assert list(selection.results) == [UNWEIGHTED, 2.0, 8.0]
    unweighted = cross_validate(ridge, X, y, cv)
    np.testing.assert_allclose(
        selection.results[UNWEIGHTED].predictions["y_pred"],
        unweighted.predictions["y_pred"],
    )
    table = selection.table
    assert table.index.name == "half_life"
    assert list(table.columns) == [
        "rmsle_mean",
        "rmsle_std",
        "rmsle_pooled",
        "n_better",
        "n_folds",
        "ess_share",
    ]
    assert table.loc[UNWEIGHTED, "ess_share"] == pytest.approx(1.0)
    assert table.loc[UNWEIGHTED, "n_better"] == 0
    assert table.loc[2.0, "ess_share"] < table.loc[8.0, "ess_share"] < 1.0
    assert (table["n_folds"] == 3).all()
    assert selection.best == table["rmsle_mean"].idxmin()
    assert selection.best_half_life in (None, 2.0, 8.0)


def test_weighted_candidates_change_the_forecasts(development) -> None:
    X, y, cv = development
    selection = select_half_life(make_model("ridge", load_config()), X, y, cv, [1])
    first = selection.results[UNWEIGHTED].predictions["y_pred"].to_numpy()
    second = selection.results[1.0].predictions["y_pred"].to_numpy()
    assert not np.allclose(first, second)
    per_fold = selection.results[1.0].per_fold["rmsle"].to_numpy()
    reference = selection.results[UNWEIGHTED].per_fold["rmsle"].to_numpy()
    assert selection.table.loc[1.0, "n_better"] == int(np.sum(per_fold < reference))


def test_ties_keep_equal_weights(development) -> None:
    X, y, cv = development
    selection = select_half_life(Constant(), X, y, cv, [2, 4])
    assert selection.best == UNWEIGHTED
    assert selection.best_half_life is None


def test_greater_is_better_metrics_are_maximised(development) -> None:
    X, y, cv = development
    ridge = make_model("ridge", load_config())
    selection = select_half_life(ridge, X, y, cv, [1, 6], metric="r2_log")
    assert selection.best == selection.table["r2_log_mean"].idxmax()


def test_effective_share_uses_the_training_years_of_each_fold(development) -> None:
    X, _, cv = development
    folds = cv.folds(X)
    shares = fold_effective_share(X, folds, 3.0)
    assert shares.shape == (len(folds),)
    assert ((shares > 0) & (shares < 1)).all()
    np.testing.assert_allclose(fold_effective_share(X, folds, None), 1.0)


def test_invalid_selections_are_rejected(development) -> None:
    X, y, cv = development
    config = load_config()
    with pytest.raises(ValueError, match="must be one of the computed"):
        select_half_life(make_model("ridge", config), X, y, cv, [2], metrics=("mae",))
    with pytest.raises(TypeError, match="does not accept sample weights"):
        select_half_life(make_model("group_median", config), X, y, cv, [2])
    with pytest.raises(ValueError, match="release_year"):
        select_half_life(Constant(), X.drop(columns="release_year"), y, cv, [2])


def test_recency_report(development, tmp_path: Path) -> None:
    X, y, cv = development
    config = load_config()
    selections = {
        "ridge": select_half_life(make_model("ridge", config), X, y, cv, [1, 6]),
        "constant": select_half_life(Constant(), X, y, cv, [4]),
    }
    metadata = {"source": SYNTHETIC, "version": "0.0.0", "config": config.to_dict()}
    json_path, md_path = write_recency_report(selections, tmp_path, metadata)
    assert (json_path.name, md_path.name) == (RECENCY_JSON, RECENCY_MARKDOWN)
    record = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(record["folds"]) == 3
    constant = record["models"]["constant"]
    assert constant["selected_half_life"] is None
    assert [row["half_life"] for row in constant["candidates"]] == [None, 4.0]
    ridge = record["models"]["ridge"]
    assert ridge["selected_half_life"] == selections["ridge"].best_half_life
    assert set(ridge["per_fold"]) == {"equal weights", "1 years", "6 years"}
    text = md_path.read_text(encoding="utf-8")
    assert text.startswith("# Recency weights")
    assert "The data are synthetic" in text
    assert "## ridge" in text and "## constant" in text
    assert "| equal weights |" in text
    assert "Selected: equal weights (no change to the configuration)." in text
    assert "optimistically biased" in text
    with pytest.raises(ValueError, match="must not be empty"):
        write_recency_report({}, tmp_path)
