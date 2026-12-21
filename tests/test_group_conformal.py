import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.conformal import SplitConformalRegressor, conformal_quantile
from vgsales.models.group_conformal import (
    DIAGNOSTICS,
    FORECAST_GROUP,
    GroupConformalRegressor,
    group_quantile,
)
from vgsales.models.mondrian import MondrianConformalRegressor


class OnX(RegressorMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnX":
        self.model_ = LinearRegression().fit(X[["x"]], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[["x"]])


def make_frame(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Log sales whose spread depends on two overlapping partitions."""
    rng = np.random.default_rng(seed)
    a, b, x = rng.integers(0, 2, n), rng.integers(0, 3, n), rng.normal(size=n)
    spread = 0.3 + 0.6 * a + 0.4 * (b == 2)
    frame = pd.DataFrame(
        {
            "x": x,
            "a": a.astype(str),
            "b": b.astype(str),
            "release_year": rng.integers(2000, 2010, size=n),
            GROUP_COLUMN: [f"title {seed} {i}" for i in range(n)],
        }
    )
    return frame, 2.0 + 0.5 * x + spread * rng.normal(size=n)


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, np.ndarray]:
    return make_frame(3000, 0)


def test_intercept_alone_gives_the_split_conformal_quantile() -> None:
    scores = np.random.default_rng(1).exponential(size=57)
    design = np.ones((57, 1))
    for alpha in (0.05, 0.1, 0.3):
        assert group_quantile(design, scores, [1.0], alpha) == pytest.approx(
            conformal_quantile(scores, alpha)
        )


def test_too_few_rows_in_a_group_give_an_infinite_threshold() -> None:
    scores = np.arange(1.0, 31.0)
    design = np.column_stack([np.ones(30), np.arange(30) < 5])
    assert group_quantile(design, scores, [1.0, 1.0], 0.1) == np.inf
    assert np.isfinite(group_quantile(design, scores, [1.0, 0.0], 0.1))
    with pytest.raises(ValueError, match="shapes"):
        group_quantile(design, scores, [1.0], 0.1)


def test_one_partition_gives_the_mondrian_quantiles(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    new, _ = make_frame(500, 1)
    group = GroupConformalRegressor(OnX(), by=("b",)).fit(X, z)
    mondrian = MondrianConformalRegressor(OnX(), by=("b",)).fit(X, z)
    np.testing.assert_allclose(
        group.interval_quantiles(new), mondrian.interval_quantiles(new)
    )
    alone = GroupConformalRegressor(OnX(), by=()).fit(X, z)
    split = SplitConformalRegressor(OnX()).fit(X, z)
    np.testing.assert_allclose(alone.interval_quantiles(new), split.quantile_)
    lower, upper = group.predict_interval(new)
    np.testing.assert_allclose((lower + upper) / 2, group.predict(new))


def test_coverage_holds_in_every_overlapping_group() -> None:
    test, z_test = make_frame(6000, 99)
    groups = {f"a={v}": test["a"] == v for v in "01"}
    groups |= {f"b={v}": test["b"] == v for v in "012"}
    models = {
        "split": lambda: SplitConformalRegressor(OnX()),
        "mondrian": lambda: MondrianConformalRegressor(OnX(), by=("a",)),
        "group": lambda: GroupConformalRegressor(OnX(), by=("a", "b")),
    }
    coverage = {name: [] for name in models}
    for seed in range(20):
        X, z = make_frame(2500, seed)
        for name, build in models.items():
            lower, upper = build().fit(X, z).predict_interval(test)
            covered = (z_test >= lower) & (z_test <= upper)
            coverage[name].append([covered[g].mean() for g in groups.values()])
    mean = {name: np.mean(rows, axis=0) for name, rows in coverage.items()}
    # The guarantee is on average over calibration sets, within every group.
    assert mean["group"].min() > 0.89
    assert mean["split"].min() < 0.85
    assert mean["mondrian"][list(groups).index("b=2")] < 0.85


def test_forecast_ranges_come_from_the_proper_training_rows(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    model = GroupConformalRegressor(OnX(), by=("a",), forecast_bins=4).fit(X, z)
    assert model.forecast_edges_.shape == (3,)
    members = model.memberships(X.head(50))
    assert list(members.columns) == ["a", FORECAST_GROUP]
    assert set(members[FORECAST_GROUP]) <= {"1", "2", "3", "4"}
    table = model.calibration_table()
    assert list(table.index.get_level_values("column").unique()) == [
        "a",
        FORECAST_GROUP,
    ]
    assert table["indicator"].all()
    assert table["n_calibration"].groupby(level="column").sum().nunique() == 1


def test_small_groups_count_towards_the_intercept_only(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    rare = X.assign(b=np.where(np.arange(len(X)) % 50 == 0, "rare", X["b"]))
    model = GroupConformalRegressor(OnX(), by=("b",), min_group_size=30).fit(rare, z)
    table = model.calibration_table()
    assert not table.loc[("b", "rare"), "indicator"]
    assert table.drop(("b", "rare"))["indicator"].all()
    assert np.isfinite(model.interval_quantiles(rare)).all()


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"by": "a"}, "sequence"),
        ({"by": ("a", "a")}, "repeat"),
        ({"by": (FORECAST_GROUP,)}, "reserved"),
        ({"forecast_bins": 1}, "at least 2"),
        ({"forecast_bins": -1}, "non-negative"),
        ({"min_group_size": 0}, "positive"),
        ({"by": ("missing",)}, "missing"),
    ],
)
def test_invalid_parameters_are_rejected(
    data: tuple[pd.DataFrame, np.ndarray], params: dict, match: str
) -> None:
    X, z = data
    with pytest.raises(ValueError, match=match):
        GroupConformalRegressor(OnX(), **params).fit(X, z)


def test_working_levels_are_not_supported(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    model = GroupConformalRegressor(OnX(), by=("a",)).fit(X, z)
    with pytest.raises(NotImplementedError, match="bundle"):
        model.at_level(0.2)


def test_diagnostics_and_unbounded_thresholds(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    model = GroupConformalRegressor(OnX(), by=("a", "b"), forecast_bins=3).fit(X, z)
    diagnostics = model.interval_diagnostics(X.head(300))
    assert tuple(diagnostics) == DIAGNOSTICS
    assert diagnostics["n_calibration"] == model.n_calibration_
    assert diagnostics["n_groups"] == len(model.groups_) == 8
    assert diagnostics["threshold_spread"] > 1.0
    assert diagnostics["unbounded_share"] == 0.0
    empty = model.interval_diagnostics(X.head(0))
    assert np.isnan(empty["threshold_spread"]) and np.isnan(empty["unbounded_share"])
    # A calibration set that cannot support the level in a group gives an
    # infinite threshold, which the interval replaces by the largest score.
    model.scores_ = model.scores_[:5]
    model.design_ = model.design_[:5]
    assert np.isinf(model.interval_quantiles(X.head(3))).all()
    lower, upper = model.predict_interval(X.head(3))
    np.testing.assert_allclose(upper - lower, 2 * model.scores_.max())
    assert model.interval_diagnostics(X.head(3))["unbounded_share"] == 1.0
