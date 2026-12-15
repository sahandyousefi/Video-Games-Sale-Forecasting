import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge

from vgsales.config import load_config
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import prepare_dataset
from vgsales.evaluation.cv import FOLD_KEYS
from vgsales.evaluation.interval_cv import (
    CRPS_METRICS,
    DISTRIBUTION_COLUMNS,
    GRID_BIN_COLUMN,
    GRID_METRICS,
    PIT_BINS,
    PIT_COLUMN,
    POINT_METRICS,
    PREDICTION_COLUMNS,
    WEIGHTED_GRID_METRICS,
    IntervalCVResult,
    compare_intervals,
    cross_validate_intervals,
    crps3_metrics,
    distribution_pit_table,
    grid_pit_table,
    interval_comparison_table,
    pit_table,
    weighted_grid_table,
)
from vgsales.evaluation.intervals import (
    INTERVAL_METRICS,
    interval_metrics,
    interval_score,
)
from vgsales.evaluation.probabilistic import (
    HISTOGRAM_COLUMNS,
    gaussian_crps,
    quantile_crps,
    quantile_grid,
    quantile_pit_bins,
    student_t_crps,
)
from vgsales.models.conformal_distribution import ConformalDistributionRegressor
from vgsales.models.gaussian import GaussianRegressor
from vgsales.models.quantile import QuantileIntervalRegressor, make_quantile_interval
from vgsales.models.registry import is_available, make_model
from vgsales.models.student_t import StudentTRegressor


class MedianBand(RegressorMixin, BaseEstimator):
    """Training median with a band of fixed half-width on the fitted scale."""

    def __init__(self, alpha: float = 0.1, half_width: float = 0.5) -> None:
        self.alpha = alpha
        self.half_width = half_width

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "MedianBand":
        self.center_ = float(np.median(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.center_)

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        center = self.predict(X)
        return center - self.half_width, center + self.half_width


class GridMarginal(RegressorMixin, BaseEstimator):
    """Training quantiles on a grid, the same for every row."""

    def __init__(self, alpha: float = 0.2, n_levels: int = 9) -> None:
        self.alpha = alpha
        self.n_levels = n_levels

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "GridMarginal":
        self.levels_ = quantile_grid(self.n_levels)
        self.quantiles_ = np.quantile(y, self.levels_)
        return self

    def predict_quantile_grid(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self.levels_, np.tile(self.quantiles_, (len(X), 1))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_quantile_grid(X)[1][:, self.n_levels // 2]

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        quantiles = self.predict_quantile_grid(X)[1]
        return quantiles[:, 0], quantiles[:, -1]


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, np.ndarray]:
    dataset = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=600), seed=11), load_config()
    )
    return dataset.development()


@pytest.fixture(scope="module")
def splitter() -> ExpandingWindowSplit:
    return ExpandingWindowSplit(n_splits=3, min_train_years=5)


@pytest.fixture(scope="module")
def result(data, splitter) -> IntervalCVResult:
    X, y = data
    return cross_validate_intervals(MedianBand(), X, y, splitter, alpha=0.1)


def test_per_fold_table(result: IntervalCVResult) -> None:
    assert len(result.per_fold) == 3
    assert result.metrics == (*INTERVAL_METRICS, *CRPS_METRICS, *POINT_METRICS)
    assert result.point_metrics == POINT_METRICS
    for column in (*FOLD_KEYS, "fit_seconds", *result.metrics):
        assert column in result.per_fold.columns
    coverage = result.per_fold["coverage"]
    assert ((coverage >= 0) & (coverage <= 1)).all()
    total = result.per_fold[["coverage", "below", "above"]].sum(axis=1)
    assert np.allclose(total, 1.0)
    assert result.diagnostics == ()


def test_intervals_are_out_of_fold_and_back_transformed(
    data, splitter, result: IntervalCVResult
) -> None:
    X, y = data
    frame = result.predictions
    assert tuple(frame.columns) == PREDICTION_COLUMNS
    assert frame.index.is_unique
    assert (frame["lower"] <= frame["y_pred"]).all()
    assert (frame["y_pred"] <= frame["upper"]).all()

    fold = splitter.folds(X)[0]
    center = np.median(np.log1p(y[fold.train_idx]))
    first = frame[frame["fold"] == 0]
    assert list(first.index) == list(X.index[fold.val_idx])
    assert np.allclose(first["lower"], np.expm1(center - 0.5))
    assert np.allclose(first["upper"], np.expm1(center + 0.5))
    assert np.allclose(first["y_true"], y[fold.val_idx])
    expected = interval_metrics(y[fold.val_idx], first["lower"], first["upper"], 0.1)
    for name, value in expected.items():
        assert result.per_fold.loc[0, name] == pytest.approx(value)


def test_summary_pools_the_out_of_fold_intervals(result: IntervalCVResult) -> None:
    summary = result.summary()
    assert list(summary.index) == ["mean", "std", "min", "max", "pooled"]
    assert list(summary.columns) == list(result.metrics)
    frame = result.predictions
    pooled = interval_metrics(frame["y_true"], frame["lower"], frame["upper"], 0.1)
    pooled.update(
        crps3_metrics(
            frame["y_true"], frame["y_pred"], frame["lower"], frame["upper"], 0.1
        )
    )
    for name, value in pooled.items():
        assert summary.loc["pooled", name] == pytest.approx(value)
    # Lower bounds below zero sales are clipped, which can only narrow the band.
    assert 0.0 < summary.loc["max", "width_log"] <= 1.0 + 1e-12
    assert summary.loc["mean", "coverage"] == pytest.approx(
        result.per_fold["coverage"].mean()
    )


def test_crps3_is_the_weighted_interval_score() -> None:
    rng = np.random.default_rng(5)
    y = rng.lognormal(size=400)
    median = y * rng.lognormal(sigma=0.4, size=400)
    lower = median * rng.uniform(0.2, 1.0, 400)
    upper = median * rng.uniform(1.0, 4.0, 400)
    alpha = 0.2
    scores = crps3_metrics(y, median, lower, upper, alpha)
    assert tuple(scores) == CRPS_METRICS
    wis = (2 / 3) * (
        0.5 * np.mean(np.abs(y - median))
        + (alpha / 2) * interval_score(y, lower, upper, alpha)
    )
    assert scores["crps3"] == pytest.approx(wis)
    log_wis = (2 / 3) * (
        0.5 * np.mean(np.abs(np.log1p(y) - np.log1p(median)))
        + (alpha / 2)
        * interval_score(np.log1p(y), np.log1p(lower), np.log1p(upper), alpha)
    )
    assert scores["crps3_log"] == pytest.approx(log_wis)


def test_pit_histogram_of_the_pooled_quantiles(result: IntervalCVResult) -> None:
    histogram = result.pit_histogram()
    assert tuple(histogram.columns) == HISTOGRAM_COLUMNS
    np.testing.assert_allclose(histogram["expected"], [0.05, 0.45, 0.45, 0.05])
    frame = result.predictions
    assert histogram["count"].sum() == len(frame)
    assert histogram["share"].iloc[0] == pytest.approx(
        np.mean(frame["y_true"] <= frame["lower"])
    )
    summary = result.summary()
    assert histogram["share"].iloc[-1] == pytest.approx(summary.loc["pooled", "above"])
    test = result.pit_test()
    assert test["dof"] == 3
    assert 0.0 <= test["p_value"] <= 1.0


def test_pit_table_stacks_the_methods(data, splitter) -> None:
    X, y = data
    models = {"narrow": MedianBand(half_width=0.1), "wide": MedianBand(half_width=3.0)}
    results = compare_intervals(models, X, y, splitter, alpha=0.1)
    table = pit_table(results)
    assert list(table.columns) == [
        "method",
        *HISTOGRAM_COLUMNS,
        "statistic",
        "dof",
        "p_value",
    ]
    assert table["method"].tolist() == ["narrow"] * 4 + ["wide"] * 4
    narrow = table[table["method"] == "narrow"]
    wide = table[table["method"] == "wide"]
    # The narrow band leaves too many observations in the outer bins, the wide
    # band too few.
    assert narrow["share"].iloc[[0, 3]].sum() > 0.1
    assert wide["share"].iloc[[0, 3]].sum() < 0.1
    assert narrow["p_value"].iloc[0] < 1e-6
    with pytest.raises(ValueError, match="must not be empty"):
        pit_table({})


def test_interval_model_is_checked(data, splitter) -> None:
    X, y = data
    with pytest.raises(TypeError, match="does not predict intervals"):
        cross_validate_intervals(Ridge(), X, y, splitter, alpha=0.1)
    with pytest.raises(ValueError, match=r"alpha=0\.2"):
        cross_validate_intervals(MedianBand(alpha=0.2), X, y, splitter, alpha=0.1)
    with pytest.raises(ValueError, match="between 0 and 1"):
        cross_validate_intervals(MedianBand(), X, y, splitter, alpha=1.0)
    with pytest.raises(TypeError, match="DataFrame"):
        cross_validate_intervals(MedianBand(), X.to_numpy(), y, splitter, alpha=0.1)


def test_methods_are_compared_on_the_same_folds(data, splitter) -> None:
    X, y = data
    models = {"narrow": MedianBand(half_width=0.1), "wide": MedianBand(half_width=3.0)}
    results = compare_intervals(models, X, y, splitter, alpha=0.1)
    assert list(results) == ["narrow", "wide"]
    narrow, wide = results["narrow"], results["wide"]
    assert narrow.predictions.index.equals(wide.predictions.index)
    assert (wide.per_fold["coverage"] >= narrow.per_fold["coverage"]).all()

    table = interval_comparison_table(results)
    assert table.index.name == "method"
    scores = table["interval_score_log_pooled"]
    assert scores.is_monotonic_increasing
    for metric in ("coverage", "width_log", "rmsle"):
        for stat in ("mean", "std", "pooled"):
            assert f"{metric}_{stat}" in table.columns

    mismatched = {
        "a": narrow,
        "b": cross_validate_intervals(MedianBand(alpha=0.2), X, y, splitter, alpha=0.2),
    }
    with pytest.raises(ValueError, match="different levels"):
        interval_comparison_table(mismatched)
    with pytest.raises(ValueError, match="must not be empty"):
        compare_intervals({}, X, y, splitter, alpha=0.1)


def test_builder_follows_the_interval_configuration() -> None:
    config = load_config()
    model = make_quantile_interval(
        config.intervals.alpha,
        config.features,
        random_state=config.seed,
        **config.intervals.quantile_params,
    )
    assert isinstance(model, QuantileIntervalRegressor)
    assert model.alpha == pytest.approx(0.1)
    assert model.n_estimators == 2000
    assert model.validation_years == 2
    assert model.random_state == config.seed
    assert model.params == {
        "num_leaves": 31,
        "min_child_samples": 20,
        "min_data_per_group": 50,
    }


@pytest.mark.skipif(not is_available("lightgbm"), reason="lightgbm is not installed")
def test_quantile_intervals_on_the_folds(data, splitter) -> None:
    X, y = data
    model = make_quantile_interval(0.2, n_estimators=150, early_stopping_rounds=20)
    result = cross_validate_intervals(model, X, y, splitter, alpha=0.2)
    frame = result.predictions
    assert len(frame) == result.per_fold["n_val"].sum()
    assert (frame["lower"] <= frame["upper"]).all()
    assert (frame["lower"] <= frame["y_pred"] + 1e-12).all()
    assert 0.0 < result.summary().loc["pooled", "coverage"] <= 1.0


def _gaussian() -> GaussianRegressor:
    config = load_config()
    return GaussianRegressor(
        make_model("ridge", config), make_model("ridge", config), alpha=0.1
    )


@pytest.fixture(scope="module")
def gaussian_result(data, splitter) -> IntervalCVResult:
    X, y = data
    return cross_validate_intervals(_gaussian(), X, y, splitter, alpha=0.1)


def test_predictive_distributions_are_scored_by_the_crps(
    gaussian_result: IntervalCVResult, data, splitter
) -> None:
    result = gaussian_result
    assert result.has_distribution
    assert "crps_log" in result.metrics
    assert "crps_log" not in result.point_metrics
    frame = result.predictions
    assert set(DISTRIBUTION_COLUMNS) <= set(frame.columns)
    assert (frame["scale_log"] > 0).all()
    np.testing.assert_allclose(
        np.log1p(frame["y_pred"]), frame["mean_log"], rtol=1e-9, atol=1e-12
    )
    z = np.log1p(frame["y_true"].to_numpy())
    pooled = gaussian_crps(z, frame["mean_log"], frame["scale_log"])
    assert result.summary().loc["pooled", "crps_log"] == pytest.approx(pooled)
    for k, rows in frame.groupby("fold"):
        expected = gaussian_crps(
            np.log1p(rows["y_true"]), rows["mean_log"], rows["scale_log"]
        )
        assert result.per_fold.loc[k, "crps_log"] == pytest.approx(expected)
    # The interval bounds are the Gaussian quantiles on the log scale.
    upper = frame["mean_log"] + stats.norm.ppf(0.95) * frame["scale_log"]
    np.testing.assert_allclose(np.log1p(frame["upper"]), upper)
    # Without the log1p scale the distribution is not scored.
    X, y = data
    identity = cross_validate_intervals(
        _gaussian(), X, y, splitter, alpha=0.1, target_transform="identity"
    )
    assert not identity.has_distribution
    assert "crps_log" not in identity.metrics


def test_continuous_pit_of_the_predictive_distributions(
    gaussian_result: IntervalCVResult, result: IntervalCVResult
) -> None:
    pit = gaussian_result.distribution_pit()
    frame = gaussian_result.predictions
    z = np.log1p(frame["y_true"].to_numpy())
    np.testing.assert_allclose(
        pit, stats.norm.cdf(z, frame["mean_log"], frame["scale_log"])
    )
    histogram = gaussian_result.distribution_pit_histogram()
    assert len(histogram) == PIT_BINS
    assert histogram["count"].sum() == len(frame)
    np.testing.assert_allclose(histogram["expected"], 0.1)
    test = gaussian_result.distribution_pit_test()
    assert test["statistic"] == pytest.approx(stats.kstest(pit, "uniform").statistic)
    assert np.isnan(test["dof"])
    assert not result.has_distribution
    with pytest.raises(ValueError, match="no predictive distribution"):
        result.distribution_pit()
    assert distribution_pit_table({"band": result}) is None
    table = distribution_pit_table(
        {"band": result, "gaussian": gaussian_result}, n_bins=5
    )
    assert set(table["method"]) == {"gaussian"}
    assert len(table) == 5
    assert (table["statistic"] == test["statistic"]).all()
    comparison = interval_comparison_table(
        {"band": result, "gaussian": gaussian_result}
    )
    assert np.isnan(comparison.loc["band", "crps_log_pooled"])
    assert comparison.loc["gaussian", "crps_log_pooled"] > 0


def test_grid_models_are_scored_on_their_own_grid(data, splitter) -> None:
    X, y = data
    result = cross_validate_intervals(GridMarginal(), X, y, splitter, alpha=0.2)
    assert result.has_grid
    np.testing.assert_allclose(result.grid_levels, quantile_grid(9))
    assert set(GRID_METRICS) <= set(result.metrics)
    assert "crps_log" not in result.metrics
    assert not set(GRID_METRICS) & set(result.point_metrics)
    frame = result.predictions
    levels = np.asarray(result.grid_levels)
    rows = []
    for k, fold in enumerate(splitter.folds(X)):
        z_train = np.log1p(y[fold.train_idx])
        quantiles = np.tile(np.quantile(z_train, levels), (fold.val_idx.size, 1))
        z_val = np.log1p(y[fold.val_idx])
        expected = quantile_crps(z_val, quantiles, levels)
        assert result.per_fold.loc[k, "crps_grid_log"] == pytest.approx(expected)
        bins = quantile_pit_bins(z_val, quantiles, levels)
        np.testing.assert_array_equal(frame.loc[frame["fold"] == k, "pit_bin"], bins)
        rows.append(expected * fold.val_idx.size)
    pooled = result.summary().loc["pooled", "crps_grid_log"]
    assert pooled == pytest.approx(sum(rows) / len(frame))
    histogram = result.grid_pit_histogram()
    assert len(histogram) == 10
    np.testing.assert_allclose(histogram["expected"], 0.1)
    assert histogram["count"].sum() == len(frame)
    assert result.grid_pit_test()["dof"] == 9
    with pytest.raises(ValueError, match="differ"):
        cross_validate_intervals(GridMarginal(), X, y, splitter, alpha=0.2, n_levels=19)


def test_weighted_grid_scores_locate_the_loss(
    data, splitter, gaussian_result: IntervalCVResult
) -> None:
    X, y = data
    result = cross_validate_intervals(GridMarginal(), X, y, splitter, alpha=0.2)
    assert set(WEIGHTED_GRID_METRICS) <= set(result.metrics)
    assert not set(WEIGHTED_GRID_METRICS) & set(result.point_metrics)
    pooled = result.summary().loc["pooled"]
    for scale in ("_log", ""):
        parts = [pooled[f"crps_grid_{e}{scale}"] for e in ("lower", "center", "upper")]
        total = parts[0] + 2 * parts[1] + parts[2]
        assert total == pytest.approx(pooled[f"crps_grid{scale}"])
    assert weighted_grid_table({"gaussian": gaussian_result}) is None
    table = weighted_grid_table({"gaussian": gaussian_result, "grid": result})
    assert list(table.index) == ["grid"]
    shares = table.loc["grid", ["lower_share", "center_share", "upper_share"]]
    assert shares.sum() == pytest.approx(1.0)
    assert table.loc["grid", "crps_grid_upper"] == pooled["crps_grid_upper"]
    # Sales have a heavy right tail, so the upper part dominates in units.
    assert pooled["crps_grid_upper"] > pooled["crps_grid_lower"]


def test_gaussian_distributions_are_scored_on_the_requested_grid(
    gaussian_result: IntervalCVResult, data, splitter
) -> None:
    assert not gaussian_result.has_grid
    assert not set(GRID_METRICS) & set(gaussian_result.metrics)
    X, y = data
    result = cross_validate_intervals(
        _gaussian(), X, y, splitter, alpha=0.1, n_levels=19
    )
    assert result.has_grid and result.has_distribution
    frame = result.predictions
    levels = quantile_grid(19)
    mean = frame["mean_log"].to_numpy()[:, None]
    std = frame["scale_log"].to_numpy()[:, None]
    # Quantiles below zero sales are raised to zero before scoring.
    quantiles = np.maximum(mean + std * stats.norm.ppf(levels), 0.0)
    z = np.log1p(frame["y_true"].to_numpy())
    pooled = result.summary().loc["pooled", "crps_grid_log"]
    assert pooled == pytest.approx(quantile_crps(z, quantiles, levels))
    np.testing.assert_array_equal(
        frame[GRID_BIN_COLUMN], quantile_pit_bins(z, quantiles, levels)
    )
    # On a fine grid the grid score approaches the closed-form CRPS.
    closed = result.summary().loc["pooled", "crps_log"]
    assert pooled == pytest.approx(closed, rel=0.1)
    band = cross_validate_intervals(MedianBand(), X, y, splitter, alpha=0.1)
    assert grid_pit_table({"band": band}) is None
    table = grid_pit_table({"band": band, "gaussian": result})
    assert set(table["method"]) == {"gaussian"}
    assert len(table) == 20
    coarse = cross_validate_intervals(GridMarginal(), X, y, splitter, alpha=0.2)
    with pytest.raises(ValueError, match="different quantile grids"):
        grid_pit_table({"gaussian": result, "grid": coarse})


def test_student_t_distributions_are_scored_with_the_df_of_each_fold(
    data, splitter, gaussian_result: IntervalCVResult
) -> None:
    config = load_config()
    model = StudentTRegressor(
        make_model("ridge", config), make_model("ridge", config), alpha=0.1
    )
    X, y = data
    result = cross_validate_intervals(model, X, y, splitter, alpha=0.1, n_levels=19)
    assert result.has_distribution and result.has_grid
    assert "degrees_of_freedom" in result.diagnostics
    frame = result.predictions
    per_fold = result.per_fold.set_index("fold")["degrees_of_freedom"]
    np.testing.assert_allclose(frame["df"], frame["fold"].map(per_fold))
    z = np.log1p(frame["y_true"].to_numpy())
    pooled = student_t_crps(z, frame["mean_log"], frame["scale_log"], frame["df"])
    assert result.summary().loc["pooled", "crps_log"] == pytest.approx(pooled)
    for k, rows in frame.groupby("fold"):
        expected = student_t_crps(
            np.log1p(rows["y_true"]), rows["mean_log"], rows["scale_log"], per_fold[k]
        )
        assert result.per_fold.loc[k, "crps_log"] == pytest.approx(expected)
    np.testing.assert_allclose(
        result.distribution_pit(),
        stats.t.cdf(z, frame["df"], frame["mean_log"], frame["scale_log"]),
    )
    upper = frame["mean_log"] + stats.t.ppf(0.95, frame["df"]) * frame["scale_log"]
    np.testing.assert_allclose(np.log1p(frame["upper"]), upper)
    levels = quantile_grid(19)
    df = frame["df"].to_numpy()[:, None]
    standard = stats.t.ppf(levels[None, :], df)
    loc = frame["mean_log"].to_numpy()[:, None]
    scale = frame["scale_log"].to_numpy()[:, None]
    quantiles = np.maximum(loc + scale * standard, 0.0)
    np.testing.assert_array_equal(
        frame[GRID_BIN_COLUMN], quantile_pit_bins(z, quantiles, levels)
    )
    assert np.isinf(gaussian_result.predictions["df"]).all()
    table = distribution_pit_table({"gaussian": gaussian_result, "student_t": result})
    assert set(table["method"]) == {"gaussian", "student_t"}


def test_conformal_distributions_give_a_randomized_pit(
    data, splitter, gaussian_result: IntervalCVResult
) -> None:
    config = load_config()
    model = ConformalDistributionRegressor(
        make_model("ridge", config),
        make_model("ridge", config),
        n_levels=19,
        alpha=0.1,
        random_state=0,
    )
    X, y = data
    result = cross_validate_intervals(model, X, y, splitter, alpha=0.1, n_levels=19)
    assert result.has_grid and result.has_continuous_pit
    assert not result.has_distribution
    assert "crps_log" not in result.metrics
    assert set(GRID_METRICS) <= set(result.metrics)
    assert {"median_offset", "quartile_skewness"} <= set(result.diagnostics)
    frame = result.predictions
    pit = result.distribution_pit()
    np.testing.assert_array_equal(pit, frame[PIT_COLUMN].to_numpy())
    assert ((pit > 0.0) & (pit < 1.0)).all()
    # The PIT lies in the grid bin of the observation, up to one rank of the
    # calibration scores of its fold.
    n_calibration = result.per_fold.set_index("fold")["n_calibration"]
    tol = 1.0 / (frame["fold"].map(n_calibration).to_numpy() + 1.0) + 1e-9
    bins = frame[GRID_BIN_COLUMN].to_numpy()
    edges = np.concatenate([[0.0], quantile_grid(19), [1.0]])
    assert (pit >= edges[bins] - tol).all() and (pit <= edges[bins + 1] + tol).all()
    again = cross_validate_intervals(model, X, y, splitter, alpha=0.1, n_levels=19)
    np.testing.assert_array_equal(again.distribution_pit(), pit)
    table = distribution_pit_table(
        {"gaussian": gaussian_result, "conformal_distribution": result}
    )
    assert set(table["method"]) == {"gaussian", "conformal_distribution"}
    assert gaussian_result.has_continuous_pit
