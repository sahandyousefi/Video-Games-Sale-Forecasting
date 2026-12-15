import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats
from sklearn.base import BaseEstimator, RegressorMixin

from vgsales.evaluation.events import (
    CURVE_COLUMNS,
    brier_decomposition,
    brier_score,
    check_thresholds,
    consistency_band,
    exceedance_probabilities,
    grid_cdf,
    predict_log_cdf,
    recalibrated_probabilities,
    reliability_curve,
)
from vgsales.evaluation.probabilistic import gaussian_crps, quantile_grid
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.conformal_distribution import ConformalDistributionRegressor
from vgsales.models.gaussian import GaussianRegressor
from vgsales.models.quantile_average import QuantileAverageRegressor
from vgsales.models.recalibration import RecalibratedRegressor
from vgsales.models.student_t import StudentTRegressor
from vgsales.models.target import with_target_transform

LEVELS = quantile_grid(19)


class OnX(RegressorMixin, BaseEstimator):
    """Point forecast equal to ``x``."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnX":
        self.fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["x"].to_numpy(dtype=float)


class Flat(OnX):
    """Constant scale model."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Flat":
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.mean_)


def make_frame(n: int = 6000, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Log sales around ``x`` with Gaussian noise of standard deviation 0.5."""
    rng = np.random.default_rng(seed)
    x = 3.0 + rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x": x,
            "release_year": rng.integers(2000, 2010, size=n),
            GROUP_COLUMN: [f"title {seed} {i}" for i in range(n)],
        }
    )
    return frame, x + 0.5 * rng.normal(size=n)


DISTRIBUTIONS = {
    "gaussian": GaussianRegressor(OnX(), Flat()),
    "student_t": StudentTRegressor(OnX(), Flat()),
    "recalibrated": RecalibratedRegressor(GaussianRegressor(OnX(), Flat())),
    "conformal_distribution": ConformalDistributionRegressor(OnX(), Flat()),
    "quantile_average": QuantileAverageRegressor(
        [
            ("gaussian", GaussianRegressor(OnX(), Flat())),
            ("conformal_distribution", ConformalDistributionRegressor(OnX())),
        ]
    ),
}


@pytest.mark.parametrize("name", list(DISTRIBUTIONS))
def test_distribution_functions_match_the_true_distribution(name: str) -> None:
    X, z = make_frame()
    model = with_target_transform(DISTRIBUTIONS[name], "log1p")
    model.fit(X, np.expm1(np.maximum(z, 0.0)))
    new = pd.DataFrame({"x": [2.5, 3.0, 3.5], "release_year": 2010, GROUP_COLUMN: "t"})
    volumes = np.expm1([2.4, 3.0, 3.6])
    probability = exceedance_probabilities(model, new, volumes)
    assert probability.shape == (3, 3)
    expected = stats.norm.sf((np.log1p(volumes)[None, :] - new[["x"]].to_numpy()) / 0.5)
    np.testing.assert_allclose(probability, expected, atol=0.04)
    assert (np.diff(probability, axis=1) <= 0).all()
    assert (np.diff(probability, axis=0) >= 0).all()


def test_distribution_functions_invert_the_quantiles() -> None:
    X, z = make_frame()
    rows = X.head(5)
    for name in ("recalibrated", "conformal_distribution", "quantile_average"):
        model = DISTRIBUTIONS[name].fit(X, z)
        levels, quantiles = model.predict_quantile_grid(rows)
        for i in range(len(rows)):
            cdf = predict_log_cdf(model, rows.iloc[[i]], quantiles[i])[0]
            np.testing.assert_allclose(cdf, levels, atol=2e-3)


def test_grid_cdf_interpolates_and_completes_the_tails() -> None:
    # An exponential distribution is recovered exactly beyond the last quantile.
    quantiles = -np.log1p(-LEVELS)
    points = np.array([0.5 * (quantiles[3] + quantiles[4]), 4.0, 6.0])
    cdf = grid_cdf(points, quantiles[None, :], LEVELS)[0]
    assert cdf[0] == pytest.approx((LEVELS[3] + LEVELS[4]) / 2)
    np.testing.assert_allclose(cdf[1:], 1.0 - np.exp(-points[1:]))
    # The mirror image holds for the lower tail.
    mirrored = grid_cdf(-points, -quantiles[None, ::-1], LEVELS)[0]
    np.testing.assert_allclose(mirrored, 1.0 - cdf)


def test_grid_cdf_with_coinciding_outer_quantiles() -> None:
    levels = [0.25, 0.5, 0.75]
    cdf = grid_cdf([-0.1, 0.0, 0.5, 1.0, 1.1], [[0.0, 0.0, 1.0]], levels)
    np.testing.assert_allclose(cdf[0, :4], [0.0, 0.5, 0.625, 0.75])
    np.testing.assert_allclose(
        grid_cdf([2.0, 2.1], [[0.0, 2.0, 2.0]], levels)[0], [0.75, 1.0]
    )
    with pytest.raises(ValueError, match="decrease"):
        grid_cdf([0.0], [[1.0, 0.0]], [0.4, 0.6])
    with pytest.raises(ValueError, match="two quantile levels"):
        grid_cdf([0.0], [[1.0]], [0.5])
    with pytest.raises(ValueError, match="shape"):
        grid_cdf([0.0], [[0.0, 1.0]], [0.5])


def test_brier_scores_integrate_to_the_crps() -> None:
    rng = np.random.default_rng(2)
    z = rng.normal(size=300)
    loc, scale = 0.4 * z + 0.2, 0.9
    grid = np.linspace(-10.0, 10.0, 4001)
    scores = [
        brier_score(stats.norm.sf((t - loc) / scale), (z > t).astype(float))
        for t in grid
    ]
    crps = integrate.trapezoid(scores, grid)
    assert crps == pytest.approx(gaussian_crps(z, loc, scale), rel=1e-4)


def test_decomposition_by_hand() -> None:
    parts = brier_decomposition([0.2, 0.2, 0.8, 0.8], [0, 0, 0, 1])
    # The two forecast values are recalibrated to 0 and 1/2.
    assert parts["brier"] == pytest.approx((0.04 + 0.04 + 0.64 + 0.04) / 4)
    assert parts["uncertainty"] == pytest.approx(0.1875)
    assert parts["discrimination"] == pytest.approx(0.1875 - 0.125)
    assert parts["miscalibration"] == pytest.approx(0.19 - 0.125)
    curve = reliability_curve([0.2, 0.2, 0.8, 0.8], [0, 0, 0, 1])
    assert list(curve.columns) == list(CURVE_COLUMNS)
    assert curve["n"].tolist() == [2, 2]
    assert curve["events"].tolist() == [0, 1]
    assert curve["recalibrated"].tolist() == [0.0, 0.5]


def test_decomposition_separates_calibration_from_discrimination() -> None:
    rng = np.random.default_rng(4)
    p = rng.uniform(size=20_000)
    event = (rng.uniform(size=p.size) < p).astype(int)
    calibrated = brier_decomposition(p, event)
    assert calibrated["miscalibration"] < 0.002
    distorted = brier_decomposition(p**3, event)
    # An increasing distortion keeps the order of the forecasts.
    assert distorted["discrimination"] == pytest.approx(calibrated["discrimination"])
    assert distorted["miscalibration"] > 0.02
    constant = brier_decomposition(np.full(p.size, 0.3), event)
    assert constant["discrimination"] == pytest.approx(0.0, abs=1e-12)
    for parts in (calibrated, distorted, constant):
        assert parts["brier"] == pytest.approx(
            parts["miscalibration"] - parts["discrimination"] + parts["uncertainty"]
        )


def test_recalibration_is_monotone_and_the_curve_pools_its_blocks() -> None:
    rng = np.random.default_rng(7)
    p = rng.beta(1.0, 4.0, size=800)
    event = (rng.uniform(size=p.size) < p).astype(int)
    fitted = recalibrated_probabilities(p, event)
    assert (np.diff(fitted[np.argsort(p)]) >= 0).all()
    curve = reliability_curve(p, event)
    assert curve["n"].sum() == p.size and curve["events"].sum() == event.sum()
    np.testing.assert_allclose(curve["recalibrated"], curve["events"] / curve["n"])
    assert (curve["forecast_high"][:-1].to_numpy() < curve["forecast_low"][1:]).all()


def test_consistency_band_covers_calibrated_forecasts() -> None:
    rng = np.random.default_rng(8)
    p = rng.beta(1.0, 3.0, size=1500)
    event = (rng.uniform(size=p.size) < p).astype(int)
    band = consistency_band(p, level=0.95, seed=0)
    assert len(band) == 100
    assert (band["lower"] <= band["upper"]).all()
    order = np.argsort(p)

    def share_inside(outcome: np.ndarray) -> float:
        fitted = recalibrated_probabilities(p, outcome)
        curve = np.interp(band["probability"], p[order], fitted[order])
        above = curve >= band["lower"] - 1e-9
        return float(np.mean(above & (curve <= band["upper"] + 1e-9)))

    assert share_inside(event) > 0.85
    assert share_inside((rng.uniform(size=p.size) < p**3).astype(int)) < 0.5
    again = consistency_band(p, level=0.95, seed=0)
    pd.testing.assert_frame_equal(band, again)
    single = consistency_band(np.full(50, 0.2), seed=1)
    assert len(single) == 1 and single["lower"][0] < 0.2 < single["upper"][0]


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: check_thresholds([]), "at least one"),
        (lambda: check_thresholds([-1.0]), "non-negative"),
        (lambda: check_thresholds([1.0, 1.0]), "strictly increasing"),
        (lambda: brier_score([0.5], [0.5]), "0 or 1"),
        (lambda: brier_score([1.5], [1]), r"\[0, 1\]"),
        (lambda: brier_score([0.5, 0.5], [1]), "aligned"),
        (lambda: consistency_band([0.5], level=1.0), "level"),
        (lambda: consistency_band([0.5], n_resamples=1), "at least 2"),
    ],
)
def test_invalid_inputs(call, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        call()


def test_point_models_have_no_event_forecast() -> None:
    X, z = make_frame(n=50)
    with pytest.raises(TypeError, match="no predictive distribution"):
        exceedance_probabilities(OnX().fit(X, z), X, [1.0])
