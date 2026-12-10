import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from vgsales.data.splits import ExpandingWindowSplit
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models import slate
from vgsales.models.gaussian import GaussianRegressor
from vgsales.models.slate import (
    RESIDUAL_COLUMNS,
    SUMMARY_KEYS,
    YEAR_COLUMNS,
    SlateForecast,
    fit_year_effect,
    forecast_slate,
    simulate_slate,
    year_effect,
    yearly_residuals,
)
from vgsales.models.student_t import StudentTRegressor
from vgsales.models.target import with_target_transform

YEAR_STD = 0.3
NOISE_STD = 0.4


class OnX(RegressorMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "OnX":
        self.model_ = LinearRegression().fit(X[["x"]], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[["x"]])


def make_frame(
    n_years: int = 20, per_year: int = 60, seed: int = 0
) -> tuple[pd.DataFrame, np.ndarray]:
    """Log sales with a year effect of sd YEAR_STD and noise of sd NOISE_STD."""
    rng = np.random.default_rng(seed)
    years = np.repeat(np.arange(2000, 2000 + n_years), per_year)
    n = years.size
    x = rng.normal(size=n)
    effect = rng.normal(scale=YEAR_STD, size=n_years)[years - 2000]
    z = 4.0 + 0.5 * x + effect + rng.normal(scale=NOISE_STD, size=n)
    frame = pd.DataFrame(
        {
            "x": x,
            "release_year": years,
            GROUP_COLUMN: [f"title {i}" for i in range(n)],
        }
    )
    return frame, np.expm1(z)


def test_year_effect_moment_estimator() -> None:
    residuals = [0.5, 0.7, 0.6, -0.2, 0.0, 0.2, 0.4, 9.0]
    years = [2001, 2001, 2001, 2002, 2002, 2002, 2002, 2003]
    effect = year_effect(residuals, years)
    table = effect.per_year
    assert list(table.columns) == list(YEAR_COLUMNS)
    # 2003 has a single residual and is left out.
    assert list(table.index) == [2001, 2002]
    assert table.index.name == "release_year"
    assert table["n"].tolist() == [3, 4]
    first = np.array([0.5, 0.7, 0.6])
    second = np.array([-0.2, 0.0, 0.2, 0.4])
    excess = [
        first.mean() ** 2 - first.var(ddof=1) / 3,
        second.mean() ** 2 - second.var(ddof=1) / 4,
    ]
    np.testing.assert_allclose(table["excess"], excess)
    assert effect.variance == pytest.approx(np.mean(excess))
    assert effect.std == pytest.approx(np.sqrt(np.mean(excess)))
    assert effect.n_years == 2


def test_year_effect_is_truncated_at_zero() -> None:
    # Mean residuals of zero: only the within-year noise remains.
    effect = year_effect([-1.0, 1.0, -2.0, 2.0], [2001, 2001, 2002, 2002])
    assert (effect.per_year["excess"] < 0).all()
    assert effect.variance == 0.0
    assert effect.std == 0.0


def test_year_effect_validates_inputs() -> None:
    with pytest.raises(ValueError, match="same length"):
        year_effect([0.1, 0.2], [2001])
    with pytest.raises(ValueError, match="finite"):
        year_effect([0.1, np.nan], [2001, 2001])
    with pytest.raises(ValueError, match="at least two residuals"):
        year_effect([0.1, 0.2], [2001, 2002])


def test_year_effect_recovers_the_simulated_variance() -> None:
    rng = np.random.default_rng(1)
    n_years, per_year = 400, 30
    years = np.repeat(np.arange(n_years), per_year)
    residuals = rng.normal(scale=YEAR_STD, size=n_years)[years] + rng.normal(
        scale=NOISE_STD, size=years.size
    )
    effect = year_effect(residuals, years)
    assert effect.variance == pytest.approx(YEAR_STD**2, rel=0.2)


def test_yearly_residuals_and_fit_year_effect() -> None:
    X, y = make_frame()
    cv = ExpandingWindowSplit(n_splits=6, min_train_years=5)
    residuals = yearly_residuals(OnX(), X, y, cv)
    assert list(residuals.columns) == list(RESIDUAL_COLUMNS)
    assert sorted(residuals["release_year"].unique()) == list(range(2014, 2020))
    assert residuals.index.equals(X.index[X["release_year"] >= 2014])
    assert np.isfinite(residuals["residual"]).all()

    effect = fit_year_effect(
        OnX(), X, y, n_years=12, min_train_years=5, group_column=GROUP_COLUMN
    )
    assert effect.n_years == 12
    assert list(effect.per_year.index) == list(range(2008, 2020))
    assert effect.variance > 0.0
    with pytest.raises(ValueError, match="at least 2"):
        fit_year_effect(OnX(), X, y, n_years=1, min_train_years=5)
    with pytest.raises(ValueError, match="min_train_years"):
        fit_year_effect(OnX(), X, y, n_years=19, min_train_years=5)


def test_simulate_slate_without_spread_is_deterministic() -> None:
    draws = simulate_slate([1.0, 0.5, -0.5], [0.0, 0.0, 0.0], [1, 1, 2], n_draws=5)
    # The last release has negative sales and is raised to zero.
    np.testing.assert_allclose(draws, np.expm1(1.0) + np.expm1(0.5))


def test_simulate_slate_keeps_the_marginal_distribution() -> None:
    mean, std = 1.0, 0.5
    alone = simulate_slate([mean], [std], [2001], n_draws=40_000, seed=0)
    shared = simulate_slate([mean], [std], [2001], year_std=0.4, n_draws=40_000, seed=1)
    levels = [0.1, 0.5, 0.9]
    expected = np.expm1(mean + std * np.array([-1.2815516, 0.0, 1.2815516]))
    np.testing.assert_allclose(np.quantile(alone, levels), expected, rtol=0.02)
    np.testing.assert_allclose(np.quantile(shared, levels), expected, rtol=0.02)


def test_year_effect_correlates_releases_of_one_year() -> None:
    mean = np.full(20, 0.5)
    std = np.full(20, 0.5)
    same_year = np.full(20, 2001)
    independent = simulate_slate(mean, std, same_year, n_draws=20_000, seed=0)
    correlated = simulate_slate(
        mean, std, same_year, year_std=0.3, n_draws=20_000, seed=0
    )
    # With tau equal to sigma, the releases move together.
    identical = simulate_slate(
        mean, std, same_year, year_std=0.5, n_draws=20_000, seed=0
    )
    spread = [np.std(d) for d in (independent, correlated, identical)]
    assert spread[0] < spread[1] < spread[2]
    single = simulate_slate([0.5], [0.5], [2001], n_draws=20_000, seed=1)
    assert spread[2] == pytest.approx(20 * np.std(single), rel=0.05)
    # Releases of different years do not share the effect.
    years = np.arange(20)
    apart = simulate_slate(mean, std, years, year_std=0.5, n_draws=20_000, seed=0)
    assert np.std(apart) == pytest.approx(spread[0], rel=0.05)


def test_simulate_slate_in_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(slate, "_MAX_CELLS", 10)
    draws = simulate_slate([1.0] * 4, [0.2] * 4, [1, 1, 2, 2], n_draws=23, seed=0)
    assert draws.shape == (23,)
    assert np.isfinite(draws).all()
    again = simulate_slate([1.0] * 4, [0.2] * 4, [1, 1, 2, 2], n_draws=23, seed=0)
    np.testing.assert_array_equal(draws, again)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mean_log": [0.1, 0.2]}, "same length"),
        ({"mean_log": [], "std_log": [], "years": []}, "at least one release"),
        ({"std_log": [-0.1]}, "negative"),
        ({"mean_log": [np.inf]}, "finite"),
        ({"year_std": -0.1}, "year_std"),
        ({"n_draws": 0}, "n_draws"),
    ],
)
def test_simulate_slate_validates_inputs(kwargs: dict, message: str) -> None:
    arguments = {"mean_log": [0.1], "std_log": [0.2], "years": [2001], **kwargs}
    with pytest.raises(ValueError, match=message):
        simulate_slate(**arguments)


def test_slate_forecast_summary() -> None:
    forecast = SlateForecast(draws=np.arange(1.0, 101.0), n_releases=3, year_std=0.2)
    summary = forecast.summary(alpha=0.1)
    assert list(summary) == list(SUMMARY_KEYS)
    assert summary["n_releases"] == 3
    assert summary["mean"] == pytest.approx(50.5)
    assert summary["median"] == pytest.approx(50.5)
    assert summary["lower"] == pytest.approx(np.quantile(forecast.draws, 0.05))
    assert summary["upper"] == pytest.approx(np.quantile(forecast.draws, 0.95))
    with pytest.raises(ValueError, match="alpha"):
        forecast.interval(1.0)


def test_forecast_slate_from_a_gaussian_model() -> None:
    X, y = make_frame()
    train = X["release_year"] < 2019
    model = with_target_transform(
        GaussianRegressor(OnX(), OnX(), alpha=0.1, scale_folds=None), "log1p"
    )
    model.fit(X[train], y[train])
    slate_rows = X[~train]
    independent = forecast_slate(model, slate_rows, n_draws=5000, seed=0)
    shared = forecast_slate(model, slate_rows, year_std=0.3, n_draws=5000, seed=0)
    assert independent.n_releases == 60
    assert shared.year_std == 0.3
    low, high = independent.interval(0.1)
    assert low < np.median(independent.draws) < high
    width = [np.subtract(*f.interval(0.1)[::-1]) for f in (independent, shared)]
    assert width[1] > 2 * width[0]
    with pytest.raises(TypeError, match="no predictive distribution"):
        forecast_slate(with_target_transform(OnX(), "log1p").fit(X, y), slate_rows)
    student = StudentTRegressor(OnX(), OnX(), alpha=0.1, scale_folds=None)
    student = with_target_transform(student, "log1p").fit(X[train], y[train])
    with pytest.raises(TypeError, match="need a Gaussian one"):
        forecast_slate(student, slate_rows)
    with pytest.raises(ValueError, match="release_year"):
        forecast_slate(model, slate_rows.drop(columns="release_year"))
