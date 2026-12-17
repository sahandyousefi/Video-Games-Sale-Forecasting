import numpy as np
import pytest
from scipy import integrate, stats

from vgsales.models.tail import (
    MIN_EXCEEDANCES,
    SHAPE_BOUNDS,
    excess_log_density,
    excess_survival,
    fit_tail,
    profile_log_likelihood,
)

SHAPES = (-0.3, 0.0, 1e-10, 0.4)


def draws(shape: float, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return stats.genpareto.rvs(shape, size=n, random_state=rng)


@pytest.mark.parametrize("shape", SHAPES)
def test_distribution_matches_scipy(shape: float) -> None:
    excess = np.array([0.0, 0.3, 1.0, 4.0, 20.0])
    reference = stats.genpareto(shape, scale=1.7)
    np.testing.assert_allclose(
        excess_survival(excess, shape, 1.7), reference.sf(excess), atol=1e-9
    )
    np.testing.assert_allclose(
        excess_log_density(excess, shape, 1.7), reference.logpdf(excess), atol=1e-6
    )


@pytest.mark.parametrize("shape", SHAPES)
def test_fit_attains_the_maximum_likelihood_of_scipy(shape: float) -> None:
    scores = 2.0 + 0.5 * draws(shape, 1500, seed=4)
    tail = fit_tail(scores, share=0.1)
    ordered = np.sort(scores)
    assert tail.threshold == ordered[-151]
    assert (tail.n, tail.n_exceedances, tail.maximum) == (1500, 150, ordered[-1])
    excess = ordered[-150:] - tail.threshold
    fitted = excess_log_density(excess, tail.shape, tail.scale).sum()
    c, _, scale = stats.genpareto.fit(excess, floc=0)
    reference = stats.genpareto.logpdf(excess, c, 0, scale).sum()
    assert fitted >= reference - 1e-6
    assert tail.shape == pytest.approx(c, abs=0.01)


def test_profile_maximizes_over_the_scale() -> None:
    excess = draws(0.2, 60)
    for shape in (-0.4, 0.0, 0.7):
        value, scale = profile_log_likelihood(excess, shape)
        for factor in (0.98, 1.02):
            nearby = excess_log_density(excess, shape, factor * scale).sum()
            assert nearby < value
    assert profile_log_likelihood(excess, 0.0)[1] == pytest.approx(excess.mean())


def test_shape_interval_inverts_the_likelihood_ratio() -> None:
    scores = draws(0.2, 800, seed=2)
    tail = fit_tail(scores, share=0.1, confidence=0.9)
    excess = np.sort(scores)[-80:] - tail.threshold
    best = profile_log_likelihood(excess, tail.shape)[0]
    for limit in (tail.shape_low, tail.shape_high):
        assert SHAPE_BOUNDS[0] < limit < SHAPE_BOUNDS[1]
        drop = 2.0 * (best - profile_log_likelihood(excess, limit)[0])
        assert drop == pytest.approx(stats.chi2.ppf(0.9, 1), abs=1e-4)
    exponential = 2.0 * (best - profile_log_likelihood(excess, 0.0)[0])
    assert tail.lr_exponential == pytest.approx(exponential)
    assert tail.p_exponential == pytest.approx(stats.chi2.sf(exponential, 1))
    inside = tail.shape_low <= 0.0 <= tail.shape_high
    assert inside == (tail.p_exponential >= 0.1)
    # A bounded score range leaves the lower limit at the bound of the search.
    uniform = np.random.default_rng(0).uniform(size=300)
    assert fit_tail(uniform).shape_low == SHAPE_BOUNDS[0]


@pytest.mark.parametrize("shape", [-0.2, 0.0, 0.3])
def test_intervals_cover_the_true_shape(shape: float) -> None:
    rng = np.random.default_rng(11)
    covered = 0
    for _ in range(150):
        sample = stats.genpareto.rvs(shape, size=600, random_state=rng)
        tail = fit_tail(sample, share=0.1)
        covered += tail.shape_low <= shape <= tail.shape_high
    # Three binomial standard errors around the nominal 95%.
    assert covered / 150 >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / 150)


@pytest.mark.parametrize("shape", [-0.3, 0.0, 0.4])
def test_tail_probabilities_continue_the_conformal_distribution(shape: float) -> None:
    scores = draws(shape, 400, seed=7)
    tail = fit_tail(scores, share=0.1)
    assert tail.mass == pytest.approx(41 / 401)
    assert tail.sf(tail.threshold) == pytest.approx(tail.mass)
    levels = np.array([1 - tail.mass, 0.95, 0.99, 0.999])
    quantiles = tail.quantile(levels)
    assert quantiles[0] == pytest.approx(tail.threshold)
    np.testing.assert_allclose(1.0 - tail.sf(quantiles), levels, atol=1e-10)
    assert (quantiles < tail.end_point).all()
    upper = tail.end_point if np.isfinite(tail.end_point) else np.inf
    mass, _ = integrate.quad(
        lambda e: np.exp(
            excess_log_density(e - tail.threshold, tail.shape, tail.scale)
        ),
        tail.threshold,
        upper,
    )
    assert mass == pytest.approx(1.0, abs=1e-5)


def test_exponential_tail_uses_the_mean_excess() -> None:
    tail = fit_tail(draws(0.3, 500, seed=1))
    exponential = tail.exponential()
    assert (exponential.shape, exponential.scale) == (0.0, tail.exponential_scale)
    assert exponential.end_point == np.inf
    point = tail.threshold + 2.0
    expected = tail.mass * np.exp(-2.0 / tail.exponential_scale)
    assert exponential.sf(point) == pytest.approx(expected)
    assert exponential.quantile(1 - expected) == pytest.approx(point)
    assert tail.to_dict()["end_point"] == tail.end_point


def test_small_samples_use_the_minimum_number_of_excesses() -> None:
    scores = draws(0.0, 40)
    assert fit_tail(scores, share=0.1).n_exceedances == MIN_EXCEEDANCES
    # Ties with the threshold are not excesses.
    tied = np.concatenate([np.arange(30.0), np.full(5, 29.5), np.arange(30.0, 37.0)])
    tail = fit_tail(tied, share=0.1)
    assert (tail.threshold, tail.n_exceedances) == (29.5, 7)


def test_fit_is_equivariant() -> None:
    scores = draws(0.1, 500, seed=9)
    tail, moved = fit_tail(scores), fit_tail(3.0 * scores - 5.0)
    assert moved.shape == pytest.approx(tail.shape, abs=1e-5)
    assert moved.scale == pytest.approx(3.0 * tail.scale, rel=1e-5)
    assert moved.shape_high == pytest.approx(tail.shape_high, abs=1e-5)


def test_invalid_input_is_rejected() -> None:
    scores = draws(0.0, 100)
    with pytest.raises(ValueError, match="at least 20 scores"):
        fit_tail(scores[:19])
    with pytest.raises(ValueError, match="finite"):
        fit_tail([*scores, np.nan])
    with pytest.raises(ValueError, match="do not vary"):
        fit_tail([0.0] * 30 + [1.0] * 10)
    for share in (0.0, 0.6):
        with pytest.raises(ValueError, match="share"):
            fit_tail(scores, share=share)
    with pytest.raises(ValueError, match="confidence"):
        fit_tail(scores, confidence=1.0)
    with pytest.raises(ValueError, match="positive"):
        profile_log_likelihood([0.0, 1.0], 0.1)
    with pytest.raises(ValueError, match="above -1"):
        profile_log_likelihood([1.0, 2.0], -1.0)
    tail = fit_tail(scores)
    with pytest.raises(ValueError, match="at or above its threshold"):
        tail.sf(tail.threshold - 0.1)
    with pytest.raises(ValueError, match="levels must lie in"):
        tail.quantile(0.5)
