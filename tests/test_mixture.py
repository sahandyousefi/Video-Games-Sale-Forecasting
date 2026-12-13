import numpy as np
import pytest
from scipy.stats import norm

from vgsales.models.mixture import (
    check_mixture,
    mixture_cdf,
    mixture_logpdf,
    mixture_quantiles,
)

LEVELS = np.array([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])


@pytest.fixture
def bimodal() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    weights = np.array([[0.3, 0.7], [0.5, 0.5], [1.0, 0.0]])
    means = np.array([[0.0, 3.0], [-1.0, 1.0], [2.0, 9.0]])
    scales = np.array([[1.0, 0.5], [0.2, 0.2], [0.5, 1.0]])
    return weights, means, scales


def test_one_component_is_the_gaussian() -> None:
    mu, sigma = np.array([[0.5], [2.0]]), np.array([[1.0], [0.3]])
    weights = np.ones((2, 1))
    quantiles = mixture_quantiles(LEVELS, weights, mu, sigma)
    expected = mu + sigma * norm.ppf(LEVELS)[None, :]
    np.testing.assert_allclose(quantiles, expected, atol=1e-9)
    z = np.array([0.0, 2.5])
    np.testing.assert_allclose(
        mixture_cdf(z, weights, mu, sigma), norm.cdf(z, mu[:, 0], sigma[:, 0])
    )
    np.testing.assert_allclose(
        mixture_logpdf(z, weights, mu, sigma), norm.logpdf(z, mu[:, 0], sigma[:, 0])
    )


def test_quantiles_invert_the_distribution_function(bimodal) -> None:
    quantiles = mixture_quantiles(LEVELS, *bimodal)
    assert quantiles.shape == (3, LEVELS.size)
    assert (np.diff(quantiles, axis=1) >= 0).all()
    cdf = mixture_cdf(quantiles, *bimodal)
    np.testing.assert_allclose(cdf, np.tile(LEVELS, (3, 1)))
    # A symmetric mixture has its median at the centre, in the gap between modes.
    assert quantiles[1, 3] == pytest.approx(0.0, abs=1e-9)
    # Each mixture quantile lies between the smallest and the largest
    # component quantile.
    _, means, scales = bimodal
    standard = norm.ppf(LEVELS)[None, :, None]
    component = means[:, None, :] + scales[:, None, :] * standard
    assert (quantiles >= component.min(axis=2) - 1e-9).all()
    assert (quantiles <= component.max(axis=2) + 1e-9).all()


def test_unsorted_levels_give_the_same_quantiles(bimodal) -> None:
    order = np.array([3, 0, 6, 1, 5, 2, 4])
    shuffled = mixture_quantiles(LEVELS[order], *bimodal)
    np.testing.assert_allclose(shuffled, mixture_quantiles(LEVELS, *bimodal)[:, order])


def test_distribution_function_by_row_and_point(bimodal) -> None:
    weights, means, scales = bimodal
    z = np.array([[0.0, 1.0], [0.0, 2.0], [2.0, 3.0]])
    values = mixture_cdf(z, weights, means, scales)
    expected = 0.3 * norm.cdf(z[0], 0.0, 1.0) + 0.7 * norm.cdf(z[0], 3.0, 0.5)
    np.testing.assert_allclose(values[0], expected)
    assert values[2, 0] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="one row per mixture"):
        mixture_cdf(np.zeros(2), weights, means, scales)


def test_log_density_sums_the_weighted_components(bimodal) -> None:
    z = np.array([0.5, 0.0, 2.0])
    expected = np.log(0.3 * norm.pdf(0.5, 0.0, 1.0) + 0.7 * norm.pdf(0.5, 3.0, 0.5))
    values = mixture_logpdf(z, *bimodal)
    assert values[0] == pytest.approx(expected)
    # A zero weight drops its component.
    assert values[2] == pytest.approx(norm.logpdf(2.0, 2.0, 0.5))
    far = mixture_logpdf(np.array([60.0]), [[0.5, 0.5]], [[0.0, 1.0]], [[0.1, 0.1]])
    assert np.isfinite(far).all()


def test_invalid_mixtures() -> None:
    good = (np.full((1, 2), 0.5), np.zeros((1, 2)), np.ones((1, 2)))
    check_mixture(*good)
    with pytest.raises(ValueError, match="share a shape"):
        check_mixture(np.ones((1, 1)), np.zeros((1, 2)), np.ones((1, 2)))
    with pytest.raises(ValueError, match="sum to 1"):
        check_mixture(np.full((1, 2), 0.4), good[1], good[2])
    with pytest.raises(ValueError, match="positive"):
        check_mixture(good[0], good[1], np.zeros((1, 2)))
    with pytest.raises(ValueError, match="finite"):
        check_mixture(good[0], np.full((1, 2), np.nan), good[2])
    with pytest.raises(ValueError, match="in \\(0, 1\\)"):
        mixture_quantiles([0.0, 0.5], *good)
    with pytest.raises(ValueError, match="tol"):
        mixture_quantiles([0.5], *good, tol=0.0)
