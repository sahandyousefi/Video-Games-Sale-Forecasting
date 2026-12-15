import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.base import clone

torch = pytest.importorskip("torch")

from vgsales.config import load_config  # noqa: E402
from vgsales.data.cleaning import clean  # noqa: E402
from vgsales.data.schema import TARGET  # noqa: E402
from vgsales.data.splits import holdout_split  # noqa: E402
from vgsales.data.synthetic import SyntheticSpec, make_synthetic  # noqa: E402
from vgsales.data.temporal import apply_release_scope  # noqa: E402
from vgsales.evaluation.events import exceedance_probabilities  # noqa: E402
from vgsales.features.prerelease import (  # noqa: E402
    GROUP_COLUMN,
    build_prerelease_features,
)
from vgsales.features.tabular import TabularEncoder  # noqa: E402
from vgsales.models.mixture import mixture_logpdf, mixture_quantiles  # noqa: E402
from vgsales.models.neural.data import TabularDataset  # noqa: E402
from vgsales.models.neural.mixture import (  # noqa: E402
    MixtureDensityMLP,
    MixtureMLPRegressor,
    MixtureNLL,
    mixture_nll,
)
from vgsales.models.neural.training import (  # noqa: E402
    TrainingConfig,
    evaluate_loss,
    train_model,
)

SMALL = {"hidden": (16,), "max_epochs": 15, "patience": 3, "batch_size": 64}


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, np.ndarray]:
    raw = make_synthetic(SyntheticSpec(n_titles=800), seed=5)
    scoped, _ = apply_release_scope(clean(raw)[0], load_config().data)
    return build_prerelease_features(scoped), np.log1p(scoped[TARGET].to_numpy())


@pytest.fixture(scope="module")
def model(data: tuple[pd.DataFrame, np.ndarray]) -> MixtureMLPRegressor:
    X, z = data
    return MixtureMLPRegressor(n_levels=9, alpha=0.2, **SMALL).fit(X, z)


def test_event_probabilities_come_from_the_mixture(
    data: tuple[pd.DataFrame, np.ndarray], model: MixtureMLPRegressor
) -> None:
    rows = data[0].head(6)
    volumes = [0.1, 0.5, 2.0]
    probability = exceedance_probabilities(model, rows, volumes)
    weights, means, scales = model.predict_mixture(rows)
    for j, volume in enumerate(volumes):
        tails = norm.sf((np.log1p(volume) - means) / scales)
        expected = (weights * tails).sum(axis=1)
        np.testing.assert_allclose(probability[:, j], expected, atol=1e-12)


def test_negative_log_likelihood_matches_the_mixture_density() -> None:
    weights = np.array([[0.2, 0.8], [0.5, 0.5], [0.9, 0.1]])
    means = np.array([[0.0, 1.0], [2.0, -1.0], [0.3, 0.4]])
    scales = np.array([[0.5, 1.5], [0.1, 2.0], [1.0, 0.2]])
    z = np.array([0.4, 1.9, -0.2])
    output = torch.as_tensor(
        np.stack([np.log(weights), means, scales], axis=1), dtype=torch.float64
    )
    loss = mixture_nll(output, torch.as_tensor(z))
    expected = -mixture_logpdf(z, weights, means, scales).mean()
    assert float(loss) == pytest.approx(expected, rel=1e-12)
    assert float(MixtureNLL()(output, torch.as_tensor(z))) == float(loss)


def test_network_outputs_a_valid_mixture_and_starts_from_the_target() -> None:
    torch.manual_seed(0)
    network = MixtureDensityMLP([5, 3], 2, hidden=(8,), n_components=3, min_scale=0.05)
    z = np.random.default_rng(0).normal(1.0, 0.7, size=500)
    network.init_mixture(z)
    with torch.no_grad():
        network.head.weight.zero_()
    network.eval()
    categorical = torch.randint(0, 3, (20, 2))
    output = network(categorical, torch.randn(20, 2))
    assert output.shape == (20, 3, 3)
    log_weights, means, scales = output[0].detach().numpy()
    np.testing.assert_allclose(np.exp(log_weights), 1.0 / 3.0, rtol=1e-6)
    np.testing.assert_allclose(means, np.quantile(z, [1 / 6, 0.5, 5 / 6]), rtol=1e-5)
    np.testing.assert_allclose(scales, z.std(), rtol=1e-5)

    with torch.no_grad():
        network.head.weight.normal_(std=5.0)
    output = network(categorical, torch.randn(20, 2))
    weights = output[:, 0].exp().sum(dim=1)
    np.testing.assert_allclose(weights.detach().numpy(), 1.0, rtol=1e-5)
    assert bool((output[:, 2] >= 0.05).all())
    with pytest.raises(ValueError, match="n_components"):
        MixtureDensityMLP([5], 0, n_components=0)
    with pytest.raises(ValueError, match="min_scale"):
        MixtureDensityMLP([5], 0, min_scale=0.0)
    with pytest.raises(ValueError, match="finite"):
        network.init_mixture([np.nan])


def test_training_lowers_the_negative_log_likelihood(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    encoder = TabularEncoder().fit(X, z)
    dataset = TabularDataset(encoder.transform(X), z)
    torch.manual_seed(0)
    network = MixtureDensityMLP(
        encoder.cardinalities_, encoder.n_numeric_, hidden=(8,), n_components=2
    )
    network.init_mixture(z)
    loss = MixtureNLL()
    before = evaluate_loss(network, dataset, loss_fn=loss)
    config = TrainingConfig(max_epochs=5, batch_size=64)
    history = train_model(network, dataset, dataset, config, loss_fn=loss)
    assert history.best_val_loss < before


def test_fitted_model_predicts_quantiles_of_its_mixture(
    data: tuple[pd.DataFrame, np.ndarray], model: MixtureMLPRegressor
) -> None:
    X, _ = data
    rows = X.head(50)
    weights, means, scales = model.predict_mixture(rows)
    assert weights.shape == means.shape == scales.shape == (50, 3)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    assert (scales >= model.min_scale).all()
    levels, quantiles = model.predict_quantile_grid(rows)
    np.testing.assert_allclose(levels, np.arange(1, 10) / 10)
    assert quantiles.shape == (50, 9)
    assert (np.diff(quantiles, axis=1) >= 0).all()
    cdf = np.column_stack(
        [model.predict_cdf(rows, quantiles[:, k]) for k in range(levels.size)]
    )
    np.testing.assert_allclose(cdf, np.tile(levels, (50, 1)), atol=1e-8)
    assert model.interval_index_ == (0, 4, 8)
    np.testing.assert_allclose(model.predict(rows), quantiles[:, 4])
    lower, upper = model.predict_interval(rows)
    np.testing.assert_allclose(lower, quantiles[:, 0])
    np.testing.assert_allclose(upper, quantiles[:, 8])


def test_epochs_are_selected_on_the_likelihood_of_the_latest_years(
    data: tuple[pd.DataFrame, np.ndarray], model: MixtureMLPRegressor
) -> None:
    X, z = data
    assert not hasattr(model, "validation_rmse_")
    selection = model.selection_history_
    assert model.history_.n_epochs == selection.best_epoch == model.best_epoch_
    assert model.validation_nll_ == pytest.approx(selection.best_val_loss)
    single = MixtureMLPRegressor(n_levels=9, alpha=0.2, refit=False, **SMALL)
    single.fit(X, z)
    _, val_idx = holdout_split(X["release_year"], 2, X[GROUP_COLUMN])
    rows = X.iloc[val_idx]
    nll = -mixture_logpdf(z[val_idx], *single.predict_mixture(rows)).mean()
    assert nll == pytest.approx(single.validation_nll_, rel=1e-4)


def test_one_component_is_a_heteroscedastic_gaussian(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, z = data
    single = MixtureMLPRegressor(n_components=1, n_levels=9, alpha=0.2, **SMALL)
    single.fit(X, z)
    weights, means, scales = single.predict_mixture(X.head(20))
    np.testing.assert_allclose(weights, 1.0)
    expected = means + scales * norm.ppf(np.arange(1, 10) / 10)[None, :]
    quantiles = single.predict_quantiles(X.head(20))
    np.testing.assert_allclose(quantiles, expected, atol=1e-8)


def test_interval_diagnostics_describe_the_mixtures(
    data: tuple[pd.DataFrame, np.ndarray], model: MixtureMLPRegressor
) -> None:
    X, _ = data
    rows = X.head(40)
    diagnostics = model.interval_diagnostics(rows)
    assert diagnostics["best_epoch"] == model.best_epoch_
    assert diagnostics["validation_nll"] == model.validation_nll_
    weights, means, scales = model.predict_mixture(rows)
    simpson = 1.0 / (weights**2).sum(axis=1)
    assert diagnostics["effective_components"] == pytest.approx(simpson.mean())
    assert 1.0 <= diagnostics["effective_components"] <= 3.0
    q1, q2, q3 = mixture_quantiles([0.25, 0.5, 0.75], weights, means, scales).T
    skewness = np.mean((q3 + q1 - 2.0 * q2) / (q3 - q1))
    assert diagnostics["quartile_skewness"] == pytest.approx(skewness)


def test_model_is_reproducible_and_checks_the_grid(
    data: tuple[pd.DataFrame, np.ndarray], model: MixtureMLPRegressor
) -> None:
    X, z = data
    again = clone(model).fit(X, z)
    np.testing.assert_allclose(again.predict_quantiles(X), model.predict_quantiles(X))
    assert again.get_params()["n_components"] == 3
    with pytest.raises(ValueError, match="does not contain"):
        MixtureMLPRegressor(n_levels=8, alpha=0.2, **SMALL).fit(X, z)
