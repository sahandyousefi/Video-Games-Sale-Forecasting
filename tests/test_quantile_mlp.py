import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

torch = pytest.importorskip("torch")

from vgsales.config import load_config  # noqa: E402
from vgsales.data.cleaning import clean  # noqa: E402
from vgsales.data.schema import TARGET  # noqa: E402
from vgsales.data.splits import holdout_split  # noqa: E402
from vgsales.data.synthetic import SyntheticSpec, make_synthetic  # noqa: E402
from vgsales.data.temporal import apply_release_scope  # noqa: E402
from vgsales.evaluation.probabilistic import quantile_crps  # noqa: E402
from vgsales.features.prerelease import (  # noqa: E402
    GROUP_COLUMN,
    build_prerelease_features,
)
from vgsales.features.tabular import TabularEncoder  # noqa: E402
from vgsales.models.neural.data import TabularDataset  # noqa: E402
from vgsales.models.neural.quantile import (  # noqa: E402
    PinballLoss,
    QuantileEmbeddingMLP,
    QuantileMLPRegressor,
    inverse_softplus,
    pinball_loss,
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
def model(data: tuple[pd.DataFrame, np.ndarray]) -> QuantileMLPRegressor:
    X, z = data
    return QuantileMLPRegressor(n_levels=9, alpha=0.2, **SMALL).fit(X, z)


def test_pinball_loss_matches_its_definition():
    prediction = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    target = torch.tensor([0.5, 2.5])
    levels = torch.tensor([0.25, 0.75])
    # Errors 0.5, -0.5, 0.5, -0.5 give losses 0.125, 0.125, 0.125, 0.125.
    assert float(pinball_loss(prediction, target, levels)) == pytest.approx(0.125)
    with pytest.raises(ValueError, match="strictly between"):
        PinballLoss([0.0, 0.5])


def test_inverse_softplus_inverts_softplus():
    values = np.array([1e-3, 0.5, 3.0, 40.0])
    restored = torch.nn.functional.softplus(
        torch.as_tensor(inverse_softplus(values), dtype=torch.float64)
    )
    np.testing.assert_allclose(restored.numpy(), values, rtol=1e-9)


def test_network_quantiles_never_cross_and_start_at_the_given_values():
    torch.manual_seed(0)
    network = QuantileEmbeddingMLP([5, 3], 2, hidden=(8,), n_levels=5)
    # The zero increment is raised to 1e-3, which shifts the later quantiles.
    network.init_quantiles([0.0, 0.1, 0.1, 0.5, 2.0])
    with torch.no_grad():
        network.head.weight.zero_()
    categorical = torch.randint(0, 3, (20, 2))
    numeric = torch.randn(20, 2)
    network.eval()
    output = network(categorical, numeric)
    assert output.shape == (20, 5)
    np.testing.assert_allclose(
        output[0].detach().numpy(), [0.0, 0.1, 0.101, 0.501, 2.001], atol=1e-5
    )
    with torch.no_grad():
        network.head.weight.normal_(std=5.0)
    assert bool((torch.diff(network(categorical, numeric), dim=1) > 0).all())
    with pytest.raises(ValueError, match="n_levels"):
        QuantileEmbeddingMLP([5], 0, n_levels=1)


def test_training_loop_uses_the_given_loss(data: tuple[pd.DataFrame, np.ndarray]):
    X, z = data
    encoder = TabularEncoder().fit(X, z)
    dataset = TabularDataset(encoder.transform(X), z)
    network = QuantileEmbeddingMLP(
        encoder.cardinalities_, encoder.n_numeric_, hidden=(8,), n_levels=3
    )
    loss = PinballLoss([0.25, 0.5, 0.75])
    network.init_quantiles(np.quantile(z, [0.25, 0.5, 0.75]))
    before = evaluate_loss(network, dataset, loss_fn=loss)
    config = TrainingConfig(max_epochs=5, batch_size=64)
    history = train_model(network, dataset, dataset, config, loss_fn=loss)
    assert history.best_val_loss == pytest.approx(
        evaluate_loss(network, dataset, loss_fn=loss)
    )
    assert history.best_val_loss < before


def test_fitted_model_predicts_an_increasing_grid(
    data: tuple[pd.DataFrame, np.ndarray], model: QuantileMLPRegressor
) -> None:
    X, _ = data
    levels, quantiles = model.predict_quantile_grid(X.head(50))
    np.testing.assert_allclose(levels, np.arange(1, 10) / 10)
    assert quantiles.shape == (50, 9)
    assert (np.diff(quantiles, axis=1) > 0).all()
    assert model.interval_index_ == (0, 4, 8)
    np.testing.assert_allclose(model.predict(X.head(50)), quantiles[:, 4])
    lower, upper = model.predict_interval(X.head(50))
    np.testing.assert_allclose(lower, quantiles[:, 0])
    np.testing.assert_allclose(upper, quantiles[:, 8])


def test_epochs_are_selected_on_the_pinball_loss_of_the_latest_years(
    data: tuple[pd.DataFrame, np.ndarray], model: QuantileMLPRegressor
) -> None:
    X, z = data
    assert not hasattr(model, "validation_rmse_")
    selection = model.selection_history_
    assert model.history_.n_epochs == selection.best_epoch == model.best_epoch_
    assert model.validation_pinball_ == pytest.approx(selection.best_val_loss)
    single = QuantileMLPRegressor(n_levels=9, alpha=0.2, refit=False, **SMALL)
    single.fit(X, z)
    _, val_idx = holdout_split(X["release_year"], 2, X[GROUP_COLUMN])
    levels, quantiles = single.predict_quantile_grid(X.iloc[val_idx])
    crps = quantile_crps(z[val_idx], quantiles, levels)
    assert crps == pytest.approx(2.0 * single.validation_pinball_, rel=1e-4)


def test_model_is_reproducible_and_checks_the_grid(
    data: tuple[pd.DataFrame, np.ndarray], model: QuantileMLPRegressor
) -> None:
    X, z = data
    again = clone(model).fit(X, z)
    np.testing.assert_allclose(again.predict_quantiles(X), model.predict_quantiles(X))
    with pytest.raises(ValueError, match="does not contain"):
        QuantileMLPRegressor(n_levels=8, alpha=0.2, **SMALL).fit(X, z)
