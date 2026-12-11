r"""Entity-embedding network for a grid of conditional quantiles.

The entity-embedding MLP of :mod:`vgsales.models.neural.mlp` predicts one
value of :math:`z = \log(1 + y)` per release. Here the same embeddings and
hidden layers feed an output layer with one unit per level of the grid
:math:`\tau_k = k / (K + 1)`, :math:`k = 1, \dots, K`, and the network is
trained on the pinball loss averaged over the grid,

.. math::

    \mathcal{L}(\theta) = \frac{1}{n K} \sum_{i=1}^{n} \sum_{k=1}^{K}
        \rho_{\tau_k}\big(z_i - \hat q_k(x_i)\big), \qquad
    \rho_\tau(u) = \max\{\tau u, (\tau - 1) u\},

the quantile regression loss of Koenker and Bassett (1978) for all levels at
once. One network shares its representation of the release across levels,
where LightGBM quantile regression (:mod:`vgsales.models.quantile`) fits one
booster per level. Up to the factor 2, the loss is the
:math:`\mathrm{CRPS}_K` of :mod:`vgsales.evaluation.probabilistic`, so the
network is trained on the score by which the predictive distributions are
compared.

Separate quantile fits can cross, and the LightGBM grid is rearranged after
the fit (Chernozhukov et al., 2010). The network is monotone by
construction: with :math:`a(x) \in \mathbb{R}^K` the output layer,

.. math::

    \hat q_1(x) = a_1(x), \qquad
    \hat q_k(x) = \hat q_{k-1}(x) + \operatorname{softplus}\big(a_k(x)\big),
    \quad k = 2, \dots, K,

so :math:`\hat q_1(x) < \dots < \hat q_K(x)` for every input. The biases of
the output layer start at the empirical quantiles of the training target,
with :math:`\operatorname{softplus}^{-1}(d) = \log(e^d - 1)` applied to their
increments, so training starts from the unconditional distribution.

The number of epochs is selected on the pinball loss of the latest training
years and the network is refitted on all training rows, as for the point
network (:class:`vgsales.models.neural.regressor.EmbeddingMLPRegressor`).
The median and the bounds of the central :math:`(1 - \alpha)` interval are
read from the grid, which must contain the levels :math:`\alpha / 2`, 1/2
and :math:`1 - \alpha / 2` (:func:`vgsales.models.quantile.grid_interval_index`).

PyTorch is an optional dependency (``pip install "vgsales[dl]"``).

References
----------
Chernozhukov, V., Fernández-Val, I. and Galichon, A. (2010). Quantile and
probability curves without crossing. Econometrica, 78(3), 1093-1125.

Koenker, R. and Bassett, G. (1978). Regression quantiles. Econometrica,
46(1), 33-50.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from numpy.typing import ArrayLike
from torch import nn

from vgsales.config import FeatureConfig
from vgsales.evaluation.probabilistic import quantile_grid
from vgsales.features.tabular import TabularEncoder
from vgsales.models.neural.mlp import EntityEmbeddingMLP
from vgsales.models.neural.regressor import EmbeddingMLPRegressor
from vgsales.models.quantile import grid_interval_index

MIN_INCREMENT = 1e-3


def pinball_loss(
    prediction: torch.Tensor, target: torch.Tensor, levels: torch.Tensor
) -> torch.Tensor:
    """Pinball loss averaged over rows and quantile levels.

    Parameters
    ----------
    prediction : torch.Tensor of shape (n, K)
        Predicted quantiles.
    target : torch.Tensor of shape (n,)
        Observed values.
    levels : torch.Tensor of shape (K,)
        Quantile levels in (0, 1).

    Returns
    -------
    torch.Tensor
        Scalar mean of :math:`\\rho_{\\tau_k}(z_i - \\hat q_{ik})`.
    """
    error = target.unsqueeze(-1) - prediction
    return torch.maximum(levels * error, (levels - 1.0) * error).mean()


class PinballLoss:
    """Pinball loss on a fixed grid of levels, as a training loss callable."""

    def __init__(self, levels: Sequence[float]) -> None:
        values = torch.as_tensor(np.asarray(levels, dtype=np.float32))
        if values.ndim != 1 or values.numel() == 0:
            raise ValueError("levels must be a non-empty one-dimensional sequence")
        if not bool(((values > 0) & (values < 1)).all()):
            raise ValueError("levels must lie strictly between 0 and 1")
        self.levels = values

    def __call__(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return pinball_loss(prediction, target, self.levels)


def inverse_softplus(value: np.ndarray) -> np.ndarray:
    """Inverse of :math:`\\log(1 + e^x)` for positive values."""
    x = np.asarray(value, dtype=np.float64)
    # log(e^x - 1) = x + log(1 - e^{-x}) avoids overflow for large x.
    return x + np.log(-np.expm1(-x))


class QuantileEmbeddingMLP(EntityEmbeddingMLP):
    """Entity-embedding MLP whose outputs are increasing quantiles.

    Parameters
    ----------
    cardinalities, n_numeric, hidden, dropout, embedding_dropout,
    max_embedding_dim, embedding_dims
        As for :class:`vgsales.models.neural.mlp.EntityEmbeddingMLP`.
    n_levels : int, default 19
        Number :math:`K` of quantile levels, at least 2.
    """

    def __init__(
        self,
        cardinalities: Sequence[int],
        n_numeric: int,
        hidden: Sequence[int] = (128, 64),
        dropout: float = 0.1,
        embedding_dropout: float = 0.0,
        max_embedding_dim: int = 16,
        embedding_dims: Sequence[int] | None = None,
        n_levels: int = 19,
    ) -> None:
        if n_levels < 2:
            raise ValueError("n_levels must be >= 2")
        super().__init__(
            cardinalities,
            n_numeric,
            hidden=hidden,
            dropout=dropout,
            embedding_dropout=embedding_dropout,
            max_embedding_dim=max_embedding_dim,
            embedding_dims=embedding_dims,
            n_outputs=n_levels,
        )

    def forward(self, categorical: torch.Tensor, numeric: torch.Tensor) -> torch.Tensor:
        """Predict the increasing quantiles of a batch, shape (n, K)."""
        raw = super().forward(categorical, numeric)
        increments = nn.functional.softplus(raw[:, 1:])
        first = raw[:, :1]
        return torch.cat([first, first + torch.cumsum(increments, dim=1)], dim=1)

    @torch.no_grad()
    def init_quantiles(self, values: ArrayLike) -> None:
        """Set the output biases so that a zero hidden state gives ``values``.

        Parameters
        ----------
        values : array-like of float, shape (K,)
            Increasing starting quantiles, typically the empirical quantiles
            of the training target. Increments below
            :data:`MIN_INCREMENT` are raised to it.
        """
        q = np.asarray(values, dtype=np.float64)
        if q.shape != (self.head.out_features,) or not np.isfinite(q).all():
            raise ValueError(
                f"values must hold {self.head.out_features} finite numbers"
            )
        increments = np.maximum(np.diff(q), MIN_INCREMENT)
        bias = np.concatenate([q[:1], inverse_softplus(increments)])
        self.head.bias.copy_(torch.as_tensor(bias, dtype=self.head.bias.dtype))


class QuantileMLPRegressor(EmbeddingMLPRegressor):
    """Entity-embedding network for a grid of quantiles of ``log1p`` sales.

    Parameters
    ----------
    n_levels : int, default 19
        Number :math:`K` of levels :math:`k / (K + 1)`; the grid must
        contain :math:`\\alpha / 2`, 1/2 and :math:`1 - \\alpha / 2`.
    alpha : float, default 0.1
        Nominal miscoverage of the central interval read from the grid.
    config, hidden, dropout, embedding_dropout, max_embedding_dim,
    learning_rate, weight_decay, batch_size, max_epochs, patience,
    lr_patience, lr_factor, validation_years, refit, random_state
        As for :class:`vgsales.models.neural.regressor.EmbeddingMLPRegressor`.

    Attributes
    ----------
    levels_ : tuple of float
        The grid levels.
    interval_index_ : tuple of int
        Positions in ``levels_`` of the lower bound, the median and the
        upper bound.
    validation_pinball_ : float
        Pinball loss averaged over the grid on the inner validation fold at
        the best epoch, NaN when early stopping did not run.
    encoder_, network_, history_, selection_history_, best_epoch_,
    early_stopping_years_
        As for :class:`vgsales.models.neural.regressor.EmbeddingMLPRegressor`.
    """

    def __init__(
        self,
        n_levels: int = 19,
        alpha: float = 0.1,
        config: FeatureConfig | None = None,
        hidden: Sequence[int] = (128, 64),
        dropout: float = 0.1,
        embedding_dropout: float = 0.0,
        max_embedding_dim: int = 16,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 256,
        max_epochs: int = 200,
        patience: int = 20,
        lr_patience: int = 5,
        lr_factor: float = 0.5,
        validation_years: int = 2,
        refit: bool = True,
        random_state: int = 0,
    ) -> None:
        super().__init__(
            config=config,
            hidden=hidden,
            dropout=dropout,
            embedding_dropout=embedding_dropout,
            max_embedding_dim=max_embedding_dim,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            lr_patience=lr_patience,
            lr_factor=lr_factor,
            validation_years=validation_years,
            refit=refit,
            random_state=random_state,
        )
        self.n_levels = n_levels
        self.alpha = alpha

    def _grid(self) -> tuple[np.ndarray, tuple[int, int, int]]:
        index = grid_interval_index(self.n_levels, self.alpha)
        return np.asarray(quantile_grid(self.n_levels), dtype=np.float64), index

    def _make_network(
        self, encoder: TabularEncoder, z: np.ndarray
    ) -> QuantileEmbeddingMLP:
        levels, _ = self._grid()
        network = QuantileEmbeddingMLP(
            encoder.cardinalities_,
            encoder.n_numeric_,
            hidden=tuple(self.hidden),
            dropout=self.dropout,
            embedding_dropout=self.embedding_dropout,
            max_embedding_dim=self.max_embedding_dim,
            n_levels=self.n_levels,
        )
        network.init_quantiles(np.quantile(z, levels))
        return network

    def _loss(self) -> PinballLoss:
        levels, _ = self._grid()
        return PinballLoss(levels)

    def _record_validation(self, loss: float) -> None:
        self.validation_pinball_ = float(loss)

    def fit(self, X: pd.DataFrame, y: ArrayLike) -> QuantileMLPRegressor:
        """Select the number of epochs on the latest years and fit the network.

        Parameters
        ----------
        X : pandas.DataFrame
            Pre-release feature frame with the ``release_year`` column and,
            for purging, the ``title_key`` column.
        y : array-like of float
            Target on the modelling scale.

        Returns
        -------
        QuantileMLPRegressor
            The fitted estimator.
        """
        levels, index = self._grid()
        super().fit(X, y)
        self.levels_ = tuple(float(t) for t in levels)
        self.interval_index_ = index
        return self

    def predict_quantiles(self, X: pd.DataFrame) -> np.ndarray:
        """Quantiles of every row on the grid, shape (n_rows, n_levels)."""
        quantiles = super().predict(X)
        return quantiles.reshape(len(X), len(self.levels_))

    def predict_quantile_grid(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Grid levels and the increasing quantiles of each row.

        Returns
        -------
        levels : numpy.ndarray of shape (n_levels,)
            The grid levels.
        quantiles : numpy.ndarray of shape (n_rows, n_levels)
            Quantiles on the modelling scale, increasing within each row.
        """
        return np.asarray(self.levels_, dtype=np.float64), self.predict_quantiles(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Median of the predictive distribution on the modelling scale."""
        return self.predict_quantiles(X)[:, self.interval_index_[1]]

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Bounds of the central interval on the modelling scale."""
        quantiles = self.predict_quantiles(X)
        lower, _, upper = self.interval_index_
        return quantiles[:, lower], quantiles[:, upper]
