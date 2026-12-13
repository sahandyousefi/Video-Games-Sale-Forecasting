r"""Mixture density network on entity embeddings.

A mixture density network (Bishop, 1994) maps the inputs of a release to
the parameters of a mixture of :math:`M` Gaussian components of
:math:`z = \log(1 + y)` (:mod:`vgsales.models.mixture`). The embeddings and
hidden layers of :mod:`vgsales.models.neural.mlp` feed an output layer with
:math:`3 M` units :math:`(a, b, c)`, from which

.. math::

    \pi_m(x) = \frac{e^{a_m(x)}}{\sum_{l} e^{a_l(x)}}, \qquad
    \mu_m(x) = b_m(x), \qquad
    \sigma_m(x) = \sigma_{\min} + \operatorname{softplus}\big(c_m(x)\big).

The softmax keeps the weights on the simplex and the softplus keeps the
scales positive. The floor :math:`\sigma_{\min}` stops a component from
collapsing onto a few training points, where the likelihood is unbounded.
The network is trained on the negative log-likelihood

.. math::

    \mathcal{L}(\theta) = -\frac{1}{n} \sum_{i=1}^{n} \log \sum_{m=1}^{M}
        \pi_m(x_i) \, \frac{1}{\sigma_m(x_i)}
        \phi\!\left(\frac{z_i - \mu_m(x_i)}{\sigma_m(x_i)}\right),

computed as a log-sum-exp over components. The logarithmic score is
proper, so the fitted mixture estimates the conditional distribution rather
than a point. With :math:`M = 1` the network is a heteroscedastic Gaussian
regression.

The biases of the output layer start at equal weights, means at the
quantiles :math:`(m - 1/2) / M` of the training target and scales at its
standard deviation, so training starts near the unconditional distribution
whatever the initial weights of the hidden layers. The number of epochs is
selected on the negative log-likelihood of the latest training years and the
network is refitted on all training rows, as for the point network
(:class:`vgsales.models.neural.regressor.EmbeddingMLPRegressor`).

Quantiles on the grid :math:`k / (K + 1)` are found by bisection of the
mixture distribution function (:func:`vgsales.models.mixture.mixture_quantiles`).
The median is the point prediction, and the bounds of the central
:math:`(1 - \alpha)` interval are read from the grid, which must contain the
levels :math:`\alpha / 2`, 1/2 and :math:`1 - \alpha / 2`.

PyTorch is an optional dependency (``pip install "vgsales[dl]"``).

References
----------
Bishop, C. M. (1994). Mixture density networks. Technical Report
NCRG/94/004, Aston University.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from numpy.typing import ArrayLike
from torch import nn

from vgsales.config import FeatureConfig
from vgsales.evaluation.probabilistic import quantile_grid
from vgsales.features.tabular import TabularEncoder
from vgsales.models.mixture import mixture_cdf, mixture_quantiles
from vgsales.models.neural.mlp import EntityEmbeddingMLP
from vgsales.models.neural.quantile import inverse_softplus
from vgsales.models.neural.regressor import EmbeddingMLPRegressor
from vgsales.models.quantile import grid_interval_index

N_PARAMETERS = 3
QUARTILES = (0.25, 0.5, 0.75)
_HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)


def mixture_nll(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean negative log-likelihood of a batch of Gaussian mixtures.

    Parameters
    ----------
    output : torch.Tensor of shape (n, 3, M)
        Log weights, means and scales of every row, as returned by
        :class:`MixtureDensityMLP`.
    target : torch.Tensor of shape (n,)
        Observed values.

    Returns
    -------
    torch.Tensor
        Scalar mean of :math:`-\\log f_i(z_i)`.
    """
    log_weights, means, scales = output.unbind(dim=1)
    standard = (target.unsqueeze(-1) - means) / scales
    log_density = -0.5 * standard**2 - torch.log(scales) - _HALF_LOG_TWO_PI
    return -torch.logsumexp(log_weights + log_density, dim=-1).mean()


class MixtureNLL:
    """Negative log-likelihood of a Gaussian mixture, as a training loss."""

    def __call__(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return mixture_nll(output, target)


class MixtureDensityMLP(EntityEmbeddingMLP):
    """Entity-embedding MLP whose outputs parameterize a Gaussian mixture.

    Parameters
    ----------
    cardinalities, n_numeric, hidden, dropout, embedding_dropout,
    max_embedding_dim, embedding_dims
        As for :class:`vgsales.models.neural.mlp.EntityEmbeddingMLP`.
    n_components : int, default 3
        Number :math:`M` of components, at least 1.
    min_scale : float, default 0.01
        Floor :math:`\\sigma_{\\min}` of the component scales, positive.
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
        n_components: int = 3,
        min_scale: float = 0.01,
    ) -> None:
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        if not min_scale > 0:
            raise ValueError("min_scale must be positive")
        super().__init__(
            cardinalities,
            n_numeric,
            hidden=hidden,
            dropout=dropout,
            embedding_dropout=embedding_dropout,
            max_embedding_dim=max_embedding_dim,
            embedding_dims=embedding_dims,
            n_outputs=N_PARAMETERS * n_components,
        )
        self.n_components = int(n_components)
        self.min_scale = float(min_scale)

    def forward(self, categorical: torch.Tensor, numeric: torch.Tensor) -> torch.Tensor:
        """Log weights, means and scales of a batch, shape (n, 3, M)."""
        raw = super().forward(categorical, numeric)
        raw = raw.reshape(-1, N_PARAMETERS, self.n_components)
        log_weights = torch.log_softmax(raw[:, 0], dim=-1)
        scales = self.min_scale + nn.functional.softplus(raw[:, 2])
        return torch.stack([log_weights, raw[:, 1], scales], dim=1)

    @torch.no_grad()
    def init_mixture(self, z: ArrayLike) -> None:
        """Set the output biases so that a zero hidden state fits ``z`` broadly.

        The weights start equal, the means at the quantiles
        :math:`(m - 1/2) / M` of ``z`` and the scales at its standard
        deviation, at least twice :math:`\\sigma_{\\min}`.

        Parameters
        ----------
        z : array-like of float
            Training target on the modelling scale.
        """
        values = np.asarray(z, dtype=np.float64)
        if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
            raise ValueError("z must be a non-empty vector of finite values")
        m = self.n_components
        means = np.quantile(values, (np.arange(m) + 0.5) / m)
        scale = max(float(values.std()), 2.0 * self.min_scale)
        raw_scale = inverse_softplus(np.array([scale - self.min_scale]))
        bias = np.concatenate([np.zeros(m), means, np.repeat(raw_scale, m)])
        self.head.bias.copy_(torch.as_tensor(bias, dtype=self.head.bias.dtype))


class MixtureMLPRegressor(EmbeddingMLPRegressor):
    """Mixture density network for the predictive distribution of ``log1p`` sales.

    Parameters
    ----------
    n_components : int, default 3
        Number :math:`M` of Gaussian components.
    min_scale : float, default 0.01
        Floor of the component scales on the modelling scale.
    n_levels : int, default 19
        Number :math:`K` of levels :math:`k / (K + 1)` at which quantiles are
        returned; the grid must contain :math:`\\alpha / 2`, 1/2 and
        :math:`1 - \\alpha / 2`.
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
    validation_nll_ : float
        Negative log-likelihood per row on the inner validation fold at the
        best epoch, NaN when early stopping did not run.
    encoder_, network_, history_, selection_history_, best_epoch_,
    early_stopping_years_
        As for :class:`vgsales.models.neural.regressor.EmbeddingMLPRegressor`.
    """

    def __init__(
        self,
        n_components: int = 3,
        min_scale: float = 0.01,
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
        self.n_components = n_components
        self.min_scale = min_scale
        self.n_levels = n_levels
        self.alpha = alpha

    def _grid(self) -> tuple[np.ndarray, tuple[int, int, int]]:
        index = grid_interval_index(self.n_levels, self.alpha)
        return np.asarray(quantile_grid(self.n_levels), dtype=np.float64), index

    def _make_network(
        self, encoder: TabularEncoder, z: np.ndarray
    ) -> MixtureDensityMLP:
        network = MixtureDensityMLP(
            encoder.cardinalities_,
            encoder.n_numeric_,
            hidden=tuple(self.hidden),
            dropout=self.dropout,
            embedding_dropout=self.embedding_dropout,
            max_embedding_dim=self.max_embedding_dim,
            n_components=self.n_components,
            min_scale=self.min_scale,
        )
        network.init_mixture(z)
        return network

    def _loss(self) -> MixtureNLL:
        return MixtureNLL()

    def _record_validation(self, loss: float) -> None:
        self.validation_nll_ = float(loss)

    def fit(self, X: pd.DataFrame, y: ArrayLike) -> MixtureMLPRegressor:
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
        MixtureMLPRegressor
            The fitted estimator.
        """
        levels, index = self._grid()
        super().fit(X, y)
        self.levels_ = tuple(float(t) for t in levels)
        self.interval_index_ = index
        return self

    def predict_mixture(
        self, X: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Weights, means and scales of every row, each of shape (n_rows, M).

        The weights are renormalized in double precision, so that every row
        sums to one exactly.
        """
        output = super().predict(X).reshape(len(X), N_PARAMETERS, self.n_components)
        weights = np.exp(output[:, 0])
        weights /= weights.sum(axis=1, keepdims=True)
        return weights, output[:, 1], output[:, 2]

    def predict_cdf(self, X: pd.DataFrame, z: ArrayLike) -> np.ndarray:
        """Mixture distribution function of every row at ``z``, the PIT of ``z``."""
        return mixture_cdf(z, *self.predict_mixture(X))

    def predict_quantile_grid(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Grid levels and the quantiles of each row by bisection.

        Returns
        -------
        levels : numpy.ndarray of shape (n_levels,)
            The grid levels.
        quantiles : numpy.ndarray of shape (n_rows, n_levels)
            Quantiles on the modelling scale, non-decreasing within each row.
        """
        levels = np.asarray(self.levels_, dtype=np.float64)
        return levels, mixture_quantiles(levels, *self.predict_mixture(X))

    def predict_quantiles(self, X: pd.DataFrame) -> np.ndarray:
        """Quantiles of every row on the grid, shape (n_rows, n_levels)."""
        return self.predict_quantile_grid(X)[1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Median of the predictive distribution on the modelling scale."""
        return self.predict_quantiles(X)[:, self.interval_index_[1]]

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Bounds of the central interval on the modelling scale."""
        quantiles = self.predict_quantiles(X)
        lower, _, upper = self.interval_index_
        return quantiles[:, lower], quantiles[:, upper]

    def interval_diagnostics(self, X: pd.DataFrame) -> dict[str, float]:
        """Training and shape diagnostics of the mixtures of the batch ``X``.

        Returns
        -------
        dict of str to float
            ``best_epoch``, the number of epochs of the kept network;
            ``validation_nll``, the negative log-likelihood per row of the
            inner validation fold, NaN without one; ``effective_components``,
            the mean over the rows of :math:`1 / \\sum_m \\pi_m^2`; and
            ``quartile_skewness``, the mean over the rows of
            :math:`(Q(3/4) + Q(1/4) - 2 Q(1/2)) / (Q(3/4) - Q(1/4))`, zero for
            a symmetric distribution.
        """
        weights, means, scales = self.predict_mixture(X)
        q1, q2, q3 = mixture_quantiles(QUARTILES, weights, means, scales).T
        return {
            "best_epoch": float(self.best_epoch_),
            "validation_nll": self.validation_nll_,
            "effective_components": float(np.mean(1.0 / (weights**2).sum(axis=1))),
            "quartile_skewness": float(np.mean((q3 + q1 - 2.0 * q2) / (q3 - q1))),
        }
