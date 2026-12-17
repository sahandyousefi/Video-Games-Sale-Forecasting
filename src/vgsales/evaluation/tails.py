r"""Comparison of tail models on the validation years of every fold.

The conformal predictive distribution fits a generalized Pareto tail to its
largest calibration scores (:mod:`vgsales.models.tail`), and the exponential
tail is its special case :math:`\xi = 0` fitted to the same scores. Both are
compared on the scores :math:`e_i` of the validation releases of each
expanding-window fold, which neither has seen, in two ways.

**High quantiles.** Each tail gives a quantile :math:`q_\tau` of the scores at
levels beyond its threshold. Over the :math:`N` validation releases of all
folds, the number of scores above their quantile is compared with its
expectation :math:`N (1 - \tau)` by the exact two-sided binomial test, the
backtest of McNeil and Frey (2000), and the quantiles are scored by the mean
pinball loss

.. math::

    \rho_\tau(e_i - q_\tau) = (e_i - q_\tau)(\tau - \mathbf{1}\{e_i < q_\tau\}),

which is proper for the quantile. The test treats releases as independent, while
the releases of one year share market conditions.

**Events beyond the largest score.** The tail model sets the probability of
selling more than a volume :math:`t` only for the releases whose score at
:math:`t` exceeds the largest calibration score. For these releases the observed
number of events is compared with the sum of their probabilities under the
generalized Pareto tail, the exponential tail and the constant :math:`1 / (2 (n
+ 1))` that applies without a tail model. Every such probability is below
:math:`1 / (n + 1)`, so the Brier score of all releases hardly depends on the
tail, and the sums show what it changes.

A shift of the scores between the calibration and the validation years moves the
exceedances of both tails together. It is visible as counts that differ from
their expectation in the same direction at every level.

References
----------
McNeil, A. J. and Frey, R. (2000). Estimation of tail-related risk measures for
heteroscedastic financial time series: an extreme value approach. Journal of
Empirical Finance, 7(3-4), 271-300.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor

from vgsales.evaluation.cv import FOLD_COLUMN
from vgsales.evaluation.intervals import pinball_loss
from vgsales.models.conformal_distribution import ConformalDistributionRegressor
from vgsales.models.tail import EXPONENTIAL, PARETO, TAIL_MODELS, ParetoTail

TAIL_LEVELS: Final = (0.95, 0.99, 0.995, 0.999)
CONSTANT: Final = "constant"


@dataclass(frozen=True)
class FoldTail:
    """Tail of one fold with the validation scores it is compared on.

    Attributes
    ----------
    fold : int
        Fold number.
    tail : ParetoTail
        Tail fitted to the calibration scores of the fold.
    scores : numpy.ndarray of shape (n_val,)
        Standardized scores of the validation releases.
    volume_scores : numpy.ndarray of shape (n_val, n_thresholds)
        Scores that each validation release would have at each volume.
    events : numpy.ndarray of shape (n_val, n_thresholds)
        True where the sales of the release exceed the volume.
    floored_share : float
        Share of the excesses whose predicted scale lies at its floor.
    """

    fold: int
    tail: ParetoTail
    scores: np.ndarray
    volume_scores: np.ndarray
    events: np.ndarray
    floored_share: float = float("nan")


def fold_tail(
    fold: int,
    model: BaseEstimator,
    X: pd.DataFrame,
    y: np.ndarray,
    thresholds: Sequence[float],
) -> FoldTail | None:
    """Collect the tail and the validation scores of a fitted model.

    Parameters
    ----------
    fold : int
        Fold number.
    model : estimator
        Fitted interval model on the ``log1p`` scale, bare or wrapped by
        :func:`vgsales.models.target.with_target_transform`.
    X : pandas.DataFrame
        Validation rows.
    y : numpy.ndarray
        Their observed sales in millions of units.
    thresholds : sequence of float
        Volumes in millions of units.

    Returns
    -------
    FoldTail or None
        None when the model is no conformal predictive distribution or has no
        tail model.
    """
    inner = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    if not isinstance(inner, ConformalDistributionRegressor) or inner.tail_ is None:
        return None
    volumes = np.asarray(thresholds, dtype=np.float64)
    points = np.column_stack(
        [np.log1p(y), np.tile(np.log1p(volumes), (len(X), 1))],
    )
    scores = inner.standardize(X, points)
    return FoldTail(
        fold=fold,
        tail=inner.tail_,
        scores=scores[:, 0],
        volume_scores=scores[:, 1:],
        events=y[:, None] > volumes,
        floored_share=inner.tail_floored_share_,
    )


def _tail_models(tail: ParetoTail) -> dict[str, ParetoTail]:
    return {PARETO: tail, EXPONENTIAL: tail.exponential()}


@dataclass(frozen=True)
class TailEvaluation:
    """Tail models of every fold of one predictive distribution.

    Attributes
    ----------
    folds : tuple of FoldTail
        Tails and validation scores in fold order.
    thresholds : tuple of float
        Volumes in millions of units.
    """

    folds: tuple[FoldTail, ...]
    thresholds: tuple[float, ...]

    def fits(self) -> pd.DataFrame:
        """Estimates of every fold.

        Returns
        -------
        pandas.DataFrame
            One row per fold with the column ``fold``, the fields of
            :meth:`vgsales.models.tail.ParetoTail.to_dict` and
            ``floored_share``.
        """
        return pd.DataFrame(
            [
                {
                    FOLD_COLUMN: part.fold,
                    **part.tail.to_dict(),
                    "floored_share": part.floored_share,
                }
                for part in self.folds
            ]
        )

    def quantile_backtests(self, levels: Sequence[float] = TAIL_LEVELS) -> pd.DataFrame:
        """Exceedances and pinball loss of high quantiles of the scores.

        Parameters
        ----------
        levels : sequence of float, default :data:`TAIL_LEVELS`
            Levels beyond the threshold of every fold.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``level`` and ``tail``, with the number of validation
            releases ``n``, the ``expected`` and ``observed`` numbers of
            scores above the quantile of their fold, the two-sided binomial
            ``p_value`` and the mean ``pinball`` loss in units of the scores.
        """
        scores = np.concatenate([part.scores for part in self.folds])
        records = []
        for level in levels:
            for name in TAIL_MODELS:
                quantiles = np.concatenate(
                    [
                        np.full(
                            part.scores.size,
                            _tail_models(part.tail)[name].quantile(level),
                        )
                        for part in self.folds
                    ]
                )
                above = int((scores > quantiles).sum())
                records.append(
                    {
                        "level": level,
                        "tail": name,
                        "n": scores.size,
                        "expected": (1.0 - level) * scores.size,
                        "observed": above,
                        "p_value": float(
                            binomtest(above, scores.size, 1.0 - level).pvalue
                        ),
                        "pinball": pinball_loss(scores, quantiles, level),
                    }
                )
        return pd.DataFrame(records).set_index(["level", "tail"])

    def events_beyond_maximum(self) -> pd.DataFrame:
        """Events of the releases whose probability rests on the tail model.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``threshold``, with the number of validation releases
            ``n``, the number ``beyond`` whose score at the volume exceeds the
            largest calibration score of their fold, their ``observed``
            events, and the sums of their probabilities under the tail models
            and without one (:data:`CONSTANT`).
        """
        records = []
        for j, volume in enumerate(self.thresholds):
            record = {
                "threshold": volume,
                "n": sum(part.scores.size for part in self.folds),
                "beyond": 0,
                "observed": 0,
                **dict.fromkeys((*TAIL_MODELS, CONSTANT), 0.0),
            }
            for part in self.folds:
                points = part.volume_scores[:, j]
                beyond = points > part.tail.maximum
                record["beyond"] += int(beyond.sum())
                record["observed"] += int(part.events[beyond, j].sum())
                record[CONSTANT] += float(beyond.sum()) / (2.0 * (part.tail.n + 1.0))
                for name, tail in _tail_models(part.tail).items():
                    record[name] += float(tail.sf_beyond_maximum(points[beyond]).sum())
            records.append(record)
        return pd.DataFrame(records).set_index("threshold")
