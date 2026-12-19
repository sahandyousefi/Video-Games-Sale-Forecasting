r"""Monte Carlo check of the finite-sample coverage of conformal intervals.

The coverage guarantees of :mod:`vgsales.models.conformal` and its variants
hold in finite samples under exchangeability of the calibration rows and the
forecast rows. ``vgsales intervals`` measures coverage on release years,
which are not exchangeable to an unknown degree, so a gap between nominal and
realized coverage there cannot be attributed to the method or to the data.
This module checks the implementations against the theory on data whose
generating process is known, and shows how each method behaves when the
residual scale of the forecast rows departs from that of the calibration
rows.

Static design
-------------
Each replication draws a proper training set, a calibration set and a test
set from

.. math::

    z = 1 + 0.8 x_1 - 0.4 x_2 + \sigma_g e^{h x_2} \varepsilon,

with :math:`x_1, x_2 \sim N(0, 1)`, a group :math:`g` drawn with shares
:math:`\pi_g` and residual scale :math:`\sigma_g`, heteroscedasticity
:math:`h`, and :math:`\varepsilon` standard normal or Student-t with
:math:`\nu` degrees of freedom scaled to unit variance. The calibration rows
carry the latest release years, so the estimators of :mod:`vgsales.models`
split the rows exactly as they do on the extract. Split, Mondrian (by
group) and normalized conformal intervals are fitted around a linear point
model on :math:`x_1`, :math:`x_2` and the group indicators; the normalized
method uses a linear scale model on the same inputs, which cannot represent
the exponential scale exactly. The split conformal predictive distribution
(:mod:`vgsales.models.conformal_distribution`) uses the same point and scale
models, with its central interval read at the levels :math:`\alpha / 2` and
:math:`1 - \alpha / 2` of the grid of ``n_levels`` levels. The test rows are
scored twice: as drawn (``exchangeable``), and with the residual scale
multiplied by a factor :math:`\lambda` (``scale_shift``), which breaks
exchangeability between the calibration and the test rows while leaving the
point model unchanged.

For :math:`n` exchangeable calibration rows with continuous scores, the
coverage of the split conformal interval conditional on the calibration set
follows :math:`\mathrm{Beta}(k, n + 1 - k)` with
:math:`k = \lceil (n + 1)(1 - \alpha) \rceil` (Vovk, 2012). Its expectation
:math:`k / (n + 1)` lies in :math:`[1 - \alpha, 1 - \alpha + 1 / (n + 1))`.
The coverage :math:`\hat C` measured on :math:`m` test rows is binomial given
the calibration set, so across replications

.. math::

    \operatorname{Var}(\hat C) = \operatorname{Var}(C)
        + \frac{E[C (1 - C)]}{m}, \qquad
    \operatorname{Var}(C) = \frac{a b}{(a + b)^2 (a + b + 1)}, \quad
    E[C (1 - C)] = \frac{a b}{(a + b)(a + b + 1)},

with :math:`a = k` and :math:`b = n + 1 - k`. The same holds for the
normalized method, whose scale model is fitted without the calibration rows,
and within each group of the Mondrian method that receives its own quantile,
with :math:`n_g` in place of :math:`n`. The central interval of the conformal
predictive distribution lies between the order statistics of ranks
:math:`k_l = \lfloor (n + 1)\alpha / 2 \rfloor` and
:math:`k_u = \lceil (n + 1)(1 - \alpha / 2) \rceil` of the signed scores,
so its coverage given the calibration set is a spacing of uniform order
statistics, :math:`\mathrm{Beta}(k_u - k_l, n + 1 - k_u + k_l)`, with
expectation :math:`(k_u - k_l) / (n + 1)`, and the formulas above apply with
:math:`a = k_u - k_l`. The simulation reports the mean coverage over
replications with its Monte Carlo standard error next to these expectations,
and the spread of the coverage next to its theoretical value.

The conformal predictive distribution also gives the randomized PIT of every
test row. Marginally over the calibration set it is uniform on exchangeable
rows. Given the calibration set, its distribution function deviates from the
identity by the error of the empirical distribution of :math:`n` scores, of
order :math:`n^{-1/2}`, so the Kolmogorov-Smirnov distance of the PIT values
of one replication combines that deviation with the sampling noise of the
:math:`m` test rows. The simulation reports this distance averaged over
replications and the PIT shares pooled over replications on equal bins,
which are uniform in expectation on exchangeable rows. A larger residual
scale of the test rows moves mass into the outer bins.

Sequential design
-----------------
Adaptive conformal inference (:mod:`vgsales.models.adaptive`) is checked on
a sequence of release years of ``n_per_year`` rows each, whose absolute
residuals are :math:`\sigma_t |\varepsilon|`. The calibration set of
forecast year :math:`t` holds the residuals of the ``calibration_years``
years before it, as when the point model is refitted every year. Under
``exchangeable`` the scale is constant; under ``scale_shift`` it grows by
the factor :math:`d` per year, :math:`\sigma_t = d^t`, so the calibration
residuals always lag behind the forecast year. Split conformal intervals
(step size zero) and adaptive intervals with the configured step sizes are
run on the same residuals with
:func:`vgsales.evaluation.adaptive.compare_adaptive`. The long-run bound of
Gibbs and Candès (2021) on the mean miscoverage holds for every sequence, so
the share of replications within it must be one; the simulation reports it
as a check of the implementation, next to the mean and the root mean square
deviation of the yearly coverage.

References
----------
Gibbs, I. and Candès, E. (2021). Adaptive conformal inference under
distribution shift. Advances in Neural Information Processing Systems 34.

Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J. and Wasserman, L.
(2018). Distribution-free predictive inference for regression. Journal of
the American Statistical Association, 113(523), 1094-1111.

Vovk, V. (2012). Conditional validity of inductive conformal predictors.
Proceedings of the Asian Conference on Machine Learning, PMLR 25, 475-490.

Vovk, V., Gammerman, A. and Shafer, G. (2005). Algorithmic Learning in a
Random World. Springer.

Vovk, V., Shen, J., Manokhin, V. and Xie, M. (2019). Nonparametric predictive
distributions based on conformal prediction. Machine Learning, 108(3),
445-474.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from scipy.stats import kstest, norm
from sklearn.base import BaseEstimator, RegressorMixin, clone

from vgsales.config import IDENTITY_LINK
from vgsales.data.temporal import RELEASE_YEAR
from vgsales.evaluation.adaptive import ConformalStep, compare_adaptive
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.conformal import SplitConformalRegressor, min_calibration_size
from vgsales.models.conformal_distribution import (
    ConformalDistributionRegressor,
    conformal_ranks,
)
from vgsales.models.mondrian import MondrianConformalRegressor
from vgsales.models.normalized import NormalizedConformalRegressor
from vgsales.models.quantile import grid_interval_index

EXCHANGEABLE: Final = "exchangeable"
SCALE_SHIFT: Final = "scale_shift"
SCENARIOS: Final = (EXCHANGEABLE, SCALE_SHIFT)
DISTRIBUTION: Final = "conformal_distribution"
STATIC_METHODS: Final = ("split", "mondrian", "normalized", DISTRIBUTION)
PIT_BINS: Final = 10
ALL_ROWS: Final = "all"
GROUP: Final = "group"
NUMERIC: Final = ("x1", "x2")
FIRST_YEAR: Final = 2000
TRAIN_YEARS: Final = 4
_MEAN: Final = (1.0, 0.8, -0.4)
_CONFIDENCE: Final = 0.95
STATIC_COLUMNS: Final = (
    "replication",
    "scenario",
    "method",
    "group",
    "n_test",
    "coverage",
    "width",
    "n_calibration",
    "pooled",
    "expected",
    "pit_ks",
)
SEQUENTIAL_COLUMNS: Final = (
    "replication",
    "scenario",
    "method",
    "gamma",
    "mean_coverage",
    "deviation",
    "bound",
    "rms_deviation",
    "mean_width_log",
    "n_unbounded",
    "n_empty",
)


def _positive_int(name: str, value: object, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _positive_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if not 0.0 < float(value) < math.inf:
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return float(value)


@dataclass(frozen=True)
class SimulationDesign:
    """Data-generating process of the coverage simulation.

    Parameters
    ----------
    n_train, n_calibration, n_test : int
        Rows of the proper training, calibration and test sets of the
        static design.
    group_scales : tuple of float
        Residual scale :math:`\\sigma_g` of each group.
    group_shares : tuple of float
        Probability :math:`\\pi_g` of each group; must sum to one.
    heteroscedasticity : float
        Coefficient :math:`h` of :math:`x_2` in the log residual scale.
    noise_df : float or None
        Degrees of freedom of the Student-t noise, above 2; None for
        Gaussian noise.
    shift : float
        Factor :math:`\\lambda` on the residual scale of the test rows in
        the ``scale_shift`` scenario of the static design.
    n_steps : int
        Forecast years of the sequential design.
    n_per_year : int
        Rows per release year of the sequential design.
    drift : float
        Yearly factor :math:`d` of the residual scale in the ``scale_shift``
        scenario of the sequential design.
    """

    n_train: int = 500
    n_calibration: int = 400
    n_test: int = 1000
    group_scales: tuple[float, ...] = (0.5, 1.0, 2.0)
    group_shares: tuple[float, ...] = (0.5, 0.3, 0.2)
    heteroscedasticity: float = 0.3
    noise_df: float | None = 5.0
    shift: float = 1.5
    n_steps: int = 20
    n_per_year: int = 100
    drift: float = 1.05

    def __post_init__(self) -> None:
        _positive_int("n_train", self.n_train, 10)
        _positive_int("n_calibration", self.n_calibration)
        _positive_int("n_test", self.n_test)
        _positive_int("n_steps", self.n_steps)
        _positive_int("n_per_year", self.n_per_year)
        scales = tuple(_positive_float("group_scales", s) for s in self.group_scales)
        shares = tuple(_positive_float("group_shares", p) for p in self.group_shares)
        if not scales or len(scales) != len(shares):
            raise ValueError("group_scales and group_shares need the same length >= 1")
        if not math.isclose(sum(shares), 1.0, abs_tol=1e-9):
            raise ValueError(f"group_shares must sum to one, got {sum(shares)}")
        object.__setattr__(self, "group_scales", scales)
        object.__setattr__(self, "group_shares", shares)
        h = self.heteroscedasticity
        if isinstance(h, bool) or not isinstance(h, int | float):
            raise TypeError(f"heteroscedasticity must be a number, got {h!r}")
        if not math.isfinite(h):
            raise ValueError("heteroscedasticity must be finite")
        if (
            self.noise_df is not None
            and _positive_float("noise_df", self.noise_df) <= 2
        ):
            raise ValueError(f"noise_df must exceed 2, got {self.noise_df}")
        _positive_float("shift", self.shift)
        _positive_float("drift", self.drift)

    @property
    def groups(self) -> tuple[str, ...]:
        """Labels of the groups, in the order of :attr:`group_scales`."""
        return tuple(f"group {k + 1}" for k in range(len(self.group_scales)))


class LinearDesignRegressor(RegressorMixin, BaseEstimator):
    """Least squares on :data:`NUMERIC` and indicators of the group column."""

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        numeric = X.loc[:, list(NUMERIC)].to_numpy(dtype=np.float64)
        groups = X[GROUP].to_numpy()
        dummies = (groups[:, None] == self.levels_[None, 1:]).astype(np.float64)
        return np.column_stack([np.ones(len(X)), numeric, dummies])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> LinearDesignRegressor:
        self.levels_ = np.unique(X[GROUP].to_numpy())
        self.coef_, *_ = np.linalg.lstsq(
            self._design(X), np.asarray(y, dtype=np.float64), rcond=None
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._design(X) @ self.coef_


def _noise(rng: np.random.Generator, size: int, df: float | None) -> np.ndarray:
    """Unit-variance Gaussian or Student-t draws."""
    if df is None:
        return rng.standard_normal(size)
    return rng.standard_t(df, size) * math.sqrt((df - 2.0) / df)


def _draw_rows(
    design: SimulationDesign, rng: np.random.Generator, n: int
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Inputs, mean and residual scale of ``n`` rows of the static design."""
    x = rng.standard_normal((n, len(NUMERIC)))
    shares = np.asarray(design.group_shares)
    codes = rng.choice(len(shares), size=n, p=shares / shares.sum())
    mean = _MEAN[0] + x @ np.asarray(_MEAN[1:])
    scale = np.asarray(design.group_scales)[codes] * np.exp(
        design.heteroscedasticity * x[:, 1]
    )
    frame = pd.DataFrame(x, columns=list(NUMERIC))
    frame[GROUP] = np.asarray(design.groups, dtype=object)[codes]
    return frame, mean, scale


def static_sample(
    design: SimulationDesign, rng: np.random.Generator, calibration_years: int
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, dict[str, np.ndarray]]:
    """Draw the fitting rows and the test rows of one replication.

    Parameters
    ----------
    design : SimulationDesign
        Data-generating process.
    rng : numpy.random.Generator
        Source of randomness.
    calibration_years : int
        Release years over which the calibration rows are spread; they
        follow :data:`TRAIN_YEARS` years of proper training rows.

    Returns
    -------
    X, z : pandas.DataFrame, numpy.ndarray
        Proper training and calibration rows with ``release_year`` and
        ``title_key``, and their target.
    X_test : pandas.DataFrame
        Test rows.
    z_test : dict of str to numpy.ndarray
        Target of the test rows under each scenario of :data:`SCENARIOS`,
        from the same noise draws.
    """
    _positive_int("calibration_years", calibration_years)
    n_fit = design.n_train + design.n_calibration
    X, mean, scale = _draw_rows(design, rng, n_fit)
    z = mean + scale * _noise(rng, n_fit, design.noise_df)
    years = np.concatenate(
        [
            FIRST_YEAR + np.arange(design.n_train) % TRAIN_YEARS,
            FIRST_YEAR
            + TRAIN_YEARS
            + np.arange(design.n_calibration) % calibration_years,
        ]
    )
    X[RELEASE_YEAR] = years
    X[GROUP_COLUMN] = [f"title {i}" for i in range(n_fit)]
    X_test, mean_test, scale_test = _draw_rows(design, rng, design.n_test)
    noise = _noise(rng, design.n_test, design.noise_df)
    z_test = {
        EXCHANGEABLE: mean_test + scale_test * noise,
        SCALE_SHIFT: mean_test + design.shift * scale_test * noise,
    }
    return X, z, X_test, z_test


def _coverage_rank(n: int, alpha: float, central: bool) -> int:
    """Number :math:`a` of rank gaps between the interval bounds."""
    if central:
        low, high = conformal_ranks(n, (alpha / 2.0, 1.0 - alpha / 2.0))
        return int(high - low)
    return math.ceil(round((n + 1) * (1.0 - alpha), 9))


def expected_coverage(n: int, alpha: float, central: bool = False) -> float:
    """Expected coverage :math:`a / (n + 1)` of a split conformal interval.

    Parameters
    ----------
    n : int
        Calibration rows.
    alpha : float
        Nominal miscoverage.
    central : bool, default False
        False for an interval of the absolute scores, with
        :math:`a = \\lceil (n + 1)(1 - \\alpha) \\rceil`; True for the
        central interval of the signed scores of a conformal predictive
        distribution, with :math:`a = k_u - k_l`.
    """
    return _coverage_rank(n, alpha, central) / (n + 1)


def coverage_sd(n: int, alpha: float, m: int, central: bool = False) -> float:
    """Standard deviation of the coverage on ``m`` test rows across replications.

    Parameters
    ----------
    n : int
        Calibration rows.
    alpha : float
        Nominal miscoverage.
    m : int
        Test rows on which the coverage is measured.
    central : bool, default False
        As for :func:`expected_coverage`.

    Returns
    -------
    float
        :math:`\\sqrt{\\operatorname{Var}(C) + E[C (1 - C)] / m}` for
        :math:`C \\sim \\mathrm{Beta}(a, n + 1 - a)`.
    """
    _positive_int("n", n)
    _positive_int("m", m)
    k = _coverage_rank(n, alpha, central)
    if k > n:
        raise ValueError(f"{n} calibration rows are too few for alpha={alpha}")
    a, b = float(k), float(n + 1 - k)
    total = a + b
    within = a * b / (total * (total + 1.0))
    return math.sqrt(within / total + within / m)


def _static_models(
    alpha: float,
    calibration_years: int,
    min_group_size: int,
    scale_folds: int | None,
    scale_floor: float,
    scale_link: str,
    n_levels: int,
) -> dict[str, BaseEstimator]:
    point = LinearDesignRegressor()
    return {
        "split": SplitConformalRegressor(
            point, alpha=alpha, calibration_years=calibration_years
        ),
        "mondrian": MondrianConformalRegressor(
            point,
            alpha=alpha,
            calibration_years=calibration_years,
            by=(GROUP,),
            min_group_size=min_group_size,
        ),
        "normalized": NormalizedConformalRegressor(
            point,
            LinearDesignRegressor(),
            alpha=alpha,
            calibration_years=calibration_years,
            scale_folds=scale_folds,
            scale_floor=scale_floor,
            scale_link=scale_link,
        ),
        DISTRIBUTION: ConformalDistributionRegressor(
            point,
            LinearDesignRegressor(),
            n_levels=n_levels,
            alpha=alpha,
            calibration_years=calibration_years,
            scale_folds=scale_folds,
            scale_floor=scale_floor,
            scale_link=scale_link,
        ),
    }


def _group_calibration(
    name: str, model: BaseEstimator, groups: Sequence[str]
) -> dict[str, tuple[int, bool]]:
    """Calibration rows behind the quantile of each group, and whether it is pooled."""
    pooled_n = int(model.n_calibration_)
    if name != "mondrian":
        return dict.fromkeys(groups, (pooled_n, False))
    out = {}
    for group in groups:
        own = group in model.group_quantiles_.index
        size = int(model.group_sizes_.get(group, 0)) if own else pooled_n
        out[group] = (size, not own)
    return out


def _static_rows(
    replication: int,
    name: str,
    model: BaseEstimator,
    X_test: pd.DataFrame,
    z_test: dict[str, np.ndarray],
    design: SimulationDesign,
    alpha: float,
    pit: dict[str, np.ndarray] | None = None,
) -> list[dict[str, object]]:
    lower, upper = model.predict_interval(X_test)
    width = upper - lower
    labels = X_test[GROUP].to_numpy()
    calibration = _group_calibration(name, model, design.groups)
    n_all = int(model.n_calibration_)
    rows = []
    for scenario, z in z_test.items():
        covered = (z >= lower) & (z <= upper)
        exchangeable = scenario == EXCHANGEABLE
        mondrian_expected = math.nan
        if exchangeable and name == "mondrian":
            own = [not calibration[g][1] for g in design.groups]
            if all(own):
                mondrian_expected = sum(
                    share * expected_coverage(calibration[g][0], alpha)
                    for share, g in zip(design.group_shares, design.groups, strict=True)
                )
        expected_all = (
            expected_coverage(n_all, alpha, central=name == DISTRIBUTION)
            if exchangeable and name != "mondrian"
            else mondrian_expected
        )
        pit_ks = (
            float(kstest(pit[scenario], "uniform").statistic)
            if pit is not None
            else math.nan
        )
        rows.append(
            {
                "replication": replication,
                "scenario": scenario,
                "method": name,
                "group": ALL_ROWS,
                "n_test": int(covered.size),
                "coverage": float(covered.mean()),
                "width": float(width.mean()),
                "n_calibration": n_all,
                "pooled": False,
                "expected": expected_all,
                "pit_ks": pit_ks,
            }
        )
        for group in design.groups:
            mask = labels == group
            if not mask.any():
                continue
            size, pooled = calibration[group]
            expected = (
                expected_coverage(size, alpha)
                if exchangeable and name == "mondrian" and not pooled
                else math.nan
            )
            rows.append(
                {
                    "replication": replication,
                    "scenario": scenario,
                    "method": name,
                    "group": group,
                    "n_test": int(mask.sum()),
                    "coverage": float(covered[mask].mean()),
                    "width": float(width[mask].mean()),
                    "n_calibration": size,
                    "pooled": pooled,
                    "expected": expected,
                    "pit_ks": math.nan,
                }
            )
    return rows


def sequential_steps(
    design: SimulationDesign,
    rng: np.random.Generator,
    calibration_years: int,
    scenario: str,
) -> list[ConformalStep]:
    """Calibration scores and forecast residuals of the sequential design.

    Parameters
    ----------
    design : SimulationDesign
        Data-generating process.
    rng : numpy.random.Generator
        Source of randomness.
    calibration_years : int
        Years before each forecast year whose residuals form its
        calibration scores.
    scenario : str
        One of :data:`SCENARIOS`.

    Returns
    -------
    list of ConformalStep
        One step per forecast year, in order.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}, got {scenario!r}")
    _positive_int("calibration_years", calibration_years)
    n_years = calibration_years + design.n_steps
    drift = design.drift if scenario == SCALE_SHIFT else 1.0
    scale = drift ** np.arange(n_years)
    noise = _noise(rng, n_years * design.n_per_year, design.noise_df)
    residuals = np.abs(noise.reshape(n_years, design.n_per_year)) * scale[:, None]
    steps = []
    zeros = np.zeros(design.n_per_year)
    for t in range(design.n_steps):
        year = FIRST_YEAR + calibration_years + t
        steps.append(
            ConformalStep(
                fold=t,
                val_years=(year, year),
                calibration_years=(year - calibration_years, year - 1),
                n_train=0,
                scores=residuals[t : t + calibration_years].ravel(),
                residuals=residuals[t + calibration_years],
                index=pd.RangeIndex(design.n_per_year),
                y_true=zeros,
                center=zeros,
            )
        )
    return steps


def _sequential_rows(
    replication: int,
    scenario: str,
    steps: Sequence[ConformalStep],
    alpha: float,
    gammas: Sequence[float],
) -> tuple[list[dict[str, object]], list[pd.DataFrame]]:
    results = compare_adaptive(steps, alpha, gammas)
    rows, paths = [], []
    for name, result in results.items():
        summary = result.summary()
        rows.append(
            {
                "replication": replication,
                "scenario": scenario,
                "method": name,
                **{key: summary[key] for key in SEQUENTIAL_COLUMNS[3:]},
            }
        )
        path = result.per_step.loc[:, ["fold", "coverage", "level"]].copy()
        path.insert(0, "method", name)
        path.insert(0, "scenario", scenario)
        paths.append(path)
    return rows, paths


def _mean_with_ci(values: pd.Series) -> dict[str, float]:
    n = int(values.size)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if n > 1 else math.nan
    se = sd / math.sqrt(n) if n > 1 else math.nan
    z = float(norm.ppf(0.5 + _CONFIDENCE / 2))
    return {
        "n_replications": n,
        "coverage": mean,
        "se": se,
        "low": mean - z * se,
        "high": mean + z * se,
        "sd": sd,
    }


@dataclass(frozen=True)
class CoverageSimulation:
    """Results of :func:`simulate_coverage`.

    Attributes
    ----------
    design : SimulationDesign
        Data-generating process.
    alpha : float
        Nominal miscoverage.
    calibration_years : int
        Release years of the calibration set.
    gammas : tuple of float
        Positive step sizes of adaptive conformal inference.
    static : pandas.DataFrame
        One row per replication, scenario, static method and group (with
        ``all`` for all test rows), with the columns of
        :data:`STATIC_COLUMNS`.
    sequential : pandas.DataFrame
        One row per replication, scenario and sequential method, with the
        columns of :data:`SEQUENTIAL_COLUMNS`.
    paths : pandas.DataFrame
        Coverage and working level of every forecast year, averaged over
        replications, by scenario and sequential method.
    pit : pandas.DataFrame
        Counts of the randomized PIT values of the conformal predictive
        distribution in :data:`PIT_BINS` equal bins, pooled over
        replications, with the columns ``scenario``, ``low``, ``high`` and
        ``count``.
    """

    design: SimulationDesign
    alpha: float
    calibration_years: int
    gammas: tuple[float, ...]
    static: pd.DataFrame
    sequential: pd.DataFrame
    paths: pd.DataFrame
    pit: pd.DataFrame

    @property
    def n_replications(self) -> int:
        """Number of replications."""
        return int(self.static["replication"].nunique())

    def static_summary(self) -> pd.DataFrame:
        """Coverage of the static methods over replications.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``scenario``, ``method`` and ``group``, with the mean
            coverage, its Monte Carlo standard error and 95% interval, the
            spread across replications, the expected coverage
            :math:`k / (n + 1)` averaged over the replications where it
            applies, its theoretical spread (split, normalized and
            conformal distribution rows of all groups only), the mean number
            of calibration rows behind the quantile, the share of
            replications below the nominal level, the share with a pooled
            quantile and the mean width.
        """
        nominal = 1.0 - self.alpha
        records = []
        keys = ["scenario", "method", "group"]
        for key, frame in self.static.groupby(keys, sort=False):
            record = dict(zip(keys, key, strict=True))
            record.update(_mean_with_ci(frame["coverage"]))
            expected = frame["expected"].dropna()
            record["expected"] = float(expected.mean()) if len(expected) else math.nan
            theory = math.nan
            if (
                record["scenario"] == EXCHANGEABLE
                and record["method"] != "mondrian"
                and record["group"] == ALL_ROWS
            ):
                theory = coverage_sd(
                    int(frame["n_calibration"].iloc[0]),
                    self.alpha,
                    int(frame["n_test"].iloc[0]),
                    central=record["method"] == DISTRIBUTION,
                )
            record["expected_sd"] = theory
            record["n_calibration"] = float(frame["n_calibration"].mean())
            record["below_nominal"] = float((frame["coverage"] < nominal).mean())
            record["pooled_share"] = float(frame["pooled"].mean())
            record["width"] = float(frame["width"].mean())
            records.append(record)
        labels = (*SCENARIOS, *STATIC_METHODS, ALL_ROWS, *self.design.groups)
        rank = {label: position for position, label in enumerate(labels)}
        table = pd.DataFrame.from_records(records)
        table = table.sort_values(keys, key=lambda column: column.map(rank))
        return table.set_index(keys)

    def pit_summary(self) -> pd.DataFrame:
        """PIT of the conformal predictive distribution over replications.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``scenario``, with the shares of the PIT values pooled
            over replications in the bins of :attr:`pit`, labelled by their
            range, the largest absolute deviation of a share from
            ``1 / PIT_BINS`` (``max_deviation``), and the Kolmogorov-Smirnov
            distance of the PIT values of one replication from the uniform,
            averaged over replications (``ks_mean``).
        """
        rows = self.static[
            (self.static["method"] == DISTRIBUTION) & (self.static["group"] == ALL_ROWS)
        ]
        records = []
        for scenario in SCENARIOS:
            counts = self.pit[self.pit["scenario"] == scenario]
            if counts.empty:
                continue
            shares = counts["count"].to_numpy(dtype=np.float64)
            shares = shares / shares.sum()
            labels = [
                f"[{low:g}, {high:g}{']' if high == 1.0 else ')'}"
                for low, high in zip(counts["low"], counts["high"], strict=True)
            ]
            record: dict[str, object] = {"scenario": scenario}
            record.update(zip(labels, shares, strict=True))
            record["max_deviation"] = float(np.abs(shares - 1.0 / shares.size).max())
            ks = rows.loc[rows["scenario"] == scenario, "pit_ks"]
            record["ks_mean"] = float(ks.mean())
            records.append(record)
        return pd.DataFrame.from_records(records).set_index("scenario")

    def sequential_summary(self) -> pd.DataFrame:
        """Long-run coverage of split and adaptive intervals over replications.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``scenario`` and ``method``, with the step size, the
            mean of the yearly coverage averaged over replications with its
            Monte Carlo standard error and 95% interval, the expected
            coverage of split intervals on exchangeable data, the mean
            deviation of the mean miscoverage from ``alpha`` and the bound
            on it, the share of replications within the bound, the mean
            root mean square deviation of the yearly coverage, the mean
            width of the bounded intervals and the share of unbounded and of
            empty years.
        """
        n_calibration = self.calibration_years * self.design.n_per_year
        records = []
        keys = ["scenario", "method"]
        for key, frame in self.sequential.groupby(keys, sort=False):
            record = dict(zip(keys, key, strict=True))
            record["gamma"] = float(frame["gamma"].iloc[0])
            record.update(_mean_with_ci(frame["mean_coverage"]))
            record["expected"] = (
                expected_coverage(n_calibration, self.alpha)
                if record["scenario"] == EXCHANGEABLE and record["gamma"] == 0.0
                else math.nan
            )
            record["deviation"] = float(frame["deviation"].mean())
            record["bound"] = float(frame["bound"].iloc[0])
            record["within_bound"] = float(
                (frame["deviation"] <= frame["bound"] + 1e-12).mean()
            )
            record["rms_deviation"] = float(frame["rms_deviation"].mean())
            finite = frame["mean_width_log"].replace(math.inf, np.nan).dropna()
            record["width_log"] = float(finite.mean()) if len(finite) else math.inf
            steps = self.design.n_steps * len(frame)
            record["unbounded_share"] = float(frame["n_unbounded"].sum() / steps)
            record["empty_share"] = float(frame["n_empty"].sum() / steps)
            records.append(record)
        return pd.DataFrame.from_records(records).set_index(keys)


def simulate_coverage(
    design: SimulationDesign | None = None,
    *,
    alpha: float = 0.1,
    calibration_years: int = 2,
    n_replications: int = 200,
    gammas: Sequence[float] = (0.1, 0.25, 0.5),
    min_group_size: int = 50,
    scale_folds: int | None = 3,
    scale_floor: float = 0.05,
    scale_link: str = IDENTITY_LINK,
    n_levels: int = 19,
    seed: int = 0,
) -> CoverageSimulation:
    """Simulate the coverage of the conformal methods in both designs.

    Parameters
    ----------
    design : SimulationDesign, optional
        Data-generating process; the defaults of :class:`SimulationDesign`
        when None.
    alpha : float, default 0.1
        Nominal miscoverage.
    calibration_years : int, default 2
        Release years of the calibration set in the static design, and years
        of residuals behind each forecast year in the sequential design.
    n_replications : int, default 200
        Independent replications of both designs.
    gammas : sequence of float, default (0.1, 0.25, 0.5)
        Positive step sizes of adaptive conformal inference.
    min_group_size : int, default 50
        Minimum calibration rows of a Mondrian group with its own quantile.
    scale_folds : int or None, default 3
        Cross-fitting folds of the scale target of the normalized method.
    scale_floor : float, default 0.05
        Floor of the normalized scale as a fraction of the mean absolute
        residual.
    scale_link : {"identity", "log"}, default "identity"
        Link of the scale model of the normalized method and of the conformal
        predictive distribution.
    n_levels : int, default 19
        Levels :math:`k / (K + 1)` of the grid of the conformal predictive
        distribution, which must contain the bounds of the central interval.
    seed : int, default 0
        Seed of the random draws; replication ``r`` uses its own stream, so
        results do not depend on the order of the replications.

    Returns
    -------
    CoverageSimulation
        Per-replication results and their summaries.

    Raises
    ------
    ValueError
        If the calibration sets are too small for ``alpha`` or a parameter
        is out of range.
    """
    design = design or SimulationDesign()
    if isinstance(alpha, bool) or not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha}")
    alpha = float(alpha)
    _positive_int("calibration_years", calibration_years)
    _positive_int("n_replications", n_replications)
    needed = min_calibration_size(alpha)
    for label, n in (
        ("n_calibration", design.n_calibration),
        ("calibration_years * n_per_year", calibration_years * design.n_per_year),
    ):
        if n < needed:
            raise ValueError(f"{label} = {n} is below {needed} rows for alpha={alpha}")
    grid_interval_index(n_levels, alpha)
    if design.n_calibration < n_levels:
        raise ValueError(
            f"n_calibration = {design.n_calibration} is below the {n_levels} "
            "rows of the grid of the conformal predictive distribution"
        )
    steps_gammas = tuple(float(g) for g in gammas)
    models = _static_models(
        alpha,
        calibration_years,
        min_group_size,
        scale_folds,
        scale_floor,
        scale_link,
        n_levels,
    )
    static_rows: list[dict[str, object]] = []
    sequential_rows: list[dict[str, object]] = []
    paths: list[pd.DataFrame] = []
    pit_counts = {s: np.zeros(PIT_BINS, dtype=np.int64) for s in SCENARIOS}
    streams = np.random.SeedSequence(seed).spawn(n_replications)
    for replication, stream in enumerate(streams):
        rng = np.random.default_rng(stream)
        # The PIT draws come from a child stream, so that they leave the data
        # of the other methods unchanged.
        pit_seed = int(stream.spawn(1)[0].generate_state(1)[0])
        X, z, X_test, z_test = static_sample(design, rng, calibration_years)
        for name, template in models.items():
            model = clone(template)
            if name == DISTRIBUTION:
                model.set_params(random_state=pit_seed)
            model.fit(X, z)
            pit = None
            if name == DISTRIBUTION:
                pit = {
                    scenario: model.predict_pit(X_test, values)
                    for scenario, values in z_test.items()
                }
                for scenario, values in pit.items():
                    bins = np.minimum((values * PIT_BINS).astype(int), PIT_BINS - 1)
                    pit_counts[scenario] += np.bincount(bins, minlength=PIT_BINS)
            static_rows += _static_rows(
                replication, name, model, X_test, z_test, design, alpha, pit
            )
        for scenario in SCENARIOS:
            steps = sequential_steps(design, rng, calibration_years, scenario)
            rows, frames = _sequential_rows(
                replication, scenario, steps, alpha, steps_gammas
            )
            sequential_rows += rows
            paths += frames
    path_table = (
        pd.concat(paths, ignore_index=True)
        .groupby(["scenario", "method", "fold"], sort=False)[["coverage", "level"]]
        .mean()
        .reset_index()
    )
    return CoverageSimulation(
        design=design,
        alpha=alpha,
        calibration_years=calibration_years,
        gammas=steps_gammas,
        static=pd.DataFrame(static_rows, columns=list(STATIC_COLUMNS)),
        sequential=pd.DataFrame(sequential_rows, columns=list(SEQUENTIAL_COLUMNS)),
        paths=path_table,
        pit=_pit_table(pit_counts),
    )


def _pit_table(counts: dict[str, np.ndarray]) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, PIT_BINS + 1)
    records = [
        {
            "scenario": scenario,
            "low": float(edges[b]),
            "high": float(edges[b + 1]),
            "count": int(values[b]),
        }
        for scenario, values in counts.items()
        for b in range(PIT_BINS)
    ]
    return pd.DataFrame.from_records(records)
