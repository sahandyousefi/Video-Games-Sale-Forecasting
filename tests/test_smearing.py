import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from vgsales.config import load_config
from vgsales.data.splits import ExpandingWindowSplit
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import prepare_dataset
from vgsales.evaluation.cv import cross_validate
from vgsales.evaluation.retransform import (
    FACTOR_COLUMN,
    NAIVE,
    SMEARING,
    TABLE_COLUMNS,
    compare_retransformations,
    retransformation_table,
)
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.registry import make_model
from vgsales.models.target import (
    SmearedTargetRegressor,
    smearing_factor,
    with_target_transform,
)


class OnX(RegressorMixin, BaseEstimator):
    """Linear regression on ``x`` that records the years it was fitted on."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight=None) -> "OnX":
        self.model_ = LinearRegression().fit(X[["x"]], y, sample_weight=sample_weight)
        self.years_ = (int(X["release_year"].min()), int(X["release_year"].max()))
        self.n_weights_ = None if sample_weight is None else len(sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[["x"]])


def make_frame(n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x": x,
            "release_year": rng.integers(2000, 2010, size=n),
            GROUP_COLUMN: [f"title {i}" for i in range(n)],
        }
    )
    z = 0.5 + 0.4 * x + rng.normal(scale=0.6, size=n)
    return frame, np.expm1(np.clip(z, 0.0, None))


def test_smearing_factor_is_mean_of_exponentiated_residuals() -> None:
    residuals = np.array([-0.5, 0.0, 0.25, 1.0])
    assert smearing_factor(residuals) == pytest.approx(np.mean(np.exp(residuals)))
    assert smearing_factor(np.zeros(5)) == 1.0
    with pytest.raises(ValueError, match="empty"):
        smearing_factor([])
    with pytest.raises(ValueError, match="finite"):
        smearing_factor([0.1, np.inf])


def test_in_sample_smearing_of_a_constant_model_recovers_the_mean() -> None:
    X, y = make_frame()
    model = SmearedTargetRegressor(DummyRegressor(), validation_years=None).fit(X, y)
    assert model.n_smearing_ == len(y)
    # exp(mean z) * mean(exp(z - mean z)) - 1 equals the sample mean of y.
    assert model.predict(X.iloc[:3]) == pytest.approx(np.full(3, y.mean()))
    assert (model.predict_naive(X) < y.mean()).all()


def test_naive_forecasts_match_the_plain_transform() -> None:
    X, y = make_frame()
    smeared = SmearedTargetRegressor(OnX(), validation_years=2).fit(X, y)
    plain = TransformedTargetRegressor(
        regressor=OnX(), func=np.log1p, inverse_func=np.expm1
    ).fit(X, y)
    assert smeared.predict_naive(X) == pytest.approx(plain.predict(X))
    expected = (1.0 + plain.predict(X)) * smeared.smearing_factor_ - 1.0
    assert smeared.predict(X) == pytest.approx(expected)


def test_out_of_sample_factor_uses_the_latest_years_and_refits_on_all() -> None:
    X, y = make_frame()
    model = SmearedTargetRegressor(OnX(), validation_years=2).fit(X, y)
    latest = X["release_year"] >= 2008
    first = OnX().fit(X.loc[~latest], np.log1p(y[~latest.to_numpy()]))
    residuals = np.log1p(y[latest.to_numpy()]) - first.predict(X.loc[latest])
    assert model.n_smearing_ == int(latest.sum())
    assert model.smearing_factor_ == pytest.approx(np.mean(np.exp(residuals)))
    assert model.regressor_.years_ == (2000, 2009)


def test_titles_are_purged_from_the_earlier_fit() -> None:
    X, y = make_frame()
    X.loc[X.index[:5], GROUP_COLUMN] = "ported title"
    X.loc[X.index[0], "release_year"] = 2009
    model = SmearedTargetRegressor(OnX(), validation_years=2).fit(X, y)
    latest = (X["release_year"] >= 2008).to_numpy()
    earlier = ~latest & (X[GROUP_COLUMN] != "ported title").to_numpy()
    first = OnX().fit(X.loc[earlier], np.log1p(y[earlier]))
    residuals = np.log1p(y[latest]) - first.predict(X.loc[latest])
    assert model.n_smearing_ == int(latest.sum())
    assert model.smearing_factor_ == pytest.approx(np.mean(np.exp(residuals)))
    with pytest.raises(ValueError, match="calibration set"):
        SmearedTargetRegressor(OnX(), validation_years=20).fit(X, y)


def test_row_aligned_fit_params_are_subset_for_the_earlier_fit() -> None:
    X, y = make_frame()
    weights = np.linspace(0.5, 1.5, len(y))
    model = SmearedTargetRegressor(OnX(), validation_years=2)
    model.fit(X, y, sample_weight=weights)
    assert model.regressor_.n_weights_ == len(y)


def test_estimator_clones_with_its_parameters() -> None:
    model = SmearedTargetRegressor(OnX(), validation_years=3)
    params = clone(model).get_params(deep=False)
    assert params["validation_years"] == 3
    assert isinstance(params["regressor"], OnX)
    with pytest.raises(ValueError, match="positive integer"):
        SmearedTargetRegressor(OnX(), validation_years=0).fit(*make_frame())


def test_with_target_transform_selects_the_retransformation() -> None:
    naive = with_target_transform(OnX(), "log1p")
    smeared = with_target_transform(
        OnX(), "log1p", retransform="smearing", smearing_years=None
    )
    assert type(naive) is TransformedTargetRegressor
    assert isinstance(smeared, SmearedTargetRegressor)
    assert smeared.validation_years is None
    with pytest.raises(ValueError, match="log1p transform only"):
        with_target_transform(OnX(), "identity", retransform="smearing")
    with pytest.raises(ValueError, match="retransform must be one of"):
        with_target_transform(OnX(), "log1p", retransform="mean")


@pytest.fixture(scope="module")
def development() -> tuple[pd.DataFrame, np.ndarray, ExpandingWindowSplit]:
    config = load_config()
    raw = make_synthetic(SyntheticSpec(n_titles=1500), seed=config.seed)
    X, y = prepare_dataset(raw, config).development()
    cv = ExpandingWindowSplit.from_config(config.split, group_column=GROUP_COLUMN)
    return X, y, cv


def test_retransformations_share_folds_and_fits(development) -> None:
    X, y, cv = development
    ridge = make_model("ridge", load_config())
    results = compare_retransformations(ridge, X, y, cv)
    naive, smeared = results[NAIVE], results[SMEARING]
    reference = cross_validate(ridge, X, y, cv)
    assert naive.predictions["y_pred"].to_numpy() == pytest.approx(
        reference.predictions["y_pred"].to_numpy()
    )
    factors = smeared.per_fold[FACTOR_COLUMN].to_numpy()
    assert np.isfinite(factors).all()
    assert (factors > 0).all()
    fold = smeared.predictions["fold"].to_numpy()
    expected = (1.0 + naive.predictions["y_pred"].to_numpy()) * factors[fold] - 1.0
    assert smeared.predictions["y_pred"].to_numpy() == pytest.approx(expected)


def test_retransformation_table_reports_unit_scale_calibration(development) -> None:
    X, y, cv = development
    results = compare_retransformations(make_model("ridge", load_config()), X, y, cv)
    table = retransformation_table(results)
    assert list(table.columns) == list(TABLE_COLUMNS)
    assert list(table.index) == [NAIVE, SMEARING]
    assert table.loc[NAIVE, "smearing_factor_mean"] == 1.0
    predictions = results[NAIVE].predictions
    observed = predictions["y_true"].to_numpy()
    forecast = np.clip(predictions["y_pred"].to_numpy(), 0.0, None)
    assert table.loc[NAIVE, "total_ratio"] == pytest.approx(
        forecast.sum() / observed.sum()
    )
    assert table.loc[NAIVE, "mean_error"] == pytest.approx(np.mean(forecast - observed))
    assert table.loc[NAIVE, "rmsle_mean"] == pytest.approx(
        results[NAIVE].per_fold["rmsle"].mean()
    )
