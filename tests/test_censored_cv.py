import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from vgsales.data.splits import ExpandingWindowSplit
from vgsales.data.temporal import CENSORED
from vgsales.evaluation.censored_cv import (
    REFERENCE_TREATMENT,
    TREATMENTS,
    CensoringTreatmentComparison,
    accumulated_share,
    censor_fold,
    compare_censoring_treatments,
)
from vgsales.evaluation.cv import cross_validate
from vgsales.evaluation.reports import (
    CENSORING_JSON,
    CENSORING_MARKDOWN,
    censoring_record,
    write_censoring_report,
)
from vgsales.features.prerelease import GROUP_COLUMN
from vgsales.models.censored import CensoredRegressor, TobitRidge

CV = ExpandingWindowSplit(n_splits=3, min_train_years=6, group_column=GROUP_COLUMN)
HALF_LIFE = 0.5
WINDOW = 2


def tobit() -> CensoredRegressor:
    select = make_column_transformer(("passthrough", ["x"]))
    return CensoredRegressor(make_pipeline(select, TobitRidge(alpha=1e-3)))


def make_frame(n: int = 3000, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Log sales linear in x, with releases spread over twelve years."""
    rng = np.random.default_rng(seed)
    years = rng.integers(2000, 2012, size=n)
    days = rng.integers(0, 365, size=n)
    dates = pd.to_datetime([f"{y}-01-01" for y in years]) + pd.to_timedelta(
        days, unit="D"
    )
    x = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x": x,
            "release_year": years,
            "release_date": dates,
            GROUP_COLUMN: [f"title {i}" for i in range(n)],
            CENSORED: False,
        },
        index=pd.RangeIndex(100, 100 + n),
    )
    z = 1.0 + 0.8 * x + 0.4 * rng.normal(size=n)
    return frame, np.expm1(np.maximum(z, 0.0))


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, np.ndarray]:
    return make_frame()


@pytest.fixture(scope="module")
def comparison(data: tuple[pd.DataFrame, np.ndarray]) -> CensoringTreatmentComparison:
    X, y = data
    return compare_censoring_treatments(
        tobit(),
        X.drop(columns="release_date"),
        y,
        CV,
        release_dates=X["release_date"],
        groups=X[GROUP_COLUMN],
        window_years=WINDOW,
        half_life=HALF_LIFE,
        n_resamples=200,
    )


def test_share_halves_every_half_life() -> None:
    shares = accumulated_share([0.0, 0.5, 1.0, 3.0], half_life=0.5)
    np.testing.assert_allclose(shares, [0.0, 0.5, 0.75, 1.0 - 2.0**-6])
    with pytest.raises(ValueError, match="half_life"):
        accumulated_share(1.0, 0.0)
    with pytest.raises(ValueError, match="non-negative"):
        accumulated_share([-0.1], 1.0)


def test_only_training_releases_inside_the_window_are_censored(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, y = data
    fold = CV.folds(X)[0]
    dates = X["release_date"].reset_index(drop=True)
    censoring = censor_fold(fold, dates, y, window_years=WINDOW, half_life=HALF_LIFE)
    last = int(X["release_year"].iloc[fold.train_idx].max())
    assert censoring.snapshot == pd.Timestamp(year=last + 1, month=1, day=1)
    train_dates = dates.iloc[fold.train_idx].to_numpy()
    cutoff = censoring.snapshot - pd.DateOffset(years=WINDOW)
    np.testing.assert_array_equal(censoring.flags, train_dates > cutoff)
    final = y[fold.train_idx]
    flags = censoring.flags
    np.testing.assert_array_equal(censoring.recorded[~flags], final[~flags])
    np.testing.assert_allclose(
        censoring.recorded[flags], final[flags] * censoring.shares
    )
    assert (censoring.shares > 0).all() and (censoring.shares < 0.95).all()


def test_complete_treatment_is_ordinary_cross_validation(
    data: tuple[pd.DataFrame, np.ndarray], comparison: CensoringTreatmentComparison
) -> None:
    X, y = data
    reference = cross_validate(tobit(), X.drop(columns="release_date"), y, CV)
    pd.testing.assert_frame_equal(
        comparison.results["complete"].predictions, reference.predictions
    )


def test_treatments_differ_in_the_direction_of_their_bias(
    comparison: CensoringTreatmentComparison,
) -> None:
    summary = comparison.summary()
    assert list(summary.index) == list(TREATMENTS)
    bias = summary["mean_error_log"]
    assert abs(bias["complete"]) < 0.05
    assert abs(bias["dropped"]) < 0.05
    # A fixed recorded share grows with the final sales, which biases the
    # censored likelihood upwards, as taking recorded sales as final biases down.
    assert bias["final"] < -0.03
    assert bias["censored"] > 0.03
    assert (
        summary.loc["complete", "rmsle_pooled"] < summary.loc["final", "rmsle_pooled"]
    )
    assert summary["in_set"].any()


def test_censoring_table_counts_the_rows_of_every_fold(
    comparison: CensoringTreatmentComparison,
) -> None:
    table = comparison.censoring
    assert list(table["fold"]) == [0, 1, 2]
    assert (table["n_censored"] > 0).all()
    np.testing.assert_array_equal(
        table["n_dropped_fit"], table["n_train"] - table["n_censored"]
    )
    assert (table["min_share"] <= table["mean_share"]).all()
    assert comparison.edge_share == pytest.approx(1.0 - 2.0**-4)


def test_paired_tests_take_recorded_sales_as_final_for_reference(
    comparison: CensoringTreatmentComparison,
) -> None:
    tests = comparison.paired_tests()
    assert set(tests.index) == set(TREATMENTS) - {REFERENCE_TREATMENT}
    assert (tests["reference"] == REFERENCE_TREATMENT).all()
    assert (tests["n_folds"] == 3).all()


def test_invalid_inputs_are_rejected(data: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, y = data
    frame = X.drop(columns="release_date")
    common = {
        "release_dates": X["release_date"],
        "groups": X[GROUP_COLUMN],
        "half_life": HALF_LIFE,
    }
    select = make_column_transformer(("passthrough", ["x"]))
    with pytest.raises(TypeError, match="censoring flags"):
        compare_censoring_treatments(
            make_pipeline(select, Ridge()), frame, y, CV, window_years=WINDOW, **common
        )
    with pytest.raises(ValueError, match="at least 1"):
        compare_censoring_treatments(tobit(), frame, y, CV, window_years=0, **common)
    with pytest.raises(ValueError, match="metric"):
        compare_censoring_treatments(
            tobit(), frame, y, CV, window_years=WINDOW, metric="r2", **common
        )
    censored = frame.assign(**{CENSORED: frame["release_year"] == 2011})
    with pytest.raises(ValueError, match="final sales"):
        compare_censoring_treatments(
            tobit(), censored, y, CV, window_years=WINDOW, **common
        )


def test_report_holds_every_model_and_half_life(
    comparison: CensoringTreatmentComparison, tmp_path: Path
) -> None:
    comparisons = {"tobit": {HALF_LIFE: comparison}}
    paths = write_censoring_report(comparisons, tmp_path, {"source": "synthetic"})
    assert [path.name for path in paths] == [CENSORING_JSON, CENSORING_MARKDOWN]
    record = json.loads(paths[0].read_text(encoding="utf-8"))
    entry = record["models"]["tobit"]["0.5"]
    assert entry["edge_share"] == pytest.approx(comparison.edge_share)
    assert set(entry["per_fold"]) == set(TREATMENTS)
    assert entry["model_set"]["members"] == list(comparison.model_set.members)
    assert record["metadata"]["source"] == "synthetic"
    markdown = paths[1].read_text(encoding="utf-8")
    assert "## Half-life of 0.5 years" in markdown
    assert "### tobit" in markdown
    assert "| final |" in markdown and "reference" in markdown
    with pytest.raises(ValueError, match="at least one"):
        censoring_record({"tobit": {}})
