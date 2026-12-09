import numpy as np
import pandas as pd
import pytest

from vgsales.data import schema
from vgsales.data.grouping import franchise_key
from vgsales.data.synthetic import PLATFORM_WINDOWS, SyntheticSpec, make_synthetic


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return make_synthetic(SyntheticSpec(n_titles=300), seed=1)


def test_columns_follow_raw_schema(frame: pd.DataFrame) -> None:
    assert tuple(frame.columns) == schema.RAW_COLUMNS
    assert schema.check_columns(frame).ok


def test_same_seed_gives_identical_frames() -> None:
    spec = SyntheticSpec(n_titles=50)
    pd.testing.assert_frame_equal(make_synthetic(spec, 3), make_synthetic(spec, 3))


def test_different_seeds_differ() -> None:
    spec = SyntheticSpec(n_titles=50)
    assert not make_synthetic(spec, 3).equals(make_synthetic(spec, 4))


def test_values_respect_schema_ranges(frame: pd.DataFrame) -> None:
    assert schema.check_ranges(frame) == {}


def test_missingness_resembles_real_extract(frame: pd.DataFrame) -> None:
    missing = frame.isna().mean()
    assert 0.45 < missing["total_sales"] < 0.85
    assert missing["critic_score"] > 0.7
    assert 0.03 < missing["release_date"] < 0.2
    assert missing["na_sales"] >= missing["total_sales"]


def test_regional_sales_sum_to_total_up_to_rounding(frame: pd.DataFrame) -> None:
    regional = frame[list(schema.REGIONAL_SALES)]
    complete = regional.notna().all(axis=1)
    gap = (regional[complete].sum(axis=1) - frame.loc[complete, "total_sales"]).abs()
    assert complete.any()
    assert (gap <= 0.025).all()


def test_titles_span_several_platforms(frame: pd.DataFrame) -> None:
    per_title = frame.groupby("title")["console"]
    assert (per_title.size() > 1).any()
    assert (per_title.nunique() == per_title.size()).all()


def test_release_years_fall_in_platform_windows(frame: pd.DataFrame) -> None:
    dated = frame.dropna(subset=["release_date"])
    years = pd.to_datetime(dated["release_date"]).dt.year
    first = dated["console"].map(lambda c: PLATFORM_WINDOWS[c][0])
    last = dated["console"].map(lambda c: PLATFORM_WINDOWS[c][1])
    assert ((years >= first) & (years <= last)).all()


def test_last_update_never_precedes_release(frame: pd.DataFrame) -> None:
    both = frame.dropna(subset=["release_date", "last_update"])
    release = pd.to_datetime(both["release_date"])
    update = pd.to_datetime(both["last_update"])
    assert (update >= release).all()


def test_sales_missing_rows_have_no_regional_values(frame: pd.DataFrame) -> None:
    untracked = frame["total_sales"].isna()
    assert frame.loc[untracked, list(schema.REGIONAL_SALES)].isna().all().all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_titles": 0},
        {"start_year": 2010, "end_year": 2005},
        {"start_year": 1970},
        {"p_sales_observed": 1.5},
        {"snapshot": "2024-02-30"},
        {"franchise_share": -0.1},
        {"n_franchises": 0},
        {"year_effect_std": -0.1},
        {"year_effect_std": float("nan")},
    ],
)
def test_invalid_spec_raises(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SyntheticSpec(**kwargs)


def test_critic_scores_are_one_decimal(frame: pd.DataFrame) -> None:
    scores = frame["critic_score"].dropna().to_numpy()
    assert np.allclose(scores, np.round(scores, 1))


def test_zero_franchise_share_reproduces_default_frame() -> None:
    spec = SyntheticSpec(n_titles=80, franchise_share=0.0, n_franchises=5)
    expected = make_synthetic(SyntheticSpec(n_titles=80), seed=2)
    pd.testing.assert_frame_equal(make_synthetic(spec, seed=2), expected)


def test_zero_year_effect_reproduces_default_frame() -> None:
    spec = SyntheticSpec(n_titles=80, year_effect_std=0.0)
    expected = make_synthetic(SyntheticSpec(n_titles=80), seed=2)
    pd.testing.assert_frame_equal(make_synthetic(spec, seed=2), expected)


def test_year_effect_shifts_the_sales_of_one_year_together() -> None:
    spec = SyntheticSpec(n_titles=3000, year_effect_std=1.0)
    base = make_synthetic(SyntheticSpec(n_titles=3000), seed=5)
    shifted = make_synthetic(spec, seed=5)

    def yearly_mean(frame: pd.DataFrame) -> pd.Series:
        tracked = frame.dropna(subset=["total_sales", "release_date"])
        year = pd.to_datetime(tracked["release_date"]).dt.year
        return np.log(tracked["total_sales"]).groupby(year).mean()

    difference = yearly_mean(shifted) - yearly_mean(base)
    years = np.arange(spec.start_year, spec.end_year + 1)
    shocks = np.random.default_rng([5, 2]).normal(0.0, 1.0, years.size)
    shocks = pd.Series(shocks, index=years).loc[difference.index]
    assert np.corrcoef(difference, shocks)[0, 1] > 0.9


def test_franchise_entries_are_numbered_in_release_order() -> None:
    spec = SyntheticSpec(n_titles=300, franchise_share=0.5, n_franchises=6)
    raw = make_synthetic(spec, seed=4)
    saga = raw[raw["title"].str.startswith("Saga ")]
    assert 0.3 < saga["title"].nunique() / raw["title"].nunique() < 0.7
    keys = franchise_key(saga["title"]).groupby(saga["title"]).first()
    assert keys.nunique() <= 6
    entry = saga["title"].str.extract(r" (\d+)$")[0].fillna("1").astype(int)
    position = entry.groupby(saga["title"]).first()
    year = pd.to_datetime(saga["release_date"]).dt.year
    first_year = year.groupby(saga["title"]).min()
    for _, titles in keys.groupby(keys):
        order = position.loc[titles.index].sort_values()
        assert order.tolist() == list(range(1, len(order) + 1))
        assert first_year.loc[order.index].dropna().is_monotonic_increasing
