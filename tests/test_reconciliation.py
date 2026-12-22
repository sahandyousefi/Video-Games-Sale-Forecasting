import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from vgsales.cli import main
from vgsales.config import Config, config_from_dict
from vgsales.data.schema import TARGET
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import Dataset, prepare_dataset
from vgsales.evaluation.backtest import backtest_intervals
from vgsales.evaluation.reconciliation import (
    ABSENT,
    AMBIGUOUS,
    IN_SAMPLE,
    LATE,
    SCORED,
    STATUS_ORDER,
    SUPERSEDED,
    UNTRACKED,
    reconcile,
)
from vgsales.evaluation.reports import reconciliation_markdown
from vgsales.provenance import file_digest
from vgsales.serving.bundle import REQUEST_COLUMNS, ModelBundle, fit_bundle
from vgsales.serving.forecast_log import ForecastLog, read_forecast_log

N_TITLES = 900
SETTINGS = {"seed": 3, "split": {"min_train_years": 5}}


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return make_synthetic(SyntheticSpec(n_titles=N_TITLES), seed=3)


@pytest.fixture(scope="module")
def config() -> Config:
    return config_from_dict(SETTINGS)


@pytest.fixture(scope="module")
def dataset(raw: pd.DataFrame, config: Config) -> Dataset:
    return prepare_dataset(raw, config)


@pytest.fixture(scope="module")
def bundle(dataset: Dataset, config: Config) -> ModelBundle:
    X, y = dataset.development()
    return fit_bundle("ridge", config, X, y, dataset.reference)


@pytest.fixture(scope="module")
def planned(raw: pd.DataFrame, bundle: ModelBundle) -> pd.DataFrame:
    """Tracked releases after the fitting years with a unique title and console."""
    rows = raw.loc[raw[TARGET].notna() & raw["release_date"].notna()]
    rows = rows.loc[
        pd.to_datetime(rows["release_date"]).dt.year > bundle.features.release_years[1]
    ]
    rows = rows.drop_duplicates(["title", "console"], keep=False)
    return rows.reset_index(drop=True)


def served(
    bundle: ModelBundle,
    log: ForecastLog,
    releases: pd.DataFrame,
    lead_days: int = 90,
    **changes: Any,
) -> None:
    """Log one forecast per release, made ``lead_days`` before its date."""
    requests = releases.loc[:, list(REQUEST_COLUMNS)].assign(**changes)
    for (_, row), (_, predicted) in zip(
        requests.iterrows(), bundle.predict(requests).iterrows(), strict=True
    ):
        request = {k: None if pd.isna(v) else v for k, v in row.items()}
        forecast = {**predicted.to_dict(), "nominal_coverage": 1.0 - bundle.alpha}
        day = datetime.fromisoformat(str(row["release_date"])[:10])
        time = day.replace(tzinfo=timezone.utc) - timedelta(days=lead_days)
        log.append("/predict", [request], [forecast], time=time)


def test_forecasts_are_scored_with_the_recorded_sales(
    bundle: ModelBundle, dataset: Dataset, planned: pd.DataFrame, tmp_path: Path
) -> None:
    log = ForecastLog(tmp_path / "log.jsonl", bundle)
    served(bundle, log, planned)
    frame, n_invalid = read_forecast_log(log.path)
    assert (len(frame), n_invalid) == (len(planned), 0)
    result = reconcile(frame, dataset)
    assert result.counts()[SCORED] == len(planned)
    assert result.alpha == pytest.approx(0.1)
    assert result.scored_alpha == result.alpha
    rows = result.scored
    np.testing.assert_allclose(rows["sales"], planned[TARGET])
    np.testing.assert_allclose(
        rows["prediction"], bundle.predict(planned)["prediction"]
    )
    inside = rows["sales"].between(rows["lower"], rows["upper"])
    scores = result.scores()
    assert scores["all"]["coverage"] == pytest.approx(inside.mean())
    error = np.log1p(rows["prediction"]) - np.log1p(rows["sales"])
    assert scores["all"]["rmsle"] == pytest.approx(np.sqrt(np.mean(error**2)))
    assert result.by_year()["n"].sum() == len(planned)
    assert result.bounds().loc["all", "n_censored"] == rows["censored"].sum()
    test = backtest_intervals(
        rows["sales"], rows["lower"], rows["upper"], 0.1, rows["released"], seed=3
    )
    table = result.backtests(seed=3)
    assert table.loc["all", "lr_uc"] == pytest.approx(test.lr_uc)
    assert table.loc["all", "lr_ind"] == pytest.approx(test.lr_ind)


def test_every_forecast_has_one_status(
    bundle: ModelBundle, raw: pd.DataFrame, planned: pd.DataFrame, config: Config
) -> None:
    extract = pd.concat([raw, planned.iloc[[3]].assign(genre="Other")])
    dataset = prepare_dataset(extract, config)
    released = pd.to_datetime(raw["release_date"])
    last = bundle.features.release_years[1]
    key = ["title", "console"]
    unique = ~raw.duplicated(key, keep=False)
    untracked = raw.loc[raw[TARGET].isna() & unique & (released.dt.year > last)]
    fitted = raw.loc[raw[TARGET].notna() & unique & (released.dt.year == last)]
    first = planned.iloc[[0]]
    frames = {
        SCORED: (first, {}, 10),
        SUPERSEDED: (first, {}, 200),
        LATE: (planned.iloc[[1]], {}, -5),
        IN_SAMPLE: (fitted.iloc[[0]], {}, 30),
        AMBIGUOUS: (planned.iloc[[3]], {}, 30),
        UNTRACKED: (untracked.iloc[[0]], {}, 30),
        ABSENT: (first, {"title": "Never Released"}, 30),
    }
    rows = []
    for expected, (release, changes, lead) in frames.items():
        row = release.loc[:, list(REQUEST_COLUMNS)].assign(**changes)
        day = pd.to_datetime(row["release_date"])
        rows.append(
            row.assign(
                release_date=day,
                time=(day - pd.Timedelta(days=lead)).dt.tz_localize("UTC"),
                prediction=0.5,
                lower=0.1,
                upper=1.0,
                nominal_coverage=0.9,
                working_level=0.1,
                last_fitting_year=last,
                expected=expected,
            )
        )
    log = pd.concat(rows, ignore_index=True)
    result = reconcile(log, dataset)
    assert result.rows["status"].to_list() == result.rows["expected"].to_list()
    assert result.counts() == dict.fromkeys(STATUS_ORDER, 1)
    late = reconcile(log, dataset, include_late=True)
    assert late.counts()[LATE] == 0
    assert late.counts()[SCORED] == 2


def test_matching_ignores_case_and_postponements(
    bundle: ModelBundle, dataset: Dataset, planned: pd.DataFrame, tmp_path: Path
) -> None:
    release = planned.iloc[[0]]
    day = pd.Timestamp(release["release_date"].iloc[0])
    log = ForecastLog(tmp_path / "log.jsonl", bundle)
    earlier = (day - pd.Timedelta(days=45)).date().isoformat()
    title = f"  {release['title'].iloc[0].upper()} "
    served(bundle, log, release, title=title, release_date=earlier)
    frame, _ = read_forecast_log(log.path)
    result = reconcile(frame, dataset)
    assert result.counts()[SCORED] == 1
    timing = result.timing()
    assert timing["lead_days_median"] == 135
    assert (timing["moved_share"], timing["moved_days_median"]) == (1.0, 45.0)
    assert result.backtests() is None


def test_level_updates_are_scored_separately(
    bundle: ModelBundle, dataset: Dataset, planned: pd.DataFrame, tmp_path: Path
) -> None:
    X, y = dataset.holdout()
    year = int(X["release_year"].min())
    rows = (X["release_year"] == year).to_numpy()
    updated = bundle.update_level(X.loc[rows], y[rows], gamma=0.5)
    path = tmp_path / "log.jsonl"
    served(bundle, ForecastLog(path, bundle), planned.iloc[:20])
    served(updated, ForecastLog(path, updated), planned.iloc[20:])
    frame, _ = read_forecast_log(path)
    table = reconcile(frame, dataset).by_bundle()
    assert table["n"].to_list() == [20, len(planned) - 20]
    assert table["level_updates"].to_list() == [0, 1]
    assert table["working_level"].to_list() == pytest.approx([0.1, updated.level])


def test_mixed_nominal_levels_are_rejected(
    bundle: ModelBundle, dataset: Dataset, planned: pd.DataFrame, tmp_path: Path
) -> None:
    log = ForecastLog(tmp_path / "log.jsonl", bundle)
    served(bundle, log, planned.iloc[:4])
    frame, _ = read_forecast_log(log.path)
    frame.loc[0, "nominal_coverage"] = 0.8
    with pytest.raises(ValueError, match=r"several nominal miscoverages \(0.1, 0.2\)"):
        reconcile(frame, dataset)
    with pytest.raises(ValueError, match="no forecasts"):
        reconcile(frame.iloc[:0], dataset)


def test_reader_counts_incomplete_records(
    bundle: ModelBundle, planned: pd.DataFrame, tmp_path: Path
) -> None:
    path = tmp_path / "log.jsonl"
    log = ForecastLog(path, bundle)
    served(bundle, log, planned.iloc[:2])
    record = json.loads(path.read_text().splitlines()[0])
    with path.open("a") as handle:
        handle.write('{"format": 1, "requ\n\n[1]\n')
        del record["forecast"]
        handle.write(json.dumps(record) + "\n")
    frame, n_invalid = read_forecast_log(path)
    assert (len(frame), n_invalid) == (2, 3)
    assert str(frame["time"].dt.tz) == "UTC"
    assert frame["last_fitting_year"].eq(bundle.features.release_years[1]).all()

    with path.open("a") as handle:
        handle.write('{"format": 2}\n')
    with pytest.raises(ValueError, match="line 7: record format 2"):
        read_forecast_log(path)
    path.write_text("\n")
    with pytest.raises(ValueError, match="holds no forecast records"):
        read_forecast_log(path)
    with pytest.raises(FileNotFoundError, match="forecast log not found"):
        read_forecast_log(tmp_path / "none.jsonl")


def test_reconcile_command_writes_a_report(
    bundle: ModelBundle,
    planned: pd.DataFrame,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "small.yaml"
    config.write_text("seed: 3\nsplit:\n  min_train_years: 5\n", encoding="utf-8")
    log = ForecastLog(tmp_path / "log.jsonl", bundle)
    served(bundle, log, planned)
    served(bundle, log, planned.iloc[:5], title="Never Released")
    reports, output = tmp_path / "reports", tmp_path / "out" / "outcomes.csv"
    argv = ["reconcile", "--config", str(config), "--synthetic", str(N_TITLES)]
    argv += ["--log", str(log.path), "--report-dir", str(reports)]
    assert main([*argv, "--output", str(output)]) == 0
    out = capsys.readouterr().out
    assert f"{len(planned) + 5} forecasts by status (0 unreadable lines)" in out
    assert "bounds on the served miss rate" in out
    assert pd.read_csv(output)["status"].eq("absent").sum() == 5

    record = json.loads((reports / "reconciliation.json").read_text("utf-8"))
    assert record["summary"]["status"]["scored"] == len(planned)
    assert record["metadata"]["fingerprints"]["forecast_log"] == file_digest(log.path)
    assert {row["rows"] for row in record["backtests"]} == {"all", "uncensored"}
    markdown = (reports / "reconciliation.md").read_text("utf-8")
    assert f"forecast log `{file_digest(log.path)[:12]}`" in markdown
    for text in (
        "# Outcomes of served forecasts",
        "The data are synthetic",
        "| absent | 5 | not listed in the extract |",
        "a median of 90 days before the release",
        "## Scores by bundle",
        "## Miss rate under right-censoring",
        "## Backtests of interval misses",
    ):
        assert text in markdown


def test_report_without_scored_forecasts(
    bundle: ModelBundle,
    dataset: Dataset,
    planned: pd.DataFrame,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = ForecastLog(tmp_path / "log.jsonl", bundle)
    served(bundle, log, planned.iloc[:3], lead_days=-1)
    frame, _ = read_forecast_log(log.path)
    result = reconcile(frame, dataset)
    assert (result.alpha, result.counts()[LATE]) == (None, 3)
    with pytest.raises(ValueError, match="no logged forecast is scored"):
        result.scores()
    markdown = reconciliation_markdown(result)
    assert "No logged forecast can be scored" in markdown
    assert "## Scores" not in markdown
    admitted = reconcile(frame, dataset, include_late=True)
    markdown = reconciliation_markdown(admitted)
    assert "a median of -1 days before the release" in markdown
    assert "Negative lead times belong to forecasts made after" in markdown
    argv = ["reconcile", "--synthetic", str(N_TITLES), "--log"]
    assert main([*argv, str(log.path)]) == 0
    assert "no logged forecast can be scored" in capsys.readouterr().out
    assert main([*argv, str(tmp_path / "none.jsonl")]) == 1
