import dataclasses
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from vgsales import __version__
from vgsales.cli import main
from vgsales.config import Config, config_from_dict, load_config
from vgsales.data.cleaning import clean
from vgsales.data.loading import coerce_raw
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.data.temporal import RELEASE_YEAR, apply_release_scope
from vgsales.dataset import Dataset, prepare_dataset
from vgsales.models.conformal import SplitConformalRegressor
from vgsales.models.intervals import conformal_interval
from vgsales.models.registry import make_model
from vgsales.provenance import config_digest, environment, environment_digest
from vgsales.serving.bundle import (
    HALF_WIDTH,
    PREDICTION_COLUMNS,
    REQUEST_COLUMNS,
    FeatureMetadata,
    InvalidRequest,
    ModelBundle,
    fit_bundle,
    prepare_requests,
)

SETTINGS = {"seed": 3, "split": {"cv_folds": 3, "min_train_years": 5}}


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return make_synthetic(SyntheticSpec(n_titles=900), seed=3)


@pytest.fixture(scope="module")
def config() -> Config:
    return config_from_dict(SETTINGS)


@pytest.fixture(scope="module")
def dataset(raw: pd.DataFrame, config: Config) -> Dataset:
    return prepare_dataset(raw, config)


@pytest.fixture(scope="module")
def bundle(dataset: Dataset, config: Config) -> ModelBundle:
    X, y = dataset.development()
    return fit_bundle(
        "ridge", config, X, y, dataset.reference, metadata={"source": "synthetic"}
    )


@pytest.fixture(scope="module")
def holdout_requests(
    raw: pd.DataFrame, dataset: Dataset, config: Config
) -> pd.DataFrame:
    cleaned, _ = clean(coerce_raw(raw)[0])
    scoped, _ = apply_release_scope(cleaned, config.data)
    X_test, _ = dataset.holdout()
    return scoped.loc[X_test.index, list(REQUEST_COLUMNS)]


def test_bundle_holds_the_split_conformal_calibration(
    bundle: ModelBundle, dataset: Dataset, config: Config
) -> None:
    X, y = dataset.development()
    reference = SplitConformalRegressor(
        make_model("ridge", config), alpha=0.1, calibration_years=2
    ).fit(X, np.log1p(y))
    assert bundle.quantile == pytest.approx(reference.quantile_)
    assert bundle.calibration_years == reference.calibration_years_
    assert bundle.calibration_years[1] == X[RELEASE_YEAR].max()
    assert (bundle.n_train, bundle.n_calibration) == (
        reference.n_train_,
        reference.n_calibration_,
    )
    assert bundle.alpha == 0.1
    assert bundle.transform == "log1p"
    assert bundle.version == __version__
    assert bundle.metadata == {"source": "synthetic"}
    assert bundle.features.release_years == (
        int(X[RELEASE_YEAR].min()),
        int(X[RELEASE_YEAR].max()),
    )
    assert bundle.features.n_rows == len(X)


def test_intervals_have_constant_log_width(
    bundle: ModelBundle, dataset: Dataset
) -> None:
    X_test, _ = dataset.holdout()
    out = bundle.predict_features(X_test)
    assert list(out.columns) == list(PREDICTION_COLUMNS)
    assert out.index.equals(X_test.index)
    assert (out >= 0).all().all()
    assert (out["lower"] <= out["prediction"]).all()
    assert (out["prediction"] <= out["upper"]).all()
    unclipped = out["lower"] > 0
    assert unclipped.any()
    width = np.log1p(out["upper"]) - np.log1p(out["lower"])
    np.testing.assert_allclose(width[unclipped], 2 * bundle.quantile)


def test_requests_reproduce_the_training_features(
    bundle: ModelBundle, dataset: Dataset, holdout_requests: pd.DataFrame
) -> None:
    X_test, _ = dataset.holdout()
    rebuilt = bundle.build_features(holdout_requests)
    pd.testing.assert_frame_equal(rebuilt, X_test)
    pd.testing.assert_frame_equal(
        bundle.predict(holdout_requests), bundle.predict_features(X_test)
    )


def test_platform_features_count_the_other_rows_of_a_request(
    bundle: ModelBundle,
) -> None:
    consoles = bundle.features.categories["console"][:3]
    genre = bundle.features.categories["genre"][0]
    requests = pd.DataFrame(
        {
            "title": ["  Orbit   Harvest ", "Orbit Harvest", "Orbit Harvest"],
            "console": list(consoles),
            "genre": [genre] * 3,
            "publisher": ["New Studio", None, "New Studio"],
            "release_date": ["2023-03-10", "2023-03-10", "2024-11-02"],
        }
    )
    features = bundle.build_features(requests)
    assert features["n_platforms"].to_list() == [2, 2, 3]
    assert features["is_port"].to_list() == [0, 0, 1]
    assert features["holiday_season"].to_list() == [0, 0, 1]
    assert features["critic_missing"].to_list() == [1, 1, 1]
    assert (features["platform_age_years"] > 0).all()
    assert features["title_key"].nunique() == 1
    assert bundle.features.unseen(features) == {"publisher": ["New Studio"]}
    out = bundle.predict(requests)
    assert np.isfinite(out.to_numpy()).all()


def test_unseen_categories_are_listed(bundle: ModelBundle) -> None:
    seen = bundle.features.categories
    X = pd.DataFrame(
        {
            "console": [seen["console"][0], "Holo Deck"],
            "genre": [seen["genre"][0], seen["genre"][1]],
            "publisher": ["Brand New", None],
        }
    )
    assert bundle.features.unseen(X) == {
        "console": ["Holo Deck"],
        "publisher": ["Brand New"],
    }
    mask = bundle.features.unseen_mask(X)
    assert list(mask.columns) == ["console", "genre", "publisher"]
    assert mask.to_numpy().tolist() == [[False, False, True], [True, False, False]]
    assert FeatureMetadata.from_frame(
        pd.DataFrame({RELEASE_YEAR: [2001, 1999], "genre": ["b", "a"]})
    ) == FeatureMetadata(
        columns=(RELEASE_YEAR, "genre"),
        categories={"genre": ("a", "b")},
        release_years=(1999, 2001),
        n_rows=2,
    )


def valid_request() -> dict:
    return {
        "title": "Orbit Harvest",
        "console": "PS4",
        "genre": "Action",
        "publisher": "New Studio",
        "developer": "New Studio",
        "release_date": "2021-05-04",
        "critic_score": 7.5,
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"genre": None}, r"genre is missing in rows \[1\]"),
        ({"title": "   "}, r"title is missing in rows \[1\]"),
        ({"release_date": None}, r"release_date is missing in rows \[1\]"),
        ({"release_date": "2021-13-45"}, r"not a valid date in rows \[1\]"),
        ({"release_date": "2021-05-04T00:00:00+02:00"}, r"time zone in rows \[1\]"),
        ({"release_date": 20210504.5}, r"not a valid date in rows \[1\]"),
        ({"critic_score": 11.0}, r"must lie in \[0, 10\] in rows \[1\]"),
        ({"critic_score": "good"}, r"not numeric in rows \[1\]"),
    ],
)
def test_invalid_requests_name_the_rows(change: dict, message: str) -> None:
    rows = pd.DataFrame([valid_request(), {**valid_request(), **change}])
    with pytest.raises(InvalidRequest, match=message) as caught:
        prepare_requests(rows)
    assert caught.value.column == next(iter(change))
    assert caught.value.rows == [1]


def test_request_columns_and_defaults() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        prepare_requests(pd.DataFrame([valid_request()]).drop(columns="console"))
    with pytest.raises(ValueError, match="non-empty"):
        prepare_requests(pd.DataFrame(columns=list(REQUEST_COLUMNS)))
    dates = pd.DataFrame(
        [
            {**valid_request(), "release_date": pd.Timestamp("2021-05-04")},
            {**valid_request(), "release_date": "4 May 2021"},
        ]
    )
    parsed = prepare_requests(dates)["release_date"]
    assert (parsed == pd.Timestamp("2021-05-04")).all()
    minimal = pd.DataFrame([valid_request()]).loc[
        :, ["title", "console", "genre", "release_date"]
    ]
    prepared = prepare_requests(minimal)
    assert list(prepared.columns) == list(REQUEST_COLUMNS)
    assert prepared["critic_score"].isna().all()
    assert prepared["publisher"].isna().all()
    assert pd.api.types.is_datetime64_any_dtype(prepared["release_date"])


def test_save_and_load_round_trip(
    bundle: ModelBundle, dataset: Dataset, tmp_path: Path
) -> None:
    path = bundle.save(tmp_path / "bundles" / "ridge.joblib")
    loaded = ModelBundle.load(path)
    X_test, _ = dataset.holdout()
    pd.testing.assert_frame_equal(
        loaded.predict_features(X_test), bundle.predict_features(X_test)
    )
    assert loaded.summary() == bundle.summary()
    pd.testing.assert_frame_equal(loaded.reference, bundle.reference)

    with pytest.raises(FileNotFoundError):
        ModelBundle.load(tmp_path / "missing.joblib")
    other = tmp_path / "other.joblib"
    joblib.dump({"model": "not a bundle"}, other)
    with pytest.raises(ValueError, match="not a model bundle"):
        ModelBundle.load(other)
    older = dataclasses.replace(bundle, version="0.0.1").save(tmp_path / "old.joblib")
    with pytest.warns(UserWarning, match="built with vgsales 0.0.1"):
        ModelBundle.load(older)

    current = environment()
    stale = {**current, "libraries": {**current["libraries"], "pandas": "1.5.3"}}
    for record, expected in ((current, False), (stale, True)):
        path = dataclasses.replace(
            bundle, metadata={**bundle.metadata, "environment": record}
        ).save(tmp_path / "environment.joblib")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ModelBundle.load(path)
        messages = [str(w.message) for w in caught]
        assert (
            any(f"pandas 1.5.3 -> {pd.__version__}" in m for m in messages) is expected
        )


def test_summary_is_plain_data(bundle: ModelBundle) -> None:
    summary = json.loads(json.dumps(bundle.summary()))
    assert summary["model"] == "ridge"
    assert summary["nominal_coverage"] == pytest.approx(0.9)
    assert summary["features"]["n_rows"] == bundle.features.n_rows
    assert summary["n_reference"] == len(bundle.reference)
    assert summary["fingerprints"] == bundle.fingerprints


@pytest.mark.parametrize("method", ["mondrian", "normalized"])
def test_bundle_serves_the_configured_interval_method(
    method: str, dataset: Dataset
) -> None:
    config = config_from_dict(
        {
            **SETTINGS,
            "intervals": {
                "bundle_method": method,
                "calibration_years": 6,
                "min_group_size": 10,
                "scale_folds": None,
            },
        }
    )
    X, y = dataset.development()
    bundle = fit_bundle("ridge", config, X, y, dataset.reference)
    assert bundle.interval_method == method
    point = make_model("ridge", config)
    expected = conformal_interval(method, point, config).fit(X, np.log1p(y))
    assert bundle.quantile == pytest.approx(expected.quantile_)
    X_test, _ = dataset.holdout()
    out = bundle.predict_features(X_test)
    lower, upper = expected.predict_interval(X_test)
    np.testing.assert_allclose(out["upper"], np.maximum(np.expm1(upper), 0.0))
    np.testing.assert_allclose(out["lower"], np.maximum(np.expm1(lower), 0.0))
    # Unlike split conformal intervals, the log width varies between releases.
    assert np.unique(np.round(upper - lower, 10)).size > 1
    summary = json.loads(json.dumps(bundle.summary()))
    assert summary["interval_method"] == method
    details = summary["interval"]
    if method == "mondrian":
        assert details["by"] == ["genre"]
        assert details["min_group_size"] == 10
        assert 0 < details["n_calibrated"] < details["n_categories"]
        assert details["quantile_min"] <= details["quantile_max"]
        assert bundle.scale_model is None
    else:
        assert details["scale_model"] == "ridge"
        assert details["scale_folds"] is None
        assert details["scale_floor_value"] == pytest.approx(
            0.05 * details["mean_abs_residual"]
        )


def test_interval_terms_give_the_half_width_of_each_row(
    dataset: Dataset, bundle: ModelBundle
) -> None:
    X_test, _ = dataset.holdout()
    terms = bundle.interval_terms(X_test)
    assert list(terms.columns) == [HALF_WIDTH]
    assert terms.index.equals(X_test.index)
    np.testing.assert_allclose(terms[HALF_WIDTH], bundle.quantile)
    config = config_from_dict(
        {**SETTINGS, "intervals": {"calibration_years": 6, "min_group_size": 10}}
    )
    X, y = dataset.development()
    mondrian = fit_bundle("ridge", config, X, y, dataset.reference, method="mondrian")
    terms = mondrian.interval_terms(X_test)
    fitted = mondrian.model.regressor_
    assert list(terms.columns) == [HALF_WIDTH, "category", "pooled"]
    np.testing.assert_array_equal(terms["category"], X_test["genre"])
    np.testing.assert_array_equal(terms["pooled"], ~fitted.calibrated(X_test))
    np.testing.assert_allclose(terms[HALF_WIDTH], fitted.interval_quantiles(X_test))
    normalized = fit_bundle(
        "ridge", config, X, y, dataset.reference, method="normalized"
    )
    terms = normalized.interval_terms(X_test)
    assert list(terms.columns) == [HALF_WIDTH, "scale"]
    np.testing.assert_allclose(terms[HALF_WIDTH], normalized.quantile * terms["scale"])
    out = normalized.predict_features(X_test)
    # Forecasts below zero are clipped, so compare the unclipped rows only.
    kept = out["prediction"] > 0
    half_width = np.log1p(out["upper"]) - np.log1p(out["prediction"])
    np.testing.assert_allclose(half_width[kept], terms[HALF_WIDTH][kept])


def test_bundle_method_argument_and_unservable_methods(
    dataset: Dataset, config: Config, bundle: ModelBundle
) -> None:
    X, y = dataset.development()
    mondrian = fit_bundle("ridge", config, X, y, dataset.reference, method="mondrian")
    assert mondrian.interval_method == "mondrian"
    with pytest.raises(ValueError, match="a bundle serves one of"):
        fit_bundle("ridge", config, X, y, dataset.reference, method="weighted")
    assert bundle.interval_method == "conformal"
    assert bundle.interval_details() == {}
    # Bundles saved before the interval method was recorded load as conformal.
    legacy = dataclasses.replace(bundle)
    object.__delattr__(legacy, "interval_method")
    object.__delattr__(legacy, "scale_model")
    assert (legacy.interval_method, legacy.scale_model) == ("conformal", None)
    assert legacy.summary()["interval_method"] == "conformal"


def test_identity_transform_gives_additive_intervals(dataset: Dataset) -> None:
    config = config_from_dict({**SETTINGS, "target": {"transform": "identity"}})
    X, y = dataset.development()
    bundle = fit_bundle("ridge", config, X, y, dataset.reference)
    assert isinstance(bundle.model, SplitConformalRegressor)
    X_test, _ = dataset.holdout()
    out = bundle.predict_features(X_test)
    center = bundle.model.predict(X_test)
    np.testing.assert_allclose(out["upper"], np.maximum(center + bundle.quantile, 0.0))


def test_reference_must_have_release_dates(dataset: Dataset, config: Config) -> None:
    X, y = dataset.development()
    with pytest.raises(ValueError, match="missing columns"):
        fit_bundle("ridge", config, X, y, dataset.reference.drop(columns="title"))
    text_dates = dataset.reference.assign(release_date="2001-01-01")
    with pytest.raises(TypeError, match="datetime"):
        fit_bundle("ridge", config, X, y, text_dates)


def test_bundle_command_saves_the_bundle_and_reports_holdout_coverage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "bundle.yaml"
    config.write_text(
        "seed: 3\nsplit:\n  cv_folds: 3\n  min_train_years: 5\n"
        f"output:\n  model_dir: {tmp_path / 'models'}\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    argv = ["bundle", "--config", str(config), "--synthetic", "900"]
    assert main([*argv, "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "bundle of ridge: point model fitted on" in out
    assert "holdout coverage by release year" in out

    path = tmp_path / "models" / "ridge_bundle.joblib"
    bundle = ModelBundle.load(path)
    assert bundle.model_name == "ridge"
    assert bundle.metadata["source"] == "synthetic"
    dataset = prepare_dataset(
        make_synthetic(SyntheticSpec(n_titles=900), seed=3), load_config(config)
    )
    assert bundle.fingerprints == {
        "data": dataset.fingerprint,
        "config": config_digest(load_config(config)),
        "environment": environment_digest(environment()),
    }
    assert bundle.environment == environment()
    assert bundle.summary()["environment"]["python"] == environment()["python"]
    X_test, y_test = dataset.holdout()
    predicted = bundle.predict_features(X_test)
    covered = (y_test >= predicted["lower"]) & (y_test <= predicted["upper"])

    record = json.loads((reports / "bundle_ridge.json").read_text(encoding="utf-8"))
    assert record["metadata"]["bundle_path"] == str(path)
    assert record["bundle"] == json.loads(json.dumps(bundle.summary()))
    assert record["scores"]["all"]["coverage"] == pytest.approx(covered.mean())
    years = [row["release_year"] for row in record["coverage_by_year"]]
    assert years == sorted(set(X_test[RELEASE_YEAR]))
    assert sum(row["n"] for row in record["coverage_by_year"]) == len(X_test)
    markdown = (reports / "bundle_ridge.md").read_text(encoding="utf-8")
    assert markdown.startswith("# Serving bundle: ridge")
    assert "The data are synthetic" in markdown
    assert f"data `{dataset.fingerprint[:12]}`" in markdown
    assert f"q = {bundle.quantile:.4f}" in markdown
    assert "## Coverage by release year" in markdown


def test_bundle_command_with_explicit_model_and_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "out" / "median.joblib"
    argv = ["bundle", "--synthetic", "900", "--model", "group_median"]
    assert main([*argv, "--output", str(output)]) == 0
    assert f"saved {output}" in capsys.readouterr().out
    assert ModelBundle.load(output).model_name == "group_median"


@pytest.mark.parametrize(
    ("method", "printed", "described"),
    [
        ("mondrian", "mondrian intervals by genre", "Mondrian conformal interval"),
        ("normalized", "normalized intervals with scale model ridge", "sigma(x)"),
    ],
)
def test_bundle_command_with_an_interval_method(
    method: str,
    printed: str,
    described: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "bundle.joblib"
    reports = tmp_path / "reports"
    argv = ["bundle", "--synthetic", "900", "--interval-method", method]
    argv += ["--output", str(output), "--report-dir", str(reports)]
    assert main(argv) == 0
    assert printed in capsys.readouterr().out
    assert ModelBundle.load(output).interval_method == method
    record = json.loads((reports / "bundle_ridge.json").read_text(encoding="utf-8"))
    assert record["bundle"]["interval_method"] == method
    markdown = (reports / "bundle_ridge.md").read_text(encoding="utf-8")
    assert described in markdown
