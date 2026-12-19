import json
from pathlib import Path

import pytest

from vgsales.config import DEFAULT_CONFIG_PATH, load_config

ROOT = DEFAULT_CONFIG_PATH.parents[1]
EDA = ROOT / "notebooks" / "01_eda.ipynb"
MODELING = ROOT / "notebooks" / "02_modeling.ipynb"
INTERVALS = ROOT / "notebooks" / "03_intervals.ipynb"
DECISIONS = ROOT / "notebooks" / "04_decisions.ipynb"
RECALIBRATION = ROOT / "notebooks" / "05_recalibration.ipynb"
CONFORMAL = ROOT / "notebooks" / "06_conformal_distributions.ipynb"
MODEL_RISK = ROOT / "notebooks" / "07_model_risk.ipynb"


def _cells(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


def _run(path: Path) -> dict[str, object]:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if (ROOT / load_config().data.raw_path).is_file():
        pytest.skip("the real extract is present; run the notebook directly")
    namespace: dict[str, object] = {}
    for index, cell in enumerate(_cells(path)):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            exec(compile(source, f"{path.name}[{index}]", "exec"), namespace)
    plt.close("all")
    return namespace


@pytest.mark.parametrize(
    "path",
    [EDA, MODELING, INTERVALS, DECISIONS, RECALIBRATION, CONFORMAL, MODEL_RISK],
    ids=lambda path: path.stem,
)
def test_notebook_is_committed_without_outputs(path: Path) -> None:
    for cell in _cells(path):
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


def test_eda_notebook_runs_on_synthetic_data() -> None:
    namespace = _run(EDA)
    assert namespace["SOURCE"] == "synthetic"
    assert len(namespace["frame"]) > 0


def test_modeling_notebook_runs_on_synthetic_data() -> None:
    namespace = _run(MODELING)
    assert namespace["SOURCE"] == "synthetic"
    assert namespace["SELECTED"] in namespace["candidates"]
    assert len(namespace["intervals"]) == len(namespace["y_test"])
    forecast = namespace["forecast"]
    assert len(forecast) == 2
    assert (forecast["lower"] <= forecast["prediction"]).all()
    assert (forecast["prediction"] <= forecast["upper"]).all()
    assert namespace["bundle"].features.unseen(
        namespace["bundle"].build_features(namespace["requests"])
    ) == {"developer": ["Unseen Studio"]}


def test_intervals_notebook_runs_on_synthetic_data() -> None:
    namespace = _run(INTERVALS)
    assert namespace["SOURCE"] == "synthetic"
    available = namespace["available"]
    assert {"conformal", "mondrian", "normalized", "gaussian"} <= set(available)
    assert set(namespace["comparison"].index) == set(available)
    bundle = namespace["bundle"]
    years = [step.release_year for step in bundle.level_history]
    assert years == sorted(years)
    assert years[0] > bundle.features.release_years[1]
    assert bundle.level == pytest.approx(bundle.level_history[-1].next_level)


def test_decisions_notebook_runs_on_synthetic_data() -> None:
    namespace = _run(DECISIONS)
    assert namespace["SOURCE"] == "synthetic"
    assert set(namespace["comparison"].index) == {"gaussian", "student_t"}
    student_t = namespace["fits"]["student_t"]
    assert 1.5 <= student_t.df_ <= 200.0
    simulation = namespace["simulation"]
    assert simulation.n_replications == namespace["N_REPLICATIONS"]
    assert (simulation.sequential_summary()["within_bound"] == 1.0).all()
    summary = namespace["decisions"].summary()
    rules = set(summary.index.get_level_values("rule"))
    assert rules == {"point", "point_markup", *namespace["DISTRIBUTIONS"]}


def test_recalibration_notebook_runs_on_synthetic_data() -> None:
    namespace = _run(RECALIBRATION)
    assert namespace["SOURCE"] == "synthetic"
    methods = namespace["METHODS"]
    assert {"gaussian", "student_t", "recalibrated"} <= set(methods)
    assert ("mlp_mixture" in methods) == namespace["HAS_TORCH"]
    backtests = namespace["backtests"]
    assert list(backtests.index) == methods
    n_rows = len(namespace["results"]["student_t"].predictions)
    assert (backtests["n"] == n_rows).all()
    summary = namespace["decisions"].murphy_summary()
    rules = set(summary.index.get_level_values("rule"))
    assert rules == {"point_markup", *namespace["DECISION_RULES"]}
    integrals = namespace["integrals"]
    assert integrals["area_cost"].to_numpy() == pytest.approx(
        integrals["cost"].to_numpy()
    )


def test_model_risk_notebook_runs_on_synthetic_data() -> None:
    namespace = _run(MODEL_RISK)
    assert namespace["SOURCE"] == "synthetic"
    model_set = namespace["model_set"]
    assert set(model_set.table.index) == set(namespace["MODELS"])
    assert model_set.members[0] == model_set.table.index[0]
    assert namespace["inside"].all()

    outcomes = namespace["outcomes"]
    counts = outcomes.counts()
    assert namespace["n_invalid"] == 0
    assert sum(counts.values()) == len(namespace["queue"])
    assert counts["scored"] > 0 and counts["superseded"] > 0
    assert counts["late"] == counts["in_sample"] == counts["absent"] == 0
    assert list(outcomes.by_bundle()["level_updates"]) == [0, 1]

    tail = namespace["tail"]
    assert tail.shape_low <= tail.shape <= tail.shape_high
    assert len(namespace["tails"].folds) == len(namespace["results"]["ridge"].per_fold)
