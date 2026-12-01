import json
from pathlib import Path

import pytest

from vgsales.config import DEFAULT_CONFIG_PATH, load_config

ROOT = DEFAULT_CONFIG_PATH.parents[1]
EDA = ROOT / "notebooks" / "01_eda.ipynb"
MODELING = ROOT / "notebooks" / "02_modeling.ipynb"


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


@pytest.mark.parametrize("path", [EDA, MODELING], ids=lambda path: path.stem)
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
