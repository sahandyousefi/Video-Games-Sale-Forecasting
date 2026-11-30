import importlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def instructions(path: Path) -> list[tuple[str, str]]:
    """Dockerfile instructions as (keyword, arguments), continuations joined."""
    joined, pending = [], ""
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            pending += stripped[:-1] + " "
            continue
        joined.append(pending + stripped)
        pending = ""
    return [
        (keyword.upper(), arguments.strip())
        for keyword, arguments in (line.split(None, 1) for line in joined)
    ]


def final_stage(steps: list[tuple[str, str]]) -> list[tuple[str, str]]:
    starts = [i for i, (keyword, _) in enumerate(steps) if keyword == "FROM"]
    return steps[starts[-1] :]


def arguments(steps: list[tuple[str, str]], keyword: str) -> list[str]:
    return [args for key, args in steps if key == keyword]


def build_context() -> set[str]:
    lines = (ROOT / ".dockerignore").read_text().splitlines()
    patterns = [line.strip() for line in lines if line.strip()]
    patterns = [line for line in patterns if not line.startswith("#")]
    assert patterns[0] == "*", "the build context should be an allowlist"
    return {line[1:].rstrip("/") for line in patterns if line.startswith("!")}


@pytest.fixture(scope="module")
def steps() -> list[tuple[str, str]]:
    return instructions(ROOT / "Dockerfile")


def test_final_stage_is_slim_and_runs_as_non_root(
    steps: list[tuple[str, str]],
) -> None:
    stage = final_stage(steps)
    assert "-slim" in stage[0][1]
    users = arguments(stage, "USER")
    assert users, "the final stage should set USER"
    assert users[-1].split(":")[0] not in {"root", "0"}
    assert arguments(stage, "HEALTHCHECK")


def test_command_starts_the_bundle_service(steps: list[tuple[str, str]]) -> None:
    pytest.importorskip("fastapi")
    (command,) = arguments(final_stage(steps), "CMD")
    argv = json.loads(command)
    assert argv[:2] == ["uvicorn", "--factory"]
    module, name = argv[2].split(":")
    assert callable(getattr(importlib.import_module(module), name))
    from vgsales.serving.api import BUNDLE_VARIABLE

    environment = " ".join(arguments(final_stage(steps), "ENV"))
    assert f"{BUNDLE_VARIABLE}=" in environment


def test_build_copies_only_the_package_sources(steps: list[tuple[str, str]]) -> None:
    copied = set()
    for args in arguments(steps, "COPY"):
        if args.startswith("--from"):
            continue
        *sources, _ = args.split()
        copied.update(source.rstrip("/") for source in sources)
    # pyproject.toml names the readme and the license file, so both are needed.
    assert {"pyproject.toml", "README.md", "LICENSE", "src"} <= copied
    assert copied <= build_context()
