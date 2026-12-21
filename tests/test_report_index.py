import shutil
import subprocess
from pathlib import Path

import pytest

from vgsales.cli import main
from vgsales.evaluation.report_index import (
    INDEX_MARKDOWN,
    PIPELINE,
    collect_figures,
    collect_reports,
    fingerprint_notes,
    index_markdown,
    read_entry,
    write_index,
)

ROOT = Path(__file__).resolve().parents[1]


def report(
    directory: Path,
    name: str,
    title: str,
    source: str = "synthetic",
    data: str | None = "65dd1530de86",
    config: str = "0a1b2c3d4e5f",
    environment: str | None = "9e8d7c6b5a49",
) -> Path:
    path = directory / name
    recorded = f", environment `{environment}`" if environment else ""
    fingerprints = (
        f"- Fingerprints (SHA-256, first 12 digits): data `{data}`, "
        f"configuration `{config}`{recorded}\n"
        if data
        else ""
    )
    path.write_text(
        f"# {title}\n\n- Source: {source}\n"
        "- Package version 0.1.0, generated 2026-12-03T10:00:00Z\n"
        f"{fingerprints}\nBody.\n",
        encoding="utf-8",
    )
    return path


def test_entries_follow_the_pipeline_order(tmp_path: Path) -> None:
    report(tmp_path, "drift_report.md", "Drift report")
    report(tmp_path, "holdout_ridge.md", "Holdout scores: ridge")
    report(tmp_path, "cv_comparison.md", "Model comparison")
    report(tmp_path, "notes.md", "Notes")
    report(tmp_path, "README.md", "Readme")
    (tmp_path / "cv_metrics.json").write_text("{}", encoding="utf-8")
    (tmp_path / "drift_report.json").write_text("{}", encoding="utf-8")
    (tmp_path / "examples").mkdir()
    report(tmp_path / "examples", "cv_comparison.md", "Nested")
    entries = collect_reports(tmp_path)
    assert [e.path.name for e in entries] == [
        "cv_comparison.md",
        "holdout_ridge.md",
        "drift_report.md",
        "notes.md",
    ]
    assert [e.command for e in entries] == ["evaluate", "train", "drift", ""]
    assert entries[0].data == tmp_path / "cv_metrics.json"
    assert entries[1].data is None
    assert entries[2].data == tmp_path / "drift_report.json"
    assert entries[-1].step == len(PIPELINE)


def test_read_entry_parses_the_report_header(tmp_path: Path) -> None:
    entry = read_entry(report(tmp_path, "ablation_ridge.md", "Ablation: ridge"))
    assert (entry.command, entry.title, entry.source) == (
        "ablation",
        "Ablation: ridge",
        "synthetic",
    )
    assert (entry.version, entry.created) == ("0.1.0", "2026-12-03T10:00:00Z")
    assert entry.environment_fingerprint == "9e8d7c6b5a49"
    assert (entry.data_fingerprint, entry.config_fingerprint) == (
        "65dd1530de86",
        "0a1b2c3d4e5f",
    )
    bare = tmp_path / "challenge_a_vs_b.md"
    bare.write_text("no header\n", encoding="utf-8")
    entry = read_entry(bare)
    assert (entry.title, entry.source, entry.version, entry.created) == (
        "challenge_a_vs_b",
        "unknown",
        "unknown",
        "unknown",
    )
    assert (entry.data_fingerprint, entry.config_fingerprint) == ("unknown",) * 2


def test_index_lists_reports_figures_and_mixed_sources(tmp_path: Path) -> None:
    report(tmp_path, "cv_comparison.md", "Model comparison", source="data/raw.csv")
    report(tmp_path, "interval_comparison.md", "Intervals")
    (tmp_path / "interval_metrics.json").write_text("{}", encoding="utf-8")
    figures = tmp_path / "figures"
    figures.mkdir()
    (figures / "interval_coverage.png").write_bytes(b"png")
    (figures / "notes.txt").write_text("x", encoding="utf-8")
    assert collect_figures(tmp_path) == [figures / "interval_coverage.png"]
    markdown = index_markdown(tmp_path, created="2026-12-03T12:00:00Z")
    for text in (
        "# Report index",
        "- 2 reports, listed in the order of the pipeline",
        "- Index generated 2026-12-03T12:00:00Z",
        "more than one data source (data/raw.csv, synthetic)",
        "Reports with source synthetic describe the generator",
        "| evaluate | [cv_comparison.md](cv_comparison.md) | Model comparison |",
        "[interval_metrics.json](interval_metrics.json)",
        "## Figures",
        "- [figures/interval_coverage.png](figures/interval_coverage.png)",
    ):
        assert text in markdown
    assert markdown.index("cv_comparison.md") < markdown.index("interval_comparison")
    path = write_index(tmp_path, created="2026-12-03T12:00:00Z")
    assert path == tmp_path / INDEX_MARKDOWN
    assert path.read_text(encoding="utf-8") == markdown
    assert [e.path.name for e in collect_reports(tmp_path)] == [
        "cv_comparison.md",
        "interval_comparison.md",
    ]


def test_index_flags_mixed_and_missing_fingerprints(tmp_path: Path) -> None:
    report(tmp_path, "cv_comparison.md", "Model comparison")
    report(tmp_path, "holdout_ridge.md", "Holdout", data="111111111111")
    report(tmp_path, "seed_stability.md", "Seeds", config="222222222222")
    report(tmp_path, "drift_report.md", "Drift", data=None)
    entries = collect_reports(tmp_path)
    notes = fingerprint_notes(entries)
    assert notes == [
        "The reports were computed from 2 different extracts (111111111111, "
        "65dd1530de86); results computed from different extracts are not "
        "comparable.",
        "The reports were computed from 2 different configurations "
        "(0a1b2c3d4e5f, 222222222222); results computed from different "
        "configurations are not comparable.",
        "1 of 4 reports carry no fingerprint and cannot be checked against the "
        "others: drift_report.md.",
        "1 of 4 reports record no environment: drift_report.md.",
    ]
    markdown = index_markdown(tmp_path, created="2026-12-03T12:00:00Z")
    assert all(f"- {note}" in markdown for note in notes)
    assert "| extract | config | environment |" in markdown
    assert "| 111111111111 | 0a1b2c3d4e5f | 9e8d7c6b5a49 |" in markdown
    same = tmp_path / "same"
    same.mkdir()
    report(same, "cv_comparison.md", "Model comparison")
    report(same, "holdout_ridge.md", "Holdout")
    assert fingerprint_notes(collect_reports(same)) == []


def test_index_flags_mixed_and_missing_environments(tmp_path: Path) -> None:
    report(tmp_path, "cv_comparison.md", "Model comparison")
    report(tmp_path, "holdout_ridge.md", "Holdout", environment="333333333333")
    report(tmp_path, "drift_report.md", "Drift", environment=None)
    entries = collect_reports(tmp_path)
    assert entries[-1].environment_fingerprint == "unknown"
    assert fingerprint_notes(entries) == [
        "The reports were computed under 2 different environments "
        "(333333333333, 9e8d7c6b5a49); the Python and library versions of each "
        "are listed in its header, and results can differ between versions.",
        "1 of 3 reports record no environment: drift_report.md.",
    ]


def test_index_needs_reports(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no reports"):
        index_markdown(tmp_path)
    with pytest.raises(FileNotFoundError, match="not found"):
        collect_reports(tmp_path / "missing")


def test_index_command_indexes_the_reports_of_a_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reports = tmp_path / "reports"
    argv = ["--synthetic", "900", "--report-dir", str(reports)]
    assert main(["ablation", *argv]) == 0
    assert (
        main(
            [
                "challenge",
                "--champion",
                "group_median",
                "--challenger",
                "ridge",
                "--n-resamples",
                "50",
                *argv,
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main(["index", "--report-dir", str(reports)]) == 0
    out = capsys.readouterr().out
    assert "ablation   ablation_ridge.md  (synthetic; data " in out
    entries = collect_reports(reports)
    assert len({(e.data_fingerprint, e.config_fingerprint) for e in entries}) == 1
    assert "unknown" not in (entries[0].data_fingerprint, entries[0].config_fingerprint)
    index = (reports / INDEX_MARKDOWN).read_text(encoding="utf-8")
    assert index.index("ablation_ridge.md") < index.index("challenge_group_median")
    assert "different extracts" not in index
    assert "carry no fingerprint" not in index
    assert "environment" not in index.split("## Reports")[0]
    assert len({e.environment_fingerprint for e in entries}) == 1
    assert entries[0].environment_fingerprint != "unknown"
    report_text = (reports / "ablation_ridge.md").read_text(encoding="utf-8")
    assert "- Environment: Python " in report_text
    assert main(["index", "--report-dir", str(tmp_path / "missing")]) == 1


@pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")
def test_make_reproduce_runs_the_pipeline_in_order(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            "make",
            "-n",
            "reproduce",
            "SYNTHETIC=500",
            f"REPORT_DIR={tmp_path / 'reports'}",
            f"MODEL_DIR={tmp_path / 'models'}",
            "MODEL=lightgbm",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    commands = [
        line.split("-m vgsales ", 1)[1].split()[0]
        for line in result.stdout.splitlines()
        if "-m vgsales " in line
    ]
    assert commands == [
        "evaluate",
        "recency",
        "ablation",
        "monotone",
        "censoring",
        "train",
        "challenge",
        "seeds",
        "intervals",
        "slate",
        "decisions",
        "events",
        "bundle",
        "explain",
        "series",
        "drift",
        "index",
    ]
    apart = {"tune", "reconcile"}
    pipeline = [command for _, command, _ in PIPELINE if command not in apart]
    assert pipeline == commands[:-1]
    assert "--synthetic 500" in result.stdout
    assert f"{tmp_path / 'models'}/synthetic_lightgbm_bundle.joblib" in result.stdout
