import json
from pathlib import Path

import joblib
import pytest

from vgsales.serving import bundle as bundle_module
from vgsales.serving.bundle import ModelBundle
from vgsales.serving.manifest import (
    KEY_VARIABLE,
    MANIFEST_FORMAT,
    ManifestError,
    manifest_path,
    verify_manifest,
    write_manifest,
)


@pytest.fixture
def artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv(KEY_VARIABLE, raising=False)
    path = tmp_path / "artifact.joblib"
    joblib.dump({"weights": [1.0, 2.0, 3.0]}, path)
    return path


def test_manifest_records_the_digest_and_size(artifact: Path) -> None:
    target = write_manifest(artifact)
    assert target == manifest_path(artifact)
    assert target.name == "artifact.joblib.manifest.json"
    manifest = json.loads(target.read_text(encoding="utf-8"))
    assert manifest["format"] == MANIFEST_FORMAT
    assert manifest["size"] == artifact.stat().st_size
    assert len(manifest["sha256"]) == 64
    assert manifest["signature"] is None
    assert verify_manifest(artifact) == manifest


def test_changed_or_unlisted_files_are_rejected(artifact: Path) -> None:
    with pytest.raises(ManifestError, match="no manifest"):
        verify_manifest(artifact)
    write_manifest(artifact)
    with artifact.open("ab") as handle:
        handle.write(b"\x00")
    with pytest.raises(ManifestError, match="does not match"):
        verify_manifest(artifact)
    manifest_path(artifact).write_text("{", encoding="utf-8")
    with pytest.raises(ManifestError, match="not valid JSON"):
        verify_manifest(artifact)
    manifest_path(artifact).write_text('{"format": 1}', encoding="utf-8")
    with pytest.raises(ManifestError, match="lacks the fields"):
        verify_manifest(artifact)
    with pytest.raises(FileNotFoundError):
        verify_manifest(artifact.with_name("missing.joblib"))


def test_signed_manifests_verify_under_the_key_only(
    artifact: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(KEY_VARIABLE, "first key")
    write_manifest(artifact)
    signature = verify_manifest(artifact)["signature"]
    assert signature["algorithm"] == "hmac-sha256"
    with pytest.raises(ManifestError, match="does not verify"):
        verify_manifest(artifact, key=b"second key")
    monkeypatch.delenv(KEY_VARIABLE)
    with pytest.warns(UserWarning, match="not verified"):
        verify_manifest(artifact)
    # A signed field changed after signing breaks the tag.
    target = manifest_path(artifact)
    manifest = json.loads(target.read_text(encoding="utf-8"))
    target.write_text(json.dumps({**manifest, "version": "9.9"}), encoding="utf-8")
    with pytest.raises(ManifestError, match="does not verify"):
        verify_manifest(artifact, key=b"first key")


def test_unsigned_manifests_are_rejected_when_a_key_is_set(
    artifact: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(artifact)
    monkeypatch.setenv(KEY_VARIABLE, "key")
    with pytest.raises(ManifestError, match="not signed"):
        verify_manifest(artifact)


def test_bundles_are_checked_before_they_are_unpickled(
    artifact: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(artifact)
    artifact.write_bytes(b"replaced")

    def refuse(path: Path) -> None:
        raise AssertionError("the file was unpickled")

    monkeypatch.setattr(bundle_module.joblib, "load", refuse)
    with pytest.raises(ManifestError, match="does not match"):
        ModelBundle.load(artifact)
