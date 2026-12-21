"""SHA-256 manifest of a bundle file, verified before the file is unpickled.

A bundle is a pickle, and unpickling runs code that the file names, so a file
must be checked before :func:`joblib.load` reads it. :func:`write_manifest`
writes a JSON file next to the bundle, ``<bundle>.manifest.json``, with the
SHA-256 digest and the size of the bundle's bytes. :func:`verify_manifest`
recomputes both and raises :class:`ManifestError` on a difference or a missing
manifest, so a truncated, corrupted or replaced file is never unpickled.

A digest detects changes to the bundle but not a replacement of both files.
When the environment variable ``VGSALES_BUNDLE_KEY`` holds a secret key, the
manifest also carries an HMAC-SHA256 tag of its other fields under that key
(RFC 2104), and verification with the key set requires a valid tag. Without the
key a signed manifest is checked by its digest only, with a warning. The key is
read from the environment so that it never enters a configuration file, a
report or the image.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from vgsales import __version__
from vgsales.provenance import file_digest

__all__ = [
    "KEY_VARIABLE",
    "MANIFEST_FORMAT",
    "MANIFEST_SUFFIX",
    "ManifestError",
    "manifest_path",
    "signing_key",
    "verify_manifest",
    "write_manifest",
]

KEY_VARIABLE: Final = "VGSALES_BUNDLE_KEY"
MANIFEST_SUFFIX: Final = ".manifest.json"
MANIFEST_FORMAT: Final = 1
ALGORITHM: Final = "hmac-sha256"
_SIGNED: Final = ("format", "sha256", "size", "created", "version")


class ManifestError(ValueError):
    """The manifest of a bundle is missing, malformed or does not match it."""


def manifest_path(path: str | Path) -> Path:
    """Return the path of the manifest of the bundle at ``path``."""
    path = Path(path)
    return path.with_name(path.name + MANIFEST_SUFFIX)


def signing_key() -> bytes | None:
    """Return the key in ``VGSALES_BUNDLE_KEY``, None when it is unset or empty."""
    value = os.environ.get(KEY_VARIABLE, "")
    return value.encode("utf-8") if value else None


def _tag(fields: dict[str, Any], key: bytes) -> str:
    message = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).hexdigest()


def write_manifest(path: str | Path, key: bytes | None = None) -> Path:
    """Write the manifest of the bundle at ``path`` and return its path.

    Parameters
    ----------
    path : str or Path
        Bundle file.
    key : bytes, optional
        Signing key. Defaults to :func:`signing_key`; without a key the
        manifest is not signed.

    Returns
    -------
    Path
        Path of the manifest, ``<path>.manifest.json``.
    """
    path = Path(path)
    fields: dict[str, Any] = {
        "format": MANIFEST_FORMAT,
        "sha256": file_digest(path),
        "size": path.stat().st_size,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": __version__,
    }
    key = signing_key() if key is None else key
    signature = (
        None if key is None else {"algorithm": ALGORITHM, "tag": _tag(fields, key)}
    )
    target = manifest_path(path)
    text = json.dumps({**fields, "signature": signature}, indent=2) + "\n"
    target.write_text(text, encoding="utf-8")
    return target


def _read(path: Path) -> dict[str, Any]:
    target = manifest_path(path)
    if not target.is_file():
        raise ManifestError(
            f"no manifest for {path}: expected {target}. Bundles are verified "
            "before they are unpickled; write the manifest of a trusted file with "
            "vgsales.serving.manifest.write_manifest"
        )
    try:
        manifest = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ManifestError(f"{target} is not valid JSON: {error}") from error
    if not isinstance(manifest, dict):
        raise ManifestError(f"{target} does not hold a JSON object")
    missing = [name for name in (*_SIGNED, "signature") if name not in manifest]
    if missing:
        raise ManifestError(f"{target} lacks the fields {missing}")
    if manifest["format"] != MANIFEST_FORMAT:
        raise ManifestError(f"{target} is not a manifest of format {MANIFEST_FORMAT}")
    return manifest


def verify_manifest(path: str | Path, key: bytes | None = None) -> dict[str, Any]:
    """Check the bundle at ``path`` against its manifest without unpickling it.

    Parameters
    ----------
    path : str or Path
        Bundle file.
    key : bytes, optional
        Key that the signature must verify under. Defaults to
        :func:`signing_key`.

    Returns
    -------
    dict
        The manifest.

    Raises
    ------
    FileNotFoundError
        If the bundle does not exist.
    ManifestError
        If the manifest is missing or malformed, the size or digest of the file
        differs from it, or a key is set and the manifest is unsigned or its
        tag does not verify.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"model bundle not found: {path}")
    manifest = _read(path)
    if path.stat().st_size != manifest["size"] or (
        not hmac.compare_digest(file_digest(path), str(manifest["sha256"]))
    ):
        raise ManifestError(
            f"{path} does not match its manifest: the file changed after it was written"
        )
    key = signing_key() if key is None else key
    signature = manifest["signature"]
    if key is None:
        if signature is not None:
            warnings.warn(
                f"the signature of {path} is not verified: {KEY_VARIABLE} is not set",
                UserWarning,
                stacklevel=2,
            )
        return manifest
    if not isinstance(signature, dict) or signature.get("algorithm") != ALGORITHM:
        raise ManifestError(f"{path} is not signed, and {KEY_VARIABLE} is set")
    expected = _tag({name: manifest[name] for name in _SIGNED}, key)
    if not hmac.compare_digest(expected, str(signature.get("tag", ""))):
        raise ManifestError(f"the signature of {path} does not verify under the key")
    return manifest
