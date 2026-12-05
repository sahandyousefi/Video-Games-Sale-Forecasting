"""SHA-256 fingerprints of the raw extract and of the configuration.

Every report and every saved model records two digests, so that results can
be traced to the exact inputs that produced them:

- the data fingerprint, the SHA-256 digest of the raw extract. For a file it
  is the digest of its bytes, which can be checked against the published
  checksum of the download with ``sha256sum``. For a frame that never
  touched the disk, such as the output of the synthetic generator, it is the
  digest of its CSV serialisation (no index, ``\\n`` line endings, UTF-8),
  which equals the file digest of the same frame written with
  ``to_csv(index=False, lineterminator="\\n")``;
- the configuration fingerprint, the SHA-256 digest of the configuration
  serialised as canonical JSON (sorted keys, no whitespace, ASCII only).
  Comments and key order in the YAML file do not change it; any changed
  value does. Tuned parameters applied with ``--tuned`` are recorded
  separately and are not part of it.

Reports show the first :data:`SHORT_LENGTH` hexadecimal digits of each
digest; JSON files and bundles keep the full digest.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import pandas as pd

from vgsales.config import Config

DATA: Final = "data"
CONFIG: Final = "config"
SHORT_LENGTH: Final = 12
_CHUNK: Final = 1 << 20


def file_digest(path: str | Path) -> str:
    """Return the SHA-256 digest of a file's bytes as hexadecimal.

    Raises
    ------
    FileNotFoundError
        If ``path`` is not a file.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frame_digest(frame: pd.DataFrame) -> str:
    """Return the SHA-256 digest of the CSV serialisation of ``frame``."""
    text = frame.to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def config_digest(config: Config | Mapping[str, Any]) -> str:
    """Return the SHA-256 digest of a configuration as canonical JSON.

    Parameters
    ----------
    config : Config or mapping
        Configuration object, or its :meth:`Config.to_dict` output.
    """
    data = config.to_dict() if isinstance(config, Config) else dict(config)
    text = json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    )
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def fingerprints(
    data: str | None, config: Config | Mapping[str, Any]
) -> dict[str, str | None]:
    """Return the data and configuration fingerprints of one run.

    Parameters
    ----------
    data : str or None
        Digest of the raw extract, from :func:`file_digest` or
        :func:`frame_digest`; None when unknown.
    config : Config or mapping
        Configuration of the run.

    Returns
    -------
    dict
        Keys :data:`DATA` and :data:`CONFIG`.
    """
    return {DATA: data, CONFIG: config_digest(config)}


def short(digest: str | None) -> str:
    """Return the first :data:`SHORT_LENGTH` digits of a digest, or ``unknown``."""
    return digest[:SHORT_LENGTH] if digest else "unknown"
