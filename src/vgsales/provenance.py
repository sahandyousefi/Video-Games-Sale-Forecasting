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

The same data and configuration can give different results under different
library versions, for example after a change in the default of an
estimator or in the tree construction of a boosting library. Every run
therefore also records its environment (:func:`environment`): the Python
version, the operating system and machine type, and the versions of the
installed libraries of :data:`LIBRARIES`. The environment fingerprint is the
SHA-256 digest of that record as canonical JSON. A bundle loaded under
other versions of the libraries it recorded raises a warning
(:func:`environment_differences`), since joblib files are only guaranteed to
load correctly with the versions that wrote them.

The service image installs the versions pinned in ``constraints/service.txt``.
:func:`pin_violations` compares the distributions installed in an environment
with such a file (:func:`read_pins`), including indirect dependencies, which
the environment record leaves out.

Reports show the first :data:`SHORT_LENGTH` hexadecimal digits of each
digest; JSON files and bundles keep the full digest.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
from collections.abc import Collection, Mapping, Sequence
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Final

import pandas as pd

from vgsales.config import Config

DATA: Final = "data"
CONFIG: Final = "config"
ENVIRONMENT: Final = "environment"
# Distributions whose versions can change a fitted model, a score or a report.
LIBRARIES: Final = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "PyYAML",
    "xgboost",
    "lightgbm",
    "catboost",
    "torch",
    "optuna",
    "shap",
    "mlflow",
    "fastapi",
    "pydantic",
    "matplotlib",
)
# Distributions that a constraints file leaves open: the package itself and the
# installers, which are not imported at run time.
UNPINNED: Final = ("vgsales", "pip", "setuptools", "wheel")
SHORT_LENGTH: Final = 12
_CHUNK: Final = 1 << 20
_PIN: Final = re.compile(
    r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*(?P<version>[A-Za-z0-9.+!_-]+)"
)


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


def _json_digest(data: Mapping[str, Any]) -> str:
    text = json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    )
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def config_digest(config: Config | Mapping[str, Any]) -> str:
    """Return the SHA-256 digest of a configuration as canonical JSON.

    Parameters
    ----------
    config : Config or mapping
        Configuration object, or its :meth:`Config.to_dict` output.
    """
    return _json_digest(config.to_dict() if isinstance(config, Config) else config)


def library_version(name: str) -> str | None:
    """Return the installed version of distribution ``name``, or None."""
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def environment(libraries: Sequence[str] = LIBRARIES) -> dict[str, Any]:
    """Describe the Python version, the platform and the installed libraries.

    Parameters
    ----------
    libraries : sequence of str, default LIBRARIES
        Distribution names to look up; those not installed are left out.

    Returns
    -------
    dict
        Keys ``python``, ``platform`` (operating system and machine type)
        and ``libraries``, a mapping of distribution name to version in the
        order of ``libraries``.
    """
    versions = {name: library_version(name) for name in libraries}
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "libraries": {name: v for name, v in versions.items() if v is not None},
    }


def environment_digest(record: Mapping[str, Any]) -> str:
    """Return the SHA-256 digest of an :func:`environment` record."""
    return _json_digest(record)


def environment_differences(
    recorded: Mapping[str, Any], current: Mapping[str, Any]
) -> list[str]:
    """List the versions that differ between two environment records.

    Only Python and the libraries present in both records are compared: a
    library missing from one of them was either not needed or fails on its
    own when it is imported.

    Parameters
    ----------
    recorded, current : mapping
        Outputs of :func:`environment`, for example the record of a bundle
        and the environment that loads it.

    Returns
    -------
    list of str
        Entries ``"<name> <recorded> -> <current>"``, empty when the
        compared versions agree.
    """
    changes = []
    if recorded.get("python") != current.get("python"):
        changes.append(f"Python {recorded.get('python')} -> {current.get('python')}")
    old = dict(recorded.get("libraries") or {})
    new = dict(current.get("libraries") or {})
    for name in old:
        if name in new and old[name] != new[name]:
            changes.append(f"{name} {old[name]} -> {new[name]}")
    return changes


def _canonical_name(name: str) -> str:
    """Return the normalized form of a distribution name (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def installed_versions() -> dict[str, str]:
    """Return the version of every installed distribution by normalized name."""
    versions: dict[str, str] = {}
    for dist in importlib_metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            # Distributions come in the order of sys.path, so the first one wins.
            versions.setdefault(_canonical_name(name), dist.version)
    return dict(sorted(versions.items()))


def read_pins(path: str | Path) -> dict[str, str]:
    """Read the pinned versions of a pip constraints file.

    Parameters
    ----------
    path : str or Path
        File with one ``name==version`` entry per line. Comments, blank
        lines and environment markers are ignored.

    Returns
    -------
    dict of str to str
        Pinned version by normalized distribution name.

    Raises
    ------
    ValueError
        If an entry is not an exact pin, if a distribution is pinned twice
        or if the file holds no pins.
    """
    pins: dict[str, str] = {}
    text = Path(path).read_text(encoding="utf-8")
    for number, line in enumerate(text.splitlines(), start=1):
        entry = re.sub(r"(^|\s)#.*", "", line).split(";")[0].strip()
        if not entry:
            continue
        match = _PIN.fullmatch(entry)
        if match is None:
            raise ValueError(f"{path}:{number}: expected name==version, got {entry!r}")
        name = _canonical_name(match["name"])
        if name in pins:
            raise ValueError(f"{path}:{number}: {name} is pinned twice")
        pins[name] = match["version"]
    if not pins:
        raise ValueError(f"{path} pins no versions")
    return pins


def pin_violations(
    pins: Mapping[str, str],
    installed: Mapping[str, str],
    ignore: Collection[str] = UNPINNED,
) -> list[str]:
    """List the installed distributions that depart from their pins.

    A pinned distribution that is not installed is no violation, since a
    constraints file covers all optional extras. An installed distribution
    without a pin is one, because the next build can install another version
    of it.

    Parameters
    ----------
    pins : mapping of str to str
        Pinned versions, from :func:`read_pins`.
    installed : mapping of str to str
        Installed versions, from :func:`installed_versions`.
    ignore : collection of str, default UNPINNED
        Distributions that need no pin.

    Returns
    -------
    list of str
        Entries ``"<name> <pinned> -> <installed>"`` and ``"<name>
        <installed> is not pinned"``, empty when every version is pinned.
    """
    violations = []
    for name, version in installed.items():
        if name in ignore:
            continue
        if name not in pins:
            violations.append(f"{name} {version} is not pinned")
        elif pins[name] != version:
            violations.append(f"{name} {pins[name]} -> {version}")
    return violations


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


def provenance(
    data: str | None, config: Config | Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Return the fingerprints and the environment of one run.

    Parameters
    ----------
    data : str or None
        Digest of the raw extract; None when unknown.
    config : Config or mapping
        Configuration of the run.

    Returns
    -------
    dict
        ``fingerprints``, the output of :func:`fingerprints` with the
        environment digest under :data:`ENVIRONMENT`, and
        :data:`ENVIRONMENT`, the :func:`environment` record, as stored in
        the metadata of reports and bundles.
    """
    record = environment()
    digests: dict[str, Any] = dict(fingerprints(data, config))
    digests[ENVIRONMENT] = environment_digest(record)
    return {"fingerprints": digests, ENVIRONMENT: record}


def short(digest: str | None) -> str:
    """Return the first :data:`SHORT_LENGTH` digits of a digest, or ``unknown``."""
    return digest[:SHORT_LENGTH] if digest else "unknown"
