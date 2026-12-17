"""Append-only log of the forecasts returned by the prediction service.

Served forecasts can only be compared with the sales they predicted if they
were recorded when they were made. The log holds one JSON object per line
and forecast, with the fields

- ``format``: version of the record layout, :data:`LOG_FORMAT`;
- ``request_id``, ``row`` and ``n_rows``: random identifier of the request,
  position of the release in it and number of its releases. The releases of a
  batch share the identifier, because their platform features count each
  other;
- ``time``: UTC time of the forecast in ISO format;
- ``endpoint``: path that answered the request;
- ``request``: the release as validated by the service;
- ``forecast``: the forecast as returned, with its interval;
- ``working_level``: miscoverage at which the interval was served, which
  differs from the nominal one after a level update of the bundle;
- ``bundle``: model, package version, creation time, interval method, release
  years of the fitting rows, number of level updates, and the fingerprints of
  the extract, the configuration and the environment of the fit
  (:func:`bundle_identity`).

The records of a request are written by one call in append mode, under a lock
within the process, so the records of concurrent requests do not mix. The
file is opened for every request, and an external tool can rotate it by
renaming. A record cut short by a full disk or a crash is closed by a line
break before the next one, so it costs one line of the log and no more. The
file is not synchronised to the disk after every request, and the last records
can be lost when the machine fails.

The log names planned releases, their publishers and their forecasts, which
are confidential before an announcement. It needs the access rights and the
retention period of such data.

:func:`read_forecast_log` reads the records back as a frame with one row per
forecast, for the comparison with observed sales in
:mod:`vgsales.evaluation.reconciliation`.
"""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import pandas as pd

from vgsales.provenance import CONFIG, DATA, ENVIRONMENT

if TYPE_CHECKING:
    from vgsales.serving.bundle import ModelBundle

LOG_FORMAT: Final = 1
REQUEST_FIELDS: Final = (
    "title",
    "console",
    "genre",
    "publisher",
    "developer",
    "release_date",
    "critic_score",
)
FORECAST_FIELDS: Final = ("prediction", "lower", "upper", "nominal_coverage")


def bundle_identity(bundle: ModelBundle) -> dict[str, Any]:
    """Describe the bundle that made a forecast as plain Python types.

    A level update changes the intervals of a bundle and none of its
    fingerprints, so the number of updates is part of the description.
    """
    digests = bundle.fingerprints
    return {
        "model": bundle.model_name,
        "version": bundle.version,
        "created": bundle.created,
        "interval_method": bundle.interval_method,
        "fitting_years": list(bundle.features.release_years),
        "level_updates": len(bundle.level_history),
        "fingerprints": {key: digests.get(key) for key in (DATA, CONFIG, ENVIRONMENT)},
    }


def utc_timestamp(time: datetime) -> str:
    """Format an aware datetime as UTC in ISO format with milliseconds."""
    if time.tzinfo is None:
        raise ValueError("time must carry a time zone")
    text = time.astimezone(timezone.utc).isoformat(timespec="milliseconds")
    return text.replace("+00:00", "Z")


class ForecastLog:
    """Writer of a forecast log for one bundle.

    Parameters
    ----------
    path : str or Path
        Log file. Its directory is created when absent, and existing records
        are kept.
    bundle : ModelBundle
        Bundle that makes the forecasts.

    Raises
    ------
    OSError
        If the file cannot be opened for writing, so that a service with an
        unusable log fails when it starts.
    """

    def __init__(self, path: str | Path, bundle: ModelBundle) -> None:
        self.path = Path(path)
        self.working_level = float(bundle.level)
        self.bundle = bundle_identity(bundle)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab"):
            pass

    def append(
        self,
        endpoint: str,
        requests: Sequence[Mapping[str, Any]],
        forecasts: Sequence[Mapping[str, Any]],
        *,
        time: datetime | None = None,
    ) -> str:
        """Record the forecasts of one request.

        Parameters
        ----------
        endpoint : str
            Path that answered the request.
        requests, forecasts : sequence of mapping
            Releases and their forecasts in the same order, as JSON types.
        time : datetime, optional
            Time of the forecasts with a time zone, by default the current
            time.

        Returns
        -------
        str
            Identifier of the request.

        Raises
        ------
        ValueError
            If the sequences are empty or differ in length, or a value has no
            JSON representation.
        OSError
            If the records cannot be written in full.
        """
        if not requests or len(requests) != len(forecasts):
            raise ValueError("a log entry needs one forecast for every release")
        request_id = uuid.uuid4().hex
        shared = {
            "time": utc_timestamp(time or datetime.now(timezone.utc)),
            "endpoint": endpoint,
        }
        lines = []
        for row, (request, forecast) in enumerate(
            zip(requests, forecasts, strict=True)
        ):
            record = {
                "format": LOG_FORMAT,
                "request_id": request_id,
                "row": row,
                "n_rows": len(requests),
                **shared,
                "request": dict(request),
                "forecast": dict(forecast),
                "working_level": self.working_level,
                "bundle": self.bundle,
            }
            lines.append(json.dumps(record, allow_nan=False) + "\n")
        self._write("".join(lines).encode("ascii"))
        return request_id

    def _write(self, data: bytes) -> None:
        # Unbuffered, so that the records reach the file in one system call.
        with self._lock, self.path.open("ab+", buffering=0) as handle:
            if handle.tell() > 0:
                handle.seek(-1, 2)
                if handle.read(1) != b"\n":
                    data = b"\n" + data
            written = handle.write(data)
        if written != len(data):
            raise OSError(
                f"wrote {written} of {len(data)} bytes to the forecast log {self.path}"
            )


def _flatten(record: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten one log record; raises when a required field is absent."""
    request, forecast, bundle = (
        record[key] for key in ("request", "forecast", "bundle")
    )
    return {
        "request_id": str(record["request_id"]),
        "row": int(record["row"]),
        "time": pd.Timestamp(record["time"]).tz_convert("UTC"),
        **{key: request[key] for key in REQUEST_FIELDS},
        "release_date": pd.Timestamp(request["release_date"]),
        **{key: float(forecast[key]) for key in FORECAST_FIELDS},
        "working_level": float(record["working_level"]),
        "model": str(bundle["model"]),
        "interval_method": str(bundle["interval_method"]),
        "bundle_version": str(bundle["version"]),
        "bundle_created": str(bundle["created"]),
        "level_updates": int(bundle["level_updates"]),
        "last_fitting_year": int(bundle["fitting_years"][1]),
    }


def read_forecast_log(path: str | Path) -> tuple[pd.DataFrame, int]:
    """Read a forecast log written by :class:`ForecastLog`.

    Parameters
    ----------
    path : str or Path
        Log file.

    Returns
    -------
    forecasts : pandas.DataFrame
        One row per record in the order of the file: the request identifier
        and row, the UTC ``time``, the fields of the request, the point
        forecast, interval and nominal coverage, the working level, and the
        model, interval method, package version, creation time, number of
        level updates and last fitting year of the bundle.
    n_invalid : int
        Number of non-empty lines that hold no complete record, such as a
        record cut short by a crash. They are left out.

    Raises
    ------
    FileNotFoundError
        If ``path`` is not a file.
    ValueError
        If a record has another format than :data:`LOG_FORMAT`, or the file
        holds no record.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"forecast log not found: {path}")
    rows, n_invalid = [], 0
    with path.open(encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                layout = record["format"]
            except (ValueError, TypeError, KeyError):
                n_invalid += 1
                continue
            if layout != LOG_FORMAT:
                raise ValueError(
                    f"{path}, line {number}: record format {layout!r}, this "
                    f"version reads format {LOG_FORMAT}"
                )
            try:
                rows.append(_flatten(record))
            except (ValueError, TypeError, KeyError, IndexError, AttributeError):
                n_invalid += 1
    if not rows:
        raise ValueError(f"{path} holds no forecast records")
    return pd.DataFrame(rows), n_invalid
