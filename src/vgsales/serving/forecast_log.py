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
"""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from vgsales.provenance import CONFIG, DATA, ENVIRONMENT

if TYPE_CHECKING:
    from vgsales.serving.bundle import ModelBundle

LOG_FORMAT: Final = 1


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
