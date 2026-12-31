"""Atomic single-JSON logs without retaining or parsing historical updates."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any


class UpdateLog:
    """Single writer for a new run; keep only byte offsets, never old records.

    Each write copies the unchanged prefix in bounded chunks and streams the
    current record to a temporary file. Atomic replacement keeps the published
    JSON readable if serialization fails or the process stops mid-write. Disk
    I/O grows with the file, but historical records do not consume Python RAM.
    A continuation uses a new file with start_update set to its checkpoint.
    Historical records remain in the original run; existing files are never opened
    for append or overwritten by a new writer.
    """

    COPY_BYTES = 1024 * 1024
    TAIL = b"\n]}\n"

    def __init__(self, path: Path, metadata: dict[str, Any], *, start_update: int = 0):
        if type(start_update) is not int or start_update < 0:
            raise ValueError("start_update must be a nonnegative integer")
        if "updates" in metadata:
            raise ValueError("updates is managed by UpdateLog")
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._last_update = start_update
        self._last_start: int | None = None
        prefix = (json.dumps(metadata, ensure_ascii=False, allow_nan=False)[:-1]
                  + (", " if metadata else "") + '"updates": [\n').encode("utf-8")
        self._end = len(prefix)
        # The run directory is exclusive; refuse to reuse an existing log.
        with path.open("xb") as file:
            file.write(prefix + self.TAIL)

    def append(self, record: dict[str, Any]) -> None:
        """Append exactly the next outer iteration, including skipped updates."""
        if type(record.get("update")) is not int or record["update"] != self._last_update + 1:
            raise ValueError("Expected the next consecutive update")
        self._write(record, replace=False)

    def replace_last(self, record: dict[str, Any]) -> None:
        """Confirm the last prepared iteration without duplicating it."""
        if (self._last_start is None or type(record.get("update")) is not int
                or record["update"] != self._last_update):
            raise ValueError("Can only replace the last saved update")
        self._write(record, replace=True)

    def _write(self, record: dict[str, Any], *, replace: bool) -> None:
        cutoff = self._last_start if replace else self._end
        assert cutoff is not None
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=self.path.parent, prefix=self.path.name + ".",
                suffix=".tmp", delete=False,
            ) as destination:
                temporary = Path(destination.name)
                with self.path.open("rb") as source:
                    remaining = cutoff
                    while remaining:
                        block = source.read(min(self.COPY_BYTES, remaining))
                        if not block:
                            raise OSError("Log changed or was truncated during writing")
                        destination.write(block)
                        remaining -= len(block)
                if not replace and self._last_start is not None:
                    destination.write(b",\n")
                last_start = destination.tell()
                encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, indent=2)
                for piece in encoder.iterencode(record):
                    destination.write(piece.encode("utf-8"))
                end = destination.tell()
                destination.write(self.TAIL)
                destination.flush()
                os.fsync(destination.fileno())
            os.replace(temporary, self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        # Commit offsets only after the complete file has been published.
        self._last_start = last_start
        self._end = end
        self._last_update = record["update"]
