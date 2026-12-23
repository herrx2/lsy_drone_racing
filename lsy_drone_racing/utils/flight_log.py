"""Per-step flight recorder for real (and simulated) flights.

The recorder collects one row of named arrays per control step and writes them to a ``.npz``
file. It is built for the real deployment, where ``scripts/deploy.py`` never calls
``episode_callback`` and a flight may end with Ctrl+C or a crash: the file is therefore rewritten
in a background thread every ``save_every`` steps (atomic replace) and once more at interpreter
exit, during which further Ctrl+C presses are ignored. A flight that is killed hard (kill -9,
closed terminal) loses at most the last ``save_every`` steps; the file on disk is never left
half-written.

Usage (inside a controller)::

    log = FlightLog.from_env(meta={...})  # None unless FLIGHT_LOG is set; FLIGHT_TAG labels it
    log.record(t=..., pos=..., action=...)  # once per step, same keys every step
    log.add_path(tick, points)  # whenever the reference path changes
    log.close()  # final save

Reading::

    d = np.load("logs/flights/flight_20261209_143000.npz")
    d["pos"], d["action"], json.loads(str(d["meta"]))
"""

from __future__ import annotations

import atexit
import json
import os
import re
import signal
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

ENV_VAR = "FLIGHT_LOG"
TAG_VAR = "FLIGHT_TAG"  # free label of the flight, e.g. the estimator: FLIGHT_TAG=ekf


class FlightLog:
    """Collect per-step data and save it periodically as one ``.npz`` file."""

    def __init__(
        self,
        folder: str | Path,
        meta: dict[str, Any] | None = None,
        save_every: int = 50,
        tag: str = "",
    ):
        """Create the folder and the file name; nothing is written before the first save.

        A ``tag`` is stored in the metadata and appended to the file name (flight_<time>_<tag>).
        """
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        tag = re.sub(r"[^A-Za-z0-9_-]+", "-", tag.strip()).strip("-")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        suffix = f"_{tag}" if tag else ""
        self.path = self.folder / f"flight_{stamp}{suffix}.npz"
        k = 1
        while self.path.exists():  # several episodes within one second (simulation)
            self.path = self.folder / f"flight_{stamp}_{k}{suffix}.npz"
            k += 1
        self.meta = dict(meta or {})
        self.meta["tag"] = tag
        self.save_every = save_every
        self._rows: dict[str, list[np.ndarray]] = {}
        self._paths: list[tuple[int, np.ndarray]] = []
        self._n = 0
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._closed = False
        atexit.register(self.close)

    @classmethod
    def from_env(cls, meta: dict[str, Any] | None = None) -> FlightLog | None:
        """Recorder if the environment variable FLIGHT_LOG is set (1 = default folder)."""
        val = os.environ.get(ENV_VAR, "").strip()
        if val in ("", "0", "false", "False"):
            return None
        # Default at the repo root, independent of the folder the script is started from
        repo = Path(__file__).resolve().parents[2]
        folder = repo / "logs" / "flights" if val in ("1", "true", "True") else Path(val)
        log = cls(folder.expanduser().resolve(), meta, tag=os.environ.get(TAG_VAR, ""))
        print(f"[FlightLog] recording to {log.path}", flush=True)
        return log

    def record(self, **values: Any) -> None:
        """Append one step. Missing keys of earlier steps are filled with NaN at save time."""
        for key, val in values.items():
            arr = np.asarray(val, dtype=np.float32 if np.asarray(val).dtype.kind == "f" else None)
            col = self._rows.setdefault(key, [])
            if len(col) < self._n:  # key appears for the first time later in the flight
                col.extend([np.full_like(arr, np.nan, dtype=np.float32)] * (self._n - len(col)))
            col.append(arr)
        self._n += 1
        if self._n % self.save_every == 0:
            self.save(background=True)

    def add_path(self, tick: int, points: np.ndarray) -> None:
        """Store a new reference path (N, 3), e.g. after a gate / obstacle was detected."""
        self._paths.append((int(tick), np.asarray(points, dtype=np.float32).copy()))

    def save(self, background: bool = False) -> None:
        """Write everything recorded so far (atomic replace of the file)."""
        if self._thread is not None and self._thread.is_alive():
            if background:
                return  # the previous save is still running; the next one catches up
            self._thread.join()
        snapshot = {k: list(v) for k, v in self._rows.items()}
        paths = list(self._paths)
        n = self._n
        if background:
            self._thread = threading.Thread(
                target=self._write, args=(snapshot, paths, n), daemon=True
            )
            self._thread.start()
        else:
            self._write(snapshot, paths, n)

    def _write(self, rows: dict[str, list[np.ndarray]], paths: list, n: int) -> None:
        out: dict[str, np.ndarray] = {}
        for key, col in rows.items():
            col = col[:n]
            if len(col) < n:  # key not recorded in the latest steps
                pad = np.full_like(col[-1], np.nan, dtype=np.float32) if col else np.nan
                col = col + [pad] * (n - len(col))
            try:
                out[key] = np.stack(col)
            except ValueError:  # changing shape (should not happen): keep the last shape only
                shape = np.shape(col[-1])
                out[key] = np.stack(
                    [c if np.shape(c) == shape else np.full(shape, np.nan) for c in col]
                )
        out["path_tick"] = np.array([t for t, _ in paths], dtype=np.int64)
        for i, (_, pts) in enumerate(paths):
            out[f"path_{i}"] = pts
        out["meta"] = np.array(json.dumps(self.meta, default=_json_default))
        with self._lock:
            tmp = self.path.with_suffix(".tmp.npz")
            np.savez(tmp, **out)
            os.replace(tmp, self.path)

    def close(self) -> None:
        """Final save (called by the controller and at interpreter exit)."""
        if self._closed or self._n == 0:
            return
        # Further Ctrl+C presses must not abort the final save (it takes a few ms). Signal
        # handlers can only be changed from the main thread, which is where atexit runs.
        old = None
        if threading.current_thread() is threading.main_thread():
            old = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            self._closed = True
            self.save(background=False)
            print(f"[FlightLog] {self._n} steps saved to {self.path}", flush=True)
        finally:
            if old is not None:
                signal.signal(signal.SIGINT, old)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return str(obj)
