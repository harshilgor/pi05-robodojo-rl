"""Bounded async writer so disk I/O does not stall simulation.

Completed episodes are queued; a background thread compresses / flushes.
On close(), the queue is drained so no finished episode is lost.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from rl_training.rollout_logger import EpisodeOutcome, RolloutLogger


@dataclass
class WriteJob:
    episode_dir_hint: str
    meta: dict[str, Any]
    created_at: float


class AsyncRolloutWriter:
    """Wraps :class:`RolloutLogger` with a background save queue.

    The foreground logger still builds the in-memory episode; ``save_episode``
    is offloaded. Call ``close()`` before process exit.
    """

    def __init__(
        self,
        out_dir: str | Path,
        *,
        max_queue: int = 8,
        logger_factory: Optional[Callable[[], RolloutLogger]] = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[Optional[tuple[RolloutLogger, str]]] = queue.Queue(
            maxsize=max_queue
        )
        self._errors: list[BaseException] = []
        self._closed = False
        self._lock = threading.Lock()
        self._active_logger: Optional[RolloutLogger] = None
        self._factory = logger_factory or (lambda: RolloutLogger(self.out_dir))
        self._thread = threading.Thread(target=self._worker, name="rl-async-writer", daemon=True)
        self._thread.start()
        self.saved_dirs: list[Path] = []

    def start_episode(self, **kwargs):
        with self._lock:
            self._raise_if_errors()
            if self._active_logger is not None and self._active_logger.current_episode is not None:
                raise RuntimeError("Episode already in progress on async writer.")
            logger = self._factory()
            record = logger.start_episode(**kwargs)
            self._active_logger = logger
            return record

    def append_step(self, **kwargs) -> None:
        with self._lock:
            if self._active_logger is None:
                raise RuntimeError("No active episode.")
            self._active_logger.append_step(**kwargs)

    def finish_and_enqueue(
        self,
        outcome: EpisodeOutcome | str,
        **kwargs,
    ) -> None:
        """Finish episode metadata and enqueue HDF5 write (may block if queue full)."""
        with self._lock:
            if self._active_logger is None:
                raise RuntimeError("No active episode.")
            logger = self._active_logger
            logger.finish_episode(outcome, **kwargs)
            self._active_logger = None
        # Outside lock so the worker can drain while we wait for queue space.
        self._queue.put((logger, "save"))

    def close(self, timeout: float = 120.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            # Drop unfinished episode without saving (incomplete = not valid).
            self._active_logger = None
        self._queue.put(None)
        self._thread.join(timeout=timeout)
        self._raise_if_errors()

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            logger, _ = item
            try:
                path = logger.save_episode()
                self.saved_dirs.append(path)
            except BaseException as exc:  # noqa: BLE001 — surface on next API call
                self._errors.append(exc)
            finally:
                self._queue.task_done()

    def _raise_if_errors(self) -> None:
        if self._errors:
            err = self._errors[0]
            raise RuntimeError(f"Async writer failed: {err!r}") from err


class TimingSerializer:
    """Helper to time image/HDF5 serialization for rollout_metrics."""

    def __init__(self) -> None:
        self.last_serialize_s: float = 0.0

    def timed(self, fn: Callable[[], Any]) -> Any:
        t0 = time.perf_counter()
        out = fn()
        self.last_serialize_s = time.perf_counter() - t0
        return out
