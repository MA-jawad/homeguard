"""Slow work off the camera loop: one background thread with a bounded queue.

The main loop must not wait for the disk or the network: writing a 1080p JPEG, committing a database
row or calling Telegram can each take tens of milliseconds, and during that time no camera frame is
processed (busy-camera p95 latency: docs/metrics.md). So the loop only DECIDES what to write and hands
a small job (a function + its arguments) to this writer.

- One thread, first in first out: jobs run in the order they were submitted, so an event's database
  row always exists before the alert that refers to it.
- Bounded queue: if the disk or network stalls for long, new jobs are DROPPED and counted rather than
  letting memory grow without limit or blocking the cameras. Drops are logged.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable

log = logging.getLogger(__name__)


class BackgroundWriter:
    def __init__(self, maxsize: int = 512) -> None:
        self.jobs: queue.Queue = queue.Queue(maxsize=maxsize)
        self.dropped = 0
        self.done = 0
        self.failed = 0
        self.max_depth = 0
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="writer")
        self.thread.start()

    def submit(self, kind: str, fn: Callable, *args, **kwargs) -> bool:
        """Queue fn(*args, **kwargs). Returns False (and counts a drop) if the queue is full."""
        try:
            self.jobs.put_nowait((kind, fn, args, kwargs))
        except queue.Full:
            self.dropped += 1
            if self.dropped == 1 or self.dropped % 100 == 0:
                log.warning("writer queue full: dropped %d jobs so far (latest: %s)", self.dropped, kind)
            return False
        self.max_depth = max(self.max_depth, self.jobs.qsize())
        return True

    def _run(self) -> None:
        while not (self._stop.is_set() and self.jobs.empty()):
            try:
                kind, fn, args, kwargs = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                fn(*args, **kwargs)
                self.done += 1
            except Exception:
                self.failed += 1
                log.exception("background job %s failed", kind)
            finally:
                self.jobs.task_done()

    def flush(self, timeout: float = 30.0) -> bool:
        """Wait until every queued job has run (tests, shutdown)."""
        deadline = time.monotonic() + timeout
        while self.jobs.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.01)
        return self.jobs.unfinished_tasks == 0

    def close(self, timeout: float = 30.0) -> None:
        self.flush(timeout)
        self._stop.set()
        self.thread.join(timeout)

    def stats(self) -> dict:
        return {"done": self.done, "failed": self.failed, "dropped": self.dropped, "max_queue": self.max_depth}
