"""Threaded camera reader that always hands out the NEWEST frame.

Why a thread: cv2.VideoCapture decodes frames in order. If the main loop takes 100 ms per
frame but the camera sends one every 33 ms, unread frames pile up in FFmpeg/socket buffers
and the picture you see drifts further and further into the past. A background thread that
reads as fast as the camera sends, and keeps only the latest frame, removes that lag:
slow consumers skip frames instead of falling behind.
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Protocol

import cv2
import numpy as np

from homeguard.config import CameraConfig, ReconnectConfig

log = logging.getLogger(__name__)


class FrameSource(Protocol):
    """The part of cv2.VideoCapture we use. Tests pass a fake that has the same methods."""

    def isOpened(self) -> bool: ...
    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def release(self) -> None: ...


# Opens a source for a camera. The default opens RTSP with OpenCV; tests inject a fake.
CaptureFactory = Callable[[CameraConfig], FrameSource]


def open_opencv_capture(cam: CameraConfig) -> cv2.VideoCapture:
    """Open an RTSP stream (or video file) with the FFmpeg backend.

    - rtsp_transport=tcp: over UDP, lost packets on Wi-Fi become grey smears and torn frames;
      TCP retransmits instead, which costs a little latency but gives clean frames.
      This env var is read by OpenCV when a capture is opened, so it must be set before.
    - Open/read timeouts: without them a dead camera can block read() for ~30 s, and the
      reader could not notice the failure or stop cleanly.
    - BUFFERSIZE=1: asks the backend to keep only one frame. FFmpeg mostly ignores it, which
      is exactly why the reader thread drains frames itself instead of relying on this.
    """
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    params = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(cam.open_timeout_s * 1000),
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(cam.read_timeout_s * 1000),
    ]
    cap = cv2.VideoCapture(cam.url, cv2.CAP_FFMPEG, params)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def backoff_delay(attempt: int, cfg: ReconnectConfig, rng: random.Random) -> float:
    """Seconds to wait before reconnect attempt number `attempt` (0 = first retry).

    Exponential: a short blip is retried almost at once, a camera that is down for a long
    time is not hammered. Jitter spreads retries of several cameras so they don't all hit
    the router at the same instant. The cap keeps the worst-case recovery time bounded.
    """
    delay = cfg.initial_delay_s * (cfg.multiplier ** attempt)
    delay *= rng.uniform(1.0 - cfg.jitter, 1.0 + cfg.jitter)
    return min(delay, cfg.max_delay_s)


@dataclass(frozen=True)
class ReaderStats:
    camera_id: str
    connected: bool
    fps: float                 # frames received per second over the last fps window
    frame_age_s: float | None  # how old the newest frame is (None = no frame yet)
    frames_total: int
    reconnects: int            # successful connections after the first one
    failed_attempts: int       # open attempts or reads that failed
    last_error: str | None
    width: int | None
    height: int | None


class CameraReader:
    """Reads one camera in a background thread and keeps only the latest frame.

    Usage:
        with CameraReader(cam) as reader:
            item = reader.read_latest()
            if item is not None:
                frame, grabbed_at, frame_id = item

    Frames are shared, not copied: treat them as read-only and .copy() before drawing on them.
    """

    FPS_WINDOW_S = 2.0

    def __init__(
        self,
        cam: CameraConfig,
        capture_factory: CaptureFactory = open_opencv_capture,
        rng: random.Random | None = None,
    ) -> None:
        self.cam = cam
        self._open = capture_factory
        self._rng = rng or random.Random()

        # Everything below is written by the reader thread and read by others: guard with the lock.
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_ts: float | None = None  # time.monotonic() when the frame was grabbed
        self._frame_id = 0                   # increases by 1 per frame; lets callers skip repeats
        self._recent_ts: deque[float] = deque()
        self._connected = False
        self._connections = 0
        self._failed_attempts = 0
        self._last_error: str | None = None

        self._stop = threading.Event()
        self._first_frame = threading.Event()
        self._thread: threading.Thread | None = None

    # ---- lifecycle -------------------------------------------------------

    def start(self) -> CameraReader:
        if self._thread is not None:
            raise RuntimeError("reader already started")
        # daemon=True: a forgotten reader must never keep the process alive on exit.
        self._thread = threading.Thread(target=self._run, name=f"cam-{self.cam.id}", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float | None = None) -> None:
        """Ask the thread to finish and wait for it. A read can block up to read_timeout_s."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout if timeout is not None else self.cam.read_timeout_s + 2.0)
            if self._thread.is_alive():
                log.warning("camera %s: reader thread did not stop in time", self.cam.id)

    def __enter__(self) -> CameraReader:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ---- consumer API ----------------------------------------------------

    def read_latest(self, newer_than: int | None = None) -> tuple[np.ndarray, float, int] | None:
        """Return (frame, grab_timestamp, frame_id) of the newest frame, or None.

        None means no frame yet, or (if `newer_than` is given) nothing newer than that id,
        so a fast consumer doesn't process the same frame twice.
        """
        with self._lock:
            if self._frame is None or self._frame_ts is None:
                return None
            if newer_than is not None and self._frame_id <= newer_than:
                return None
            return self._frame, self._frame_ts, self._frame_id

    def wait_first_frame(self, timeout: float) -> bool:
        return self._first_frame.wait(timeout)

    def frame_age(self) -> float | None:
        """Seconds since the newest frame was grabbed, or None if there is no frame yet."""
        with self._lock:
            ts = self._frame_ts
        return None if ts is None else time.monotonic() - ts

    def is_stale(self) -> bool:
        """True if there is no frame, or the newest one is older than stale_after_s.

        This is how we notice a frozen feed: a camera can stay "connected" while sending
        nothing, and the last frame would otherwise look like a live, empty scene.
        """
        age = self.frame_age()
        return age is None or age > self.cam.stale_after_s

    def stats(self) -> ReaderStats:
        now = time.monotonic()
        with self._lock:
            self._drop_old_timestamps(now)
            # Measure up to *now*, not up to the last frame, so fps decays as soon as frames stop.
            n = len(self._recent_ts)
            span = now - self._recent_ts[0] if n >= 2 else 0.0
            fps = (n - 1) / span if span > 0 else 0.0
            h, w = self._frame.shape[:2] if self._frame is not None else (None, None)
            return ReaderStats(
                camera_id=self.cam.id,
                connected=self._connected,
                fps=fps,
                frame_age_s=None if self._frame_ts is None else now - self._frame_ts,
                frames_total=self._frame_id,
                reconnects=max(0, self._connections - 1),
                failed_attempts=self._failed_attempts,
                last_error=self._last_error,
                width=w,
                height=h,
            )

    # ---- reader thread ---------------------------------------------------

    def _run(self) -> None:
        attempt = 0  # consecutive failures; reset once frames flow again
        while not self._stop.is_set():
            got_frames = self._read_one_connection()
            if self._stop.is_set():
                break
            if got_frames:
                attempt = 0
            delay = backoff_delay(attempt, self.cam.reconnect, self._rng)
            attempt += 1
            log.warning("camera %s: reconnecting in %.1f s (%s)", self.cam.id, delay, self._last_error)
            # Event.wait instead of time.sleep so stop() interrupts the wait immediately.
            self._stop.wait(delay)
        log.info("camera %s: reader stopped", self.cam.id)

    def _read_one_connection(self) -> bool:
        """Open the source and read until it fails or stop() is called. True if any frame arrived."""
        try:
            cap = self._open(self.cam)
        except Exception as e:  # a broken factory must not kill the thread
            self._record_error(f"open raised {type(e).__name__}: {e}")
            return False
        got_frames = False
        try:
            if not cap.isOpened():
                self._record_error(f"could not open {self.cam.safe_url}")
                return False
            with self._lock:
                self._connected = True
                self._connections += 1
            log.info("camera %s: connected to %s", self.cam.id, self.cam.safe_url)

            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    self._record_error("read failed (stream ended or timed out)")
                    break
                now = time.monotonic()
                with self._lock:
                    self._frame = frame
                    self._frame_ts = now
                    self._frame_id += 1
                    self._recent_ts.append(now)
                    self._drop_old_timestamps(now)
                got_frames = True
                self._first_frame.set()
        except Exception as e:
            self._record_error(f"read raised {type(e).__name__}: {e}")
        finally:
            with self._lock:
                self._connected = False
            cap.release()
        return got_frames

    def _record_error(self, message: str) -> None:
        with self._lock:
            self._failed_attempts += 1
            self._last_error = message

    def _drop_old_timestamps(self, now: float) -> None:
        # Caller holds the lock. Keeping only the last FPS_WINDOW_S makes fps drop to 0 on a
        # frozen feed instead of showing the old rate forever.
        while self._recent_ts and now - self._recent_ts[0] > self.FPS_WINDOW_S:
            self._recent_ts.popleft()
