"""CameraReader tests with a fake capture source, so no real camera is needed."""

from __future__ import annotations

import random
import threading
import time

import numpy as np
import pytest

from homeguard.config import CameraConfig, ReconnectConfig
from homeguard.ingest.reader import CameraReader, backoff_delay

FAST_RECONNECT = ReconnectConfig(initial_delay_s=0.01, max_delay_s=0.05, multiplier=2.0, jitter=0.0)


def make_cam(**overrides) -> CameraConfig:
    values = dict(id="fake", name="Fake", url="fake://", stale_after_s=0.3, read_timeout_s=0.5,
                  reconnect=FAST_RECONNECT)
    values.update(overrides)
    return CameraConfig(**values)


class FakeCapture:
    """Produces numbered frames (pixel value = frame number) at a fixed rate.

    fail_after: read() returns False after this many frames, like a dropped stream.
    freeze_after: read() blocks (like a camera that stays connected but sends nothing).
    """

    def __init__(self, fps: float = 200.0, fail_after: int | None = None,
                 freeze_after: int | None = None, opened: bool = True) -> None:
        self.interval = 1.0 / fps
        self.fail_after = fail_after
        self.freeze_after = freeze_after
        self.opened = opened
        self.count = 0
        self.released = threading.Event()

    def isOpened(self) -> bool:
        return self.opened

    def read(self):
        if self.fail_after is not None and self.count >= self.fail_after:
            return False, None
        if self.freeze_after is not None and self.count >= self.freeze_after:
            self.released.wait(0.4)  # block like a hung network read, then time out
            return False, None
        time.sleep(self.interval)
        self.count += 1
        return True, np.full((4, 6, 3), self.count % 256, dtype=np.uint8)

    def release(self) -> None:
        self.released.set()


class FakeFactory:
    """Hands out a scripted list of captures, one per (re)connect attempt; then repeats the last."""

    def __init__(self, *captures: FakeCapture) -> None:
        self.captures = list(captures)
        self.calls = 0

    def __call__(self, cam: CameraConfig) -> FakeCapture:
        cap = self.captures[min(self.calls, len(self.captures) - 1)]
        self.calls += 1
        return cap


def wait_until(condition, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_returns_only_the_latest_frame():
    source = FakeCapture(fps=200)
    with CameraReader(make_cam(), capture_factory=FakeFactory(source)) as reader:
        assert reader.wait_first_frame(2.0)
        time.sleep(0.2)  # a "slow consumer": many frames arrive meanwhile
        frame, ts, frame_id = reader.read_latest()
        # We get the newest frame, not the first one queued up.
        assert frame_id > 5
        assert frame_id >= source.count - 1
        assert int(frame[0, 0, 0]) == frame_id % 256
        assert time.monotonic() - ts < 0.1


def test_newer_than_skips_frames_already_seen():
    with CameraReader(make_cam(), capture_factory=FakeFactory(FakeCapture(fps=20))) as reader:
        assert reader.wait_first_frame(2.0)
        _, _, first_id = reader.read_latest()
        assert reader.read_latest(newer_than=first_id) is None  # immediately: nothing new yet
        assert wait_until(lambda: reader.read_latest(newer_than=first_id) is not None)


def test_no_frame_yet_returns_none_and_is_stale():
    reader = CameraReader(make_cam())  # never started
    assert reader.read_latest() is None
    assert reader.frame_age() is None
    assert reader.is_stale()


def test_reconnects_after_failure():
    factory = FakeFactory(
        FakeCapture(fail_after=5),   # first connection drops after 5 frames
        FakeCapture(opened=False),   # one attempt where the camera is unreachable
        FakeCapture(fps=200),        # then it comes back
    )
    with CameraReader(make_cam(), capture_factory=factory) as reader:
        assert wait_until(lambda: reader.stats().reconnects >= 1 and reader.stats().frames_total > 10)
        stats = reader.stats()
        assert stats.connected
        assert stats.failed_attempts >= 2
        assert factory.calls >= 3
        assert not reader.is_stale()


def test_detects_stale_frames_when_feed_freezes():
    cam = make_cam(stale_after_s=0.15)
    with CameraReader(cam, capture_factory=FakeFactory(FakeCapture(fps=200, freeze_after=3))) as reader:
        assert reader.wait_first_frame(2.0)
        assert wait_until(reader.is_stale, timeout=2.0)
        assert reader.frame_age() > 0.15
        assert wait_until(lambda: reader.stats().fps < 5, timeout=3.0)  # fps decays on a frozen feed


def test_stops_cleanly_and_releases_capture():
    source = FakeCapture(fps=100)
    reader = CameraReader(make_cam(), capture_factory=FakeFactory(source)).start()
    assert reader.wait_first_frame(2.0)
    start = time.monotonic()
    reader.stop()
    assert not reader.is_running
    assert source.released.is_set()
    assert time.monotonic() - start < 1.0


def test_stop_interrupts_backoff_wait():
    slow = ReconnectConfig(initial_delay_s=10.0, max_delay_s=10.0, multiplier=1.0, jitter=0.0)
    reader = CameraReader(make_cam(reconnect=slow),
                          capture_factory=FakeFactory(FakeCapture(opened=False))).start()
    assert wait_until(lambda: reader.stats().failed_attempts >= 1)
    start = time.monotonic()
    reader.stop()
    assert not reader.is_running
    assert time.monotonic() - start < 1.0  # did not sit out the 10 s backoff


def test_factory_exception_does_not_kill_thread():
    calls = {"n": 0}

    def flaky_factory(cam):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return FakeCapture(fps=200)

    with CameraReader(make_cam(), capture_factory=flaky_factory) as reader:
        assert reader.wait_first_frame(2.0)
        assert "boom" in (reader.stats().last_error or "")


@pytest.mark.parametrize("attempt,expected", [(0, 0.5), (1, 1.0), (2, 2.0), (3, 4.0), (10, 30.0)])
def test_backoff_grows_exponentially_and_is_capped(attempt, expected):
    cfg = ReconnectConfig(initial_delay_s=0.5, max_delay_s=30.0, multiplier=2.0, jitter=0.0)
    assert backoff_delay(attempt, cfg, random.Random(0)) == pytest.approx(expected)


def test_backoff_jitter_stays_in_range():
    cfg = ReconnectConfig(initial_delay_s=1.0, max_delay_s=30.0, multiplier=2.0, jitter=0.2)
    rng = random.Random(42)
    delays = [backoff_delay(2, cfg, rng) for _ in range(200)]
    assert all(3.2 <= d <= 4.8 for d in delays)
    assert len(set(delays)) > 100  # actually random, not constant
