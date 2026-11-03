"""Tests for the background writer: order, bounded queue, failures, and the event sink using it."""

from __future__ import annotations

import threading
import time
from datetime import datetime

import numpy as np

from homeguard.events.rules import Event
from homeguard.events.sink import EventSink
from homeguard.events.trigger import Edge
from homeguard.storage.writer import BackgroundWriter


def test_jobs_run_in_order():
    w = BackgroundWriter()
    out = []
    for i in range(50):
        w.submit("n", out.append, i)
    assert w.flush() and out == list(range(50))
    w.close()


def test_full_queue_drops_and_counts_instead_of_blocking():
    w = BackgroundWriter(maxsize=3)
    gate = threading.Event()
    w.submit("slow", gate.wait)          # occupies the thread
    time.sleep(0.05)
    accepted = [w.submit("x", lambda: None) for _ in range(10)]
    assert accepted.count(True) == 3 and w.dropped == 7
    gate.set()
    w.close()


def test_failing_job_does_not_stop_the_writer():
    w = BackgroundWriter()
    out = []
    w.submit("bad", lambda: 1 / 0)
    w.submit("good", out.append, "ok")
    w.flush()
    assert out == ["ok"] and w.stats()["failed"] == 1
    w.close()


def test_sink_with_writer_returns_at_once_and_writes_later(tmp_path):
    w = BackgroundWriter()
    sink = EventSink(tmp_path, snapshots=True, writer=w)
    frame = np.zeros((360, 640, 3), np.uint8)
    ev = Event("r", "zone_intrusion", "cam", datetime(2026, 11, 3, 10, 0), Edge.FIRED, 1, "person #1 in yard", "low")
    rec = sink.write(ev, frame, (10, 10, 100, 200), "unknown", 30.0)
    frame[:] = 255                       # the caller reuses its buffer straight away
    w.close()
    from pathlib import Path

    import cv2
    snap = cv2.imread(rec.snapshot)
    assert Path(rec.snapshot).is_file() and snap[200, 300].mean() < 50   # saved the frame as it WAS
    lines = (tmp_path / "events.jsonl").read_text().splitlines()
    assert len(lines) == 1 and rec.id in lines[0]
