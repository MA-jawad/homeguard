"""Does the system come back cleanly after a hard kill? A real process is killed mid-write, three
times on the same folder, and everything it promised must still be there and be usable."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import pytest
import yaml

from homeguard.bot.outbox import Outbox
from homeguard.bot.transport import FakeTransport
from homeguard.storage import atomic
from homeguard.storage.clips import SPOOL_DIR, ClipJob, ClipRecorder, recover_clips
from homeguard.storage.config import ClipConfig
from homeguard.storage.db import Database, OutboxMessage

WORKER = Path(__file__).parent / "crash_worker.py"


def run_until_killed(folder: Path, promises: int) -> list[str]:
    """Start the worker, read `promises` confirmed ids, then SIGKILL it with no warning."""
    proc = subprocess.Popen([sys.executable, str(WORKER), str(folder)], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True)
    ids = [proc.stdout.readline().strip() for _ in range(promises)]
    proc.kill()
    ids += [line.strip() for line in proc.stdout if line.endswith("\n")]  # complete lines already in the pipe
    proc.wait()
    assert all(ids), "worker stopped by itself"
    return ids


def test_hard_kill_loses_nothing_promised_and_leaves_nothing_broken(tmp_path):
    promised: list[str] = []
    for promises in (40, 25, 60):
        promised += run_until_killed(tmp_path, promises)

        # The start-up recovery of main.py.
        db = Database(tmp_path / "db.sqlite")
        atomic.clean_partials(tmp_path / "events")
        recover_clips(db, tmp_path / "events", ClipConfig(pre_s=1, post_s=0, fps=100, max_width=640))
        db.clear_missing_media()
        atomic.repair_jsonl(tmp_path / "events" / "events.jsonl")

        assert db.integrity_ok()
        with sqlite3.connect(tmp_path / "db.sqlite") as c:
            events = {r[0] for r in c.execute("select id from events")}
            queued = [r[0] for r in c.execute("select text from outbox order by id")]
            clips = [r[0] for r in c.execute("select clip from events where clip is not null")]
            count = c.execute("select sum(count) from line_counts").fetchone()[0]
        assert set(promised) <= events                     # every committed event survived
        assert set(promised) <= set(queued)                # ... with its alert queued
        assert count >= len(promised)                      # ... and its line count
        assert not list((tmp_path / "events").rglob("*.part.*"))
        for clip in clips:                                 # any clip the database still names plays
            cap = cv2.VideoCapture(clip)
            assert cap.read()[0], clip
            cap.release()
        for jpg in (tmp_path / "events").rglob("*.jpg"):
            assert cv2.imread(str(jpg)) is not None, jpg
        lines = (tmp_path / "events" / "events.jsonl").read_text().splitlines()
        assert all(json.loads(line)["rule_id"] == "r" for line in lines)
        db.engine.dispose()

    # After the last restart the network is back: the queue drains, oldest first, once each.
    db = Database(tmp_path / "db.sqlite")
    transport = FakeTransport()
    outbox = Outbox(db, transport, seed=0)
    outbox.deliver_due()
    assert outbox.pending_count() == 0
    sent = [m.text for m in transport.sent]
    assert sent == queued_order(tmp_path) and len(set(sent)) == len(sent)
    assert set(promised) <= set(sent)


def queued_order(folder: Path) -> list[str]:
    with sqlite3.connect(folder / "db.sqlite") as c:
        return [r[0] for r in c.execute("select text from outbox order by created_at, id")]


def test_database_uses_a_crash_safe_journal(tmp_path):
    db = Database(tmp_path / "db.sqlite")
    with db.engine.connect() as c:
        assert c.exec_driver_sql("PRAGMA journal_mode").scalar() == "wal"
        assert c.exec_driver_sql("PRAGMA synchronous").scalar() >= 1  # 2 = FULL: a commit reaches the disk


def test_failed_encode_never_gets_the_real_name(tmp_path, monkeypatch):
    recorder = ClipRecorder(ClipConfig(), tmp_path)
    frame = (__import__("numpy").zeros((64, 64, 3), "uint8"))
    good = ClipJob(tmp_path / "good.mp4", 0.0, [(0.0, frame), (0.1, frame)])
    recorder._encode(good)
    assert (tmp_path / "good.mp4").is_file() and not atomic.part_path(tmp_path / "good.mp4").exists()

    # An encoder that dies half-way: it has already written garbage to its output file. (Killing Python
    # does not show this: ffmpeg then sees end of input and finishes a shorter, valid clip.)
    dying = tmp_path / "dying_ffmpeg.sh"
    dying.write_text('#!/bin/sh\nfor a; do out="$a"; done\necho garbage > "$out"\ncat > /dev/null\nexit 1\n')
    dying.chmod(0o755)
    monkeypatch.setattr("imageio_ffmpeg.get_ffmpeg_exe", lambda: str(dying))
    bad = ClipJob(tmp_path / "bad.mp4", 0.0, [(0.0, frame), (0.1, frame)])
    recorder._encode(bad)
    assert bad.done.is_set() and not (tmp_path / "bad.mp4").exists()
    assert atomic.clean_partials(tmp_path) == 1  # the garbage is removed at the next start


def test_atomic_write_keeps_the_old_file_until_the_new_one_is_complete(tmp_path, monkeypatch):
    target = tmp_path / "zones.yaml"
    atomic.write_text(target, "cameras: {a: 1}\n")

    def power_cut(*_):
        raise OSError("killed before the rename")
    monkeypatch.setattr(atomic.os, "replace", power_cut)
    with pytest.raises(OSError):
        atomic.write_text(target, "cameras: {b: 2")  # would be torn YAML
    assert yaml.safe_load(target.read_text()) == {"cameras": {"a": 1}}
    assert atomic.clean_partials(tmp_path) == 1


def test_repair_jsonl(tmp_path):
    log = tmp_path / "events.jsonl"
    log.write_bytes(b'{"a": 1}\n{"b": 2}\n{"c": ')
    assert atomic.repair_jsonl(log) == 6
    assert log.read_bytes() == b'{"a": 1}\n{"b": 2}\n'
    log.write_bytes(b'{"a": 1}\n{"b": 2}')  # complete record, newline lost
    assert atomic.repair_jsonl(log) == 0 and log.read_bytes().endswith(b'{"b": 2}\n')


def test_clear_missing_media_keeps_the_event(tmp_path):
    from types import SimpleNamespace
    db = Database(tmp_path / "db.sqlite")
    db.upsert_camera("cam")
    real = tmp_path / "real.mp4"
    real.write_bytes(b"x")
    base = dict(time="2026-11-06T10:00:00", camera="cam", rule_id="r", type="t", severity="high", edge="fired",
                track_id=1, identity=None, message="", latency_ms=None)
    db.add_event(SimpleNamespace(id="a", snapshot=str(tmp_path / "gone.jpg"), **base), clip=str(tmp_path / "gone.mp4"))
    db.add_event(SimpleNamespace(id="b", snapshot=None, **base), clip=str(real))
    assert db.clear_missing_media() == 2
    assert db.get_event("a").clip is None and db.get_event("a").snapshot is None
    assert db.get_event("b").clip == str(real)


def test_old_alerts_are_not_sent_after_a_long_shutdown(tmp_path):
    db = Database(tmp_path / "db.sqlite")
    now = datetime(2026, 11, 6, 12, 0)
    clock = lambda: now  # noqa: E731
    transport = FakeTransport()
    outbox = Outbox(db, transport, clock=clock, seed=0)
    old, recent = outbox.enqueue(1, "alert", "from three days ago"), None
    with db.session.begin() as s:
        s.get(OutboxMessage, old).created_at = now - timedelta(days=3)
    recent = outbox.enqueue(1, "alert", "from an hour ago")
    with db.session.begin() as s:
        s.get(OutboxMessage, recent).created_at = now - timedelta(hours=1)
    counts = outbox.deliver_due()
    assert counts["sent"] == 1 and counts["failed"] == 1
    assert [m.text for m in transport.sent] == ["from an hour ago"]
    with db.session() as s:
        row = s.get(OutboxMessage, old)
        assert row.status == "failed" and "expired" in row.last_error


def test_clip_of_a_killed_run_is_rebuilt_from_the_spool(tmp_path):
    """The real flow without a real kill: frames reach the spool, the process 'dies' before the clip is
    encoded, and the next start makes a playable clip that ends at the kill."""
    import numpy as np
    from types import SimpleNamespace

    cfg = ClipConfig(pre_s=2, post_s=5, fps=10, max_width=64)
    recorder = ClipRecorder(cfg, tmp_path)
    frame = np.full((64, 64, 3), 128, np.uint8)
    t0 = 1000.0
    for i in range(20):                      # 2 s of frames before the event: memory only
        recorder.push("cam", frame, t0 + i / 10)
    assert not list((tmp_path / SPOOL_DIR).glob("*/*.jpg"))
    event_t = t0 + 2.0
    job = recorder.start("cam", "ev1", event_t, "2026-11-06")
    for i in range(10):                      # 1 s after the event, then the kill
        recorder.push("cam", frame, event_t + i / 10)
    recorder.spool.jobs.join()
    assert len(list((tmp_path / SPOOL_DIR / "cam").glob("*.jpg"))) >= 25
    assert not job.path.exists()             # the 5 s after the event never came: nothing encoded

    db = Database(tmp_path / "db.sqlite")
    db.upsert_camera("cam")
    when = datetime.fromtimestamp(event_t + recorder.wall_offset)
    db.add_event(SimpleNamespace(id="ev1", time=when.isoformat(), camera="cam", rule_id="r", type="t", severity="high",
                                 edge="fired", track_id=1, identity=None, message="", snapshot=None, latency_ms=None),
                 clip=str(job.path))
    db.add_event(SimpleNamespace(id="other_camera", time=when.isoformat(), camera="gone", rule_id="r", type="t",
                                 severity="high", edge="fired", track_id=1, identity=None, message="", snapshot=None,
                                 latency_ms=None), clip=str(tmp_path / "never.mp4"))
    assert recover_clips(db, tmp_path, cfg) == [("ev1", job.path)]
    cap = cv2.VideoCapture(str(job.path))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert cap.read()[0] and frames >= 25    # 2 s before + 1 s after, not lost
    cap.release()
    assert not (tmp_path / SPOOL_DIR).exists()
    assert db.clear_missing_media() == 1     # no frames for the other one: its path is cleared


def test_clean_stop_leaves_no_spool(tmp_path):
    import numpy as np
    recorder = ClipRecorder(ClipConfig(pre_s=1, post_s=1, fps=10, max_width=64), tmp_path)
    frame = np.zeros((64, 64, 3), np.uint8)
    recorder.push("cam", frame, 1.0)
    job = recorder.start("cam", "e", 1.0, "d")
    recorder.push("cam", frame, 1.5)
    recorder.flush()
    assert job.path.is_file() and not (tmp_path / SPOOL_DIR).exists()


def _fsynced_paths(monkeypatch) -> list[str]:
    """Record what os.fsync is called on (as paths, via /proc/self/fd), while still really syncing."""
    import os
    seen, real = [], os.fsync

    def spy(fd):
        seen.append(os.readlink(f"/proc/self/fd/{fd}"))
        return real(fd)
    monkeypatch.setattr(os, "fsync", spy)
    return seen


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/self/fd")
def test_publish_makes_the_new_name_durable(tmp_path, monkeypatch):
    seen = _fsynced_paths(monkeypatch)
    (tmp_path / "day").mkdir()
    atomic.write_text(tmp_path / "day" / "clip.txt", "x")
    assert str(tmp_path / "day") in seen      # the folder holding the new name
    assert str(tmp_path) in seen              # and the folder holding the day folder's name


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/self/fd")
def test_spool_frames_are_fsynced_within_about_a_second(tmp_path, monkeypatch):
    import time

    import numpy as np

    from homeguard.storage.clips import FrameSpool
    seen = _fsynced_paths(monkeypatch)
    spool = FrameSpool(tmp_path, keep_s=60, sync_every_s=0.2)
    spool.add("cam", 1000.0, np.zeros((32, 32, 3), np.uint8))
    def both_synced() -> bool:  # the frame file AND its folder (the folder entry is what makes the name durable)
        return any(p.endswith("1000000.jpg") for p in seen) and str(tmp_path / "cam") in seen

    # Wait for BOTH. The first version stopped waiting once the file was synced and then asserted the folder at once:
    # the folder sync comes a moment later, so it failed on a busy disk (2026-11-14, while a training read 140k images).
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not both_synced():
        time.sleep(0.05)
    assert any(p.endswith("1000000.jpg") for p in seen)
    assert str(tmp_path / "cam") in seen


def test_database_commits_are_fsynced(tmp_path):
    db = Database(tmp_path / "x.sqlite")
    with db.engine.connect() as c:
        assert c.exec_driver_sql("pragma synchronous").scalar() == 2   # FULL
