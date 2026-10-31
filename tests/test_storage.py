"""Tests for the database, embedding encryption, guest expiry, clips and retention.

Synthetic data only: random vectors and generated frames (privacy rule for the lab PC)."""

from __future__ import annotations

import os
import subprocess
from datetime import datetime, timedelta

import imageio_ffmpeg
import numpy as np
import pytest
from cryptography.fernet import Fernet

from homeguard.events.sink import EventRecord
from homeguard.storage.clips import ClipRecorder
from homeguard.storage.config import ClipConfig, RetentionConfig, load_storage_config
from homeguard.storage.crypto import EmbeddingCipher
from homeguard.storage.db import Database, Embedding
from homeguard.storage.retention import apply_retention

NOW = datetime(2026, 11, 1, 10, 0)


@pytest.fixture
def db():
    return Database(":memory:", EmbeddingCipher(Fernet.generate_key()))


def vec(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


# ---- encryption ---------------------------------------------------------------------------

def test_cipher_roundtrip_and_wrong_key():
    a = EmbeddingCipher(Fernet.generate_key())
    token = a.encrypt(vec(0))
    np.testing.assert_array_equal(a.decrypt(token), vec(0))
    assert vec(0).tobytes() not in token  # the raw vector is not in the stored bytes
    with pytest.raises(ValueError):
        EmbeddingCipher(Fernet.generate_key()).decrypt(token)


def test_database_stores_only_ciphertext(db):
    pid = db.add_person("alice", "family", NOW)
    db.add_embeddings([vec(1)], "face", NOW, pid)
    with db.session() as s:
        row = s.query(Embedding).one()
    assert vec(1).tobytes() not in row.vector_enc


def test_no_key_no_embeddings():
    plain = Database(":memory:", cipher=None)
    pid = plain.add_person("alice", "family", NOW)
    with pytest.raises(RuntimeError):
        plain.add_embeddings([vec(1)], "face", NOW, pid)


# ---- people, guests, gallery ---------------------------------------------------------------

def test_gallery_has_family_and_active_guests_only(db):
    alice = db.add_person("alice", "family", NOW)
    db.add_embeddings([vec(1), vec(2)], "face", NOW, alice)
    bob = db.add_guest("bob", "plumber", NOW, NOW + timedelta(hours=4))
    db.add_embeddings([vec(3)], "face", NOW, bob)
    db.add_embeddings([vec(4)], "body", NOW, bob)
    gallery = db.gallery("face", NOW + timedelta(hours=1))
    assert set(gallery) == {"alice", "bob"} and len(gallery["alice"]) == 2
    np.testing.assert_allclose(gallery["bob"][0], vec(3))
    assert set(db.gallery("face", NOW + timedelta(hours=5))) == {"alice"}  # pass expired
    assert set(db.gallery("body", NOW + timedelta(hours=1))) == {"bob"}


def test_expired_guests_are_deleted_with_their_embeddings(db):
    bob = db.add_guest("bob", "friend", NOW, NOW + timedelta(days=1))
    db.add_embeddings([vec(3)], "face", NOW, bob)
    assert db.remove_expired_guests(NOW + timedelta(hours=1)) == []
    assert db.remove_expired_guests(NOW + timedelta(days=2)) == ["bob"]
    with db.session() as s:
        assert s.query(Embedding).count() == 0


def test_returning_guest_gets_a_new_pass(db):
    first = db.add_guest("bob", "friend", NOW, NOW + timedelta(days=1))
    again = db.add_guest("bob", "friend", NOW + timedelta(days=3), NOW + timedelta(days=4))
    assert first == again
    assert db.active_people(NOW + timedelta(days=2)) == {}
    assert db.active_people(NOW + timedelta(days=3, hours=1)) == {first: "bob"}


def test_pending_embeddings_attach_or_purge(db):
    db.add_embeddings([vec(5), vec(6)], "body", NOW, event_id="ev1")
    db.add_embeddings([vec(7)], "body", NOW - timedelta(days=5), event_id="ev_old")
    guest = db.add_guest("carol", "aunt", NOW, NOW + timedelta(days=7), event_id="ev1")
    assert db.attach_pending("ev1", guest) == 2
    assert db.delete_pending(older_than=NOW - timedelta(days=2)) == 1  # the old unknown person's vectors
    assert len(db.gallery("body", NOW)["carol"]) == 2


def test_events_and_decisions(db):
    record = EventRecord("ev1", NOW.isoformat(), "door", "person_in_driveway_at_night", "zone_intrusion", "high",
                         "fired", 7, "unknown", "person #7 in driveway", "/x/snap.jpg", 41.0)
    db.add_event(record, clip="/x/ev1.mp4")
    db.update_event("ev1", status="intruder", telegram_message_id=12)
    row = db.get_event("ev1")
    assert row.status == "intruder" and row.clip == "/x/ev1.mp4" and row.severity == "high"


def test_visits_extend_then_split(db):
    alice = db.add_person("alice", "family", NOW)
    for minutes in (0, 2, 4, 20):  # a 16-minute gap starts a second visit
        db.record_visit(alice, "door", 1, NOW + timedelta(minutes=minutes))
    visits = db.visits_on(NOW, NOW + timedelta(days=1))
    assert sorted((v.end - v.start).total_seconds() for v in visits) == [0, 240]


def test_storage_config_paths_outside_repo():
    from homeguard.config import REPO_ROOT
    cfg = load_storage_config()
    assert not cfg.db_path.resolve().is_relative_to(REPO_ROOT)
    assert not cfg.media_dir.resolve().is_relative_to(REPO_ROOT)


# ---- clips ------------------------------------------------------------------------------------

def frame(i: int, w: int = 1920, h: int = 1080) -> np.ndarray:
    img = np.zeros((h, w, 3), np.uint8)
    img[:, : (i * 37) % w] = 200  # changes every frame
    return img


def count_frames(path) -> int:
    out = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(path), "-map", "0:v", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    return int(out.rsplit("frame=", 1)[1].split()[0])


def test_clip_has_frames_before_and_after_the_event(tmp_path):
    rec = ClipRecorder(ClipConfig(pre_s=2, post_s=1, fps=10, max_width=640), tmp_path)
    t, job = 0.0, None
    for i in range(30 * 6):  # 6 s of a 30 fps camera
        t = i / 30
        rec.push("cam", frame(i), t)
        if job is None and t >= 4.0:
            job = rec.start("cam", "ev1", t, "2026-11-01")
    assert job.done.wait(30)
    assert job.path.is_file()
    n = count_frames(job.path)
    assert 28 <= n <= 32  # ~2 s before + ~1 s after at 10 fps


def test_clip_flush_on_shutdown(tmp_path):
    rec = ClipRecorder(ClipConfig(pre_s=1, post_s=10, fps=5, max_width=320), tmp_path)
    for i in range(10):
        rec.push("cam", frame(i, 640, 360), i / 5)
    job = rec.start("cam", "ev2", 2.0, "d")
    rec.flush()
    assert job.done.is_set() and job.path.is_file()


# ---- retention ----------------------------------------------------------------------------------

def make_file(path, size: int, age_days: float, now: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    os.utime(path, (now - age_days * 86400, now - age_days * 86400))


def test_retention_by_age_and_by_size(tmp_path):
    now = 1_800_000_000.0
    make_file(tmp_path / "d1" / "old.jpg", 100, 20, now)    # older than 14 days
    make_file(tmp_path / "d2" / "a.mp4", 600, 3, now)       # oldest of the recent ones
    make_file(tmp_path / "d2" / "b.mp4", 600, 2, now)
    make_file(tmp_path / "d3" / "c.jpg", 600, 1, now)
    make_file(tmp_path / "events.jsonl", 10_000, 30, now)    # not media: never touched
    cfg = RetentionConfig(days=14, max_gb=1300 / 1024**3)   # room for 2 of the 3 recent files
    res = apply_retention(tmp_path, cfg, now)
    assert (res.deleted_old, res.deleted_for_space) == (1, 1)
    assert not (tmp_path / "d1").exists()                    # empty day folder removed
    assert not (tmp_path / "d2" / "a.mp4").exists()
    assert (tmp_path / "d2" / "b.mp4").exists() and (tmp_path / "d3" / "c.jpg").exists()
    assert (tmp_path / "events.jsonl").exists()


def test_clip_keeps_target_rate_from_a_slower_irregular_source(tmp_path):
    # Frames every 0.077 s (13 fps pipeline): the schedule must keep ~10 fps, not every 2nd frame.
    rec = ClipRecorder(ClipConfig(pre_s=3, post_s=0.5, fps=10, max_width=320), tmp_path)
    job = None
    for i in range(80):
        t = i * 0.077
        rec.push("cam", frame(i, 640, 360), t)
        if job is None and t >= 3.0:
            job = rec.start("cam", "ev3", t, "d")
    assert job.done.wait(30)
    times = [t for t, _ in job.frames]
    rate = (len(times) - 1) / (times[-1] - times[0])
    assert 8.5 <= rate <= 10.5
