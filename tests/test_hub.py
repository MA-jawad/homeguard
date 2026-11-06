"""Tests for the EventHub: pending samples, guest approval refreshing galleries, visits, housekeeping.

A tiny fake pipeline holds the real IdentityResolver and FaceGallery; embeddings are random."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
from cryptography.fernet import Fernet

from homeguard.bot.alerts import AlertBot
from homeguard.bot.transport import FakeTransport
from homeguard.events.sink import EventRecord
from homeguard.hub import EventHub
from homeguard.storage.clips import ClipRecorder
from homeguard.storage.config import ClipConfig, RetentionConfig, StorageConfig
from homeguard.storage.crypto import EmbeddingCipher
from homeguard.storage.db import Database
from homeguard.vision.face_gallery import FaceGallery
from homeguard.vision.identity import IdentityResolver, Status, load_identity_config

NOW = datetime(2026, 11, 1, 23, 0)


def unit(rng, n=1):
    v = rng.normal(size=(n, 512)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def make_hub(tmp_path, with_key=True):
    pipeline = SimpleNamespace(identity=IdentityResolver(load_identity_config()), face_samples={}, gallery=FaceGallery())
    db = Database(":memory:", EmbeddingCipher(Fernet.generate_key()) if with_key else None)
    storage = StorageConfig(db_path=tmp_path / "db.sqlite", media_dir=tmp_path / "media",
                            clips=ClipConfig(pre_s=1, post_s=1, fps=5, max_width=320),
                            retention=RetentionConfig(days=14, max_gb=1, pending_embedding_days=2))
    hub = EventHub(pipeline, db, ClipRecorder(storage.clips, storage.media_dir), storage)
    transport = FakeTransport()
    hub.bot = AlertBot(transport, db, 7, on_guest_added=hub.refresh_galleries, clock=lambda: NOW)
    return hub, pipeline, db, transport


def unknown_event(event_id="ev1", track=3):
    return EventRecord(event_id, NOW.isoformat(), "garden", "person_in_driveway_at_night", "zone_intrusion", "high",
                       "fired", track, "unknown", "person #3 in driveway", None, 30.0)


def test_unknown_person_event_keeps_pending_samples_and_alerts(tmp_path):
    hub, pipeline, db, transport = make_hub(tmp_path)
    rng = np.random.default_rng(0)
    for e in unit(rng, 4):
        pipeline.identity.observe_body("garden", 3, e, NOW)
    pipeline.face_samples[("garden", 3)] = list(unit(rng, 2))
    hub.on_records("garden", [unknown_event()], NOW, 100.0)
    assert db.get_event("ev1") is not None and transport.sent[-1].buttons is not None
    assert db.delete_pending(event_id="ev1") == 6  # 4 body + 2 face were stored (encrypted)


def test_no_key_means_no_pending_samples(tmp_path):
    hub, pipeline, db, _ = make_hub(tmp_path, with_key=False)
    pipeline.identity.observe_body("garden", 3, unit(np.random.default_rng(1))[0], NOW)
    hub.on_records("garden", [unknown_event()], NOW, 100.0)  # must not raise
    assert db.get_event("ev1").status == "new"


def test_guest_approval_updates_live_face_and_body_galleries(tmp_path):
    hub, pipeline, db, _ = make_hub(tmp_path)
    rng = np.random.default_rng(2)
    look = unit(rng)[0]
    for _ in range(4):
        crop = look + 0.02 * rng.normal(size=512)
        pipeline.identity.observe_body("garden", 3, crop / np.linalg.norm(crop), NOW)
    face = unit(rng)[0]
    pipeline.face_samples[("garden", 3)] = [face]
    hub.on_records("garden", [unknown_event()], NOW, 100.0)
    hub.bot.on_callback(7, "guest:ev1")
    hub.bot.on_text(7, "Ravi")
    hub.bot.on_text(7, "cousin")
    hub.bot.on_callback(7, "expiry:1d")
    # Face: the guest is now in the live gallery.
    assert pipeline.gallery.match(face, 0.33).name == "Ravi"
    # Body: a new track with the same look on another camera is now named (same day).
    for _ in range(4):
        crop = look + 0.02 * rng.normal(size=512)
        pipeline.identity.observe_body("gate", 9, crop / np.linalg.norm(crop), NOW + timedelta(minutes=5))
    ident = pipeline.identity.resolve("gate", 9, NOW + timedelta(minutes=5))
    assert ident.status == Status.PROBABLE and ident.name == "Ravi"


def test_visits_for_known_people(tmp_path):
    hub, pipeline, db, _ = make_hub(tmp_path)
    db.add_person("asha", "family", NOW)
    pipeline.identity.observe_face("door", 1, "asha", 0.6, NOW)
    pipeline.identity.observe_face("door", 1, "asha", 0.6, NOW)
    for s in (0, 5, 12, 30):  # written at most every 10 s
        hub.record_visits("door", NOW + timedelta(seconds=s))
    visits = db.visits_on(NOW - timedelta(hours=1), NOW + timedelta(hours=1))
    assert len(visits) == 1 and (visits[0].end - visits[0].start).total_seconds() == 30


def test_housekeeping_expires_guests_and_purges_old_pending(tmp_path):
    hub, pipeline, db, _ = make_hub(tmp_path)
    (tmp_path / "media").mkdir()
    rng = np.random.default_rng(3)
    guest = db.add_guest("bob", "friend", NOW - timedelta(days=2), NOW - timedelta(days=1))
    db.add_embeddings(list(unit(rng, 1)), "face", NOW - timedelta(days=2), guest)
    pipeline.gallery.add("bob", unit(rng, 1))
    db.add_embeddings(list(unit(rng, 2)), "body", NOW - timedelta(days=3), event_id="old")
    hub.housekeeping(NOW)
    assert db.active_people(NOW) == {} and "bob" not in pipeline.gallery.templates
    assert db.delete_pending(event_id="old") == 0



def test_review_events_are_stored_but_not_sent(tmp_path):
    hub, pipeline, db, transport = make_hub(tmp_path)
    r = EventRecord("rv1", NOW.isoformat(), "garden", "fight", "action", "review", "fired", 3, None,
                    "for review: fight", None, 30.0)
    n = len(transport.sent)
    hub.on_records("garden", [r], NOW, 100.0)
    assert db.get_event("rv1").status == "review" and len(transport.sent) == n


def event_of(event_id, severity):
    return EventRecord(event_id, NOW.isoformat(), "garden", f"rule_{severity}", "zone_intrusion", severity, "fired", None,
                       None, "something", None, 30.0)


def test_policy_table():
    from homeguard.events.policy import DASHBOARD, DIGEST, INSTANT, route
    assert (route("high"), route("low"), route("review")) == (INSTANT, DIGEST, DASHBOARD)
    assert route("something new") == INSTANT  # never silent by accident


def test_only_high_events_notify_and_low_ones_reach_the_digest(tmp_path):
    hub, pipeline, db, transport = make_hub(tmp_path)
    hub.pipeline.cfg = SimpleNamespace(daily_summary_at="21:00")
    hub.on_records("garden", [event_of("h", "high"), event_of("l1", "low"), event_of("l2", "low"), event_of("r", "review")],
                   NOW, 100.0)
    assert [m.text.split(" - ")[0][-4:] for m in transport.sent] == ["HIGH"]  # one notification, not four
    assert {e: db.get_event(e) is not None for e in ("h", "l1", "l2", "r")} == {"h": True, "l1": True, "l2": True, "r": True}
    assert hub.maybe_send_summary(NOW)
    digest = transport.sent[-1].text
    assert "rule_low: 2" in digest and "1 detection(s) waiting for review" in digest
