"""End-to-end tests of the alert + guest flow with a fake Telegram (no token, no network)."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest
from cryptography.fernet import Fernet

from homeguard.bot.alerts import AlertBot, expiry_time
from homeguard.bot.transport import FakeTransport
from homeguard.events.sink import EventRecord
from homeguard.storage.crypto import EmbeddingCipher
from homeguard.storage.db import Database

OWNER = 42
NOW = datetime(2026, 11, 1, 23, 15)


def record(event_id: str, identity: str | None = "unknown", rule: str = "person_in_driveway_at_night",
           severity: str = "high") -> EventRecord:
    return EventRecord(event_id, NOW.isoformat(), "door", rule, "zone_intrusion", severity, "fired", 7, identity,
                       "person #7 in driveway", None, 40.0)


@pytest.fixture
def setup():
    db = Database(":memory:", EmbeddingCipher(Fernet.generate_key()))
    transport = FakeTransport()
    refreshed = []
    bot = AlertBot(transport, db, OWNER, on_guest_added=lambda name, t: refreshed.append(name), clock=lambda: NOW)
    return db, transport, bot, refreshed


def raise_alert(db, bot, event_id="ev1", identity="unknown", pending=True):
    rec = record(event_id, identity)
    db.add_event(rec)
    if pending:
        rng = np.random.default_rng(0)
        db.add_embeddings(list(rng.normal(size=(3, 512))), "body", NOW, event_id=event_id)
        db.add_embeddings(list(rng.normal(size=(1, 512))), "face", NOW, event_id=event_id)
    bot.alert(rec)
    return rec


def test_unknown_person_alert_has_both_buttons(setup):
    db, transport, bot, _ = setup
    raise_alert(db, bot)
    msg = transport.sent[-1]
    assert msg.chat_id == OWNER and "HIGH" in msg.text
    assert [b.data for b in msg.buttons[0]] == ["intruder:ev1", "guest:ev1"]
    assert db.get_event("ev1").telegram_message_id == msg.message_id


def test_known_person_and_tamper_alerts_have_no_buttons(setup):
    db, transport, bot, _ = setup
    raise_alert(db, bot, "ev_known", identity="asha (face)", pending=False)
    raise_alert(db, bot, "ev_tamper", identity=None, pending=False)
    assert transport.sent[-2].buttons is None and transport.sent[-1].buttons is None


def test_full_guest_flow(setup):
    db, transport, bot, refreshed = setup
    raise_alert(db, bot)
    bot.on_callback(OWNER, "guest:ev1")
    bot.on_text(OWNER, "Ravi")
    bot.on_text(OWNER, "cousin")
    assert [b.data for b in transport.sent[-1].buttons[0]] == ["expiry:today", "expiry:1d", "expiry:7d", "expiry:30d"]
    bot.on_callback(OWNER, "expiry:7d")
    assert "Added Ravi (cousin)" in transport.sent[-1].text and "4 face/body samples" in transport.sent[-1].text
    assert db.get_event("ev1").status == "guest"
    assert len(db.gallery("body", NOW)["Ravi"]) == 3 and len(db.gallery("face", NOW)["Ravi"]) == 1
    assert refreshed == ["Ravi"]
    assert transport.removed_buttons == [1]  # the alert's buttons were removed after the decision
    # The pass expires after 7 days: gone from the gallery, then deleted.
    assert "Ravi" not in db.gallery("face", NOW + timedelta(days=8))
    assert db.remove_expired_guests(NOW + timedelta(days=8)) == ["Ravi"]


def test_intruder_deletes_pending_samples(setup):
    db, transport, bot, _ = setup
    raise_alert(db, bot)
    bot.on_callback(OWNER, "intruder:ev1")
    assert db.get_event("ev1").status == "intruder"
    assert "INTRUDER" in transport.sent[-1].text and "4 face/body samples" in transport.sent[-1].text
    assert db.delete_pending(event_id="ev1") == 0  # nothing left


def test_only_the_owner_chat_is_obeyed(setup):
    db, transport, bot, _ = setup
    raise_alert(db, bot)
    n = len(transport.sent)
    bot.on_callback(999, "intruder:ev1")
    bot.on_text(999, "hello")
    assert len(transport.sent) == n and db.get_event("ev1").status == "new"


def test_one_decision_per_alert(setup):
    db, transport, bot, _ = setup
    raise_alert(db, bot)
    bot.on_callback(OWNER, "intruder:ev1")
    bot.on_callback(OWNER, "guest:ev1")
    assert "Already handled" in transport.sent[-1].text and db.get_event("ev1").status == "intruder"


def test_cancel_and_validation(setup):
    db, transport, bot, _ = setup
    db.add_person("Asha", "family", NOW)
    raise_alert(db, bot)
    bot.on_callback(OWNER, "guest:ev1")
    bot.on_text(OWNER, "Asha")                       # a family member's name
    assert "already a family member" in transport.sent[-1].text
    bot.on_text(OWNER, "x" * 101)                    # too long
    assert "1-100 characters" in transport.sent[-1].text
    bot.on_text(OWNER, "/cancel")
    assert db.get_event("ev1").status == "new"
    bot.on_callback(OWNER, "expiry:7d")              # a stale expiry button after cancel
    assert "expired" in transport.sent[-1].text


def test_expiry_choices():
    assert expiry_time("today", NOW) == datetime(2026, 11, 2, 0, 0)
    assert expiry_time("30d", NOW) == NOW + timedelta(days=30)


def test_dry_run_log_keeps_every_message_without_the_chat_id(tmp_path):
    import json

    from homeguard.bot.transport import Button

    log = tmp_path / "logs" / "bot_dry_run.jsonl"
    t = FakeTransport(log_path=log)
    t.send(123456, "alert", photo=tmp_path / "s.jpg", buttons=[[Button("Intruder", "intruder:e1")]])
    t.send(123456, "summary")
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["text"] for r in rows] == ["alert", "summary"]
    assert rows[0]["photo"].endswith("s.jpg") and rows[0]["buttons"] == [["Intruder"]] and rows[1]["photo"] is None
    assert "123456" not in log.read_text()
