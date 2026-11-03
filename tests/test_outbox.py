"""Tests for the Telegram outbox: retry with backoff, order, giving up, surviving a restart."""

from __future__ import annotations

import random
from datetime import datetime, timedelta

from cryptography.fernet import Fernet

from homeguard.bot.outbox import Outbox, backoff
from homeguard.bot.transport import FakeTransport
from homeguard.storage.crypto import EmbeddingCipher
from homeguard.storage.db import Database

T0 = datetime(2026, 11, 3, 12, 0)


class Clock:
    def __init__(self):
        self.now = T0

    def __call__(self):
        return self.now


class Flaky(FakeTransport):
    def __init__(self):
        super().__init__()
        self.down = False

    def send(self, chat_id, text, photo=None, video=None, buttons=None):
        if self.down:
            raise ConnectionError("down")
        return super().send(chat_id, text, photo, video, buttons)


def setup(path=":memory:"):
    clock, transport = Clock(), Flaky()
    db = Database(path, EmbeddingCipher(Fernet.generate_key()))
    return clock, transport, db, Outbox(db, transport, clock=clock, seed=0)


def test_backoff_doubles_and_caps():
    rng = random.Random(0)
    assert 4 <= backoff(1, rng) <= 6 and 8 <= backoff(2, rng) <= 12
    assert backoff(30, rng) <= 900 * 1.2


def test_failed_send_is_retried_after_backoff():
    clock, transport, db, ob = setup()
    transport.down = True
    ob.enqueue(1, "alert", "a")
    assert ob.deliver_due() == {"sent": 0, "retry": 1, "failed": 0}
    transport.down = False
    assert ob.deliver_due()["sent"] == 0                 # not due yet (backoff ~5 s)
    clock.now += timedelta(seconds=7)
    assert ob.deliver_due()["sent"] == 1 and ob.pending_count() == 0
    assert [m.text for m in transport.sent] == ["a"]


def test_messages_arrive_in_order_after_an_outage():
    clock, transport, db, ob = setup()
    transport.down = True
    for i in range(5):
        ob.enqueue(1, "alert", f"m{i}")
        ob.deliver_due()
        clock.now += timedelta(seconds=30)
    transport.down = False
    clock.now += timedelta(minutes=20)
    ob.deliver_due()
    assert [m.text for m in transport.sent] == [f"m{i}" for i in range(5)]


def test_gives_up_after_a_day():
    clock, transport, db, ob = setup()
    transport.down = True
    ob.enqueue(1, "alert", "old")
    clock.now += timedelta(hours=25)
    assert ob.deliver_due()["failed"] == 1 and ob.pending_count() == 0


def test_pending_messages_survive_a_restart(tmp_path):
    path = tmp_path / "hg.sqlite"
    key = Fernet.generate_key()
    clock, transport = Clock(), Flaky()
    transport.down = True
    ob = Outbox(Database(path, EmbeddingCipher(key)), transport, clock=clock)
    ob.enqueue(1, "alert", "during outage")
    ob.deliver_due()
    # "restart": new objects, same database file
    transport.down = False
    clock.now += timedelta(minutes=1)
    ob2 = Outbox(Database(path, EmbeddingCipher(key)), transport, clock=clock)
    assert ob2.pending_count() == 1
    ob2.deliver_due()
    assert [m.text for m in transport.sent] == ["during outage"]
