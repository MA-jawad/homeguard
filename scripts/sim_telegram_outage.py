"""Simulate a Telegram/network outage: how many alerts arrive, with and without the outbox.

    uv run python scripts/sim_telegram_outage.py

Simulated clock (no real network, no token): 60 alerts, one every 10 s for 10 minutes. The network is
down from minute 2 to minute 7. At minute 5 the process "restarts" (a fresh bot reading the same
database file). The retry loop runs every 2 s, as in homeguard.main.
- before: AlertBot sends directly (what Phase 7 did): a failed send is logged and lost.
- after:  AlertBot with the outbox: queued in SQLite, retried with backoff, survives the restart.
"""

from __future__ import annotations

import json
import re
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

from cryptography.fernet import Fernet

from homeguard.bot.alerts import AlertBot
from homeguard.bot.outbox import Outbox
from homeguard.bot.transport import FakeTransport
from homeguard.events.sink import EventRecord
from homeguard.storage.crypto import EmbeddingCipher
from homeguard.storage.db import Database

T0 = datetime(2026, 11, 3, 12, 0)
DOWN = (T0 + timedelta(minutes=2), T0 + timedelta(minutes=7))
RESTART = T0 + timedelta(minutes=5)


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now


class FlakyTransport(FakeTransport):
    """Fails like a dropped connection while the clock is inside the outage window."""

    def __init__(self, clock: Clock) -> None:
        super().__init__()
        self.clock = clock
        self.delivered_at: dict[str, datetime] = {}

    def send(self, chat_id, text, photo=None, video=None, buttons=None) -> int:
        if DOWN[0] <= self.clock() < DOWN[1]:
            raise ConnectionError("network unreachable")
        msg_id = super().send(chat_id, text, photo, video, buttons)
        self.delivered_at[re.search(r"alert #(\d+)", text).group(1)] = self.clock()
        return msg_id


def record(i: int, when: datetime) -> EventRecord:
    return EventRecord(f"ev{i:03d}", when.isoformat(), "gate", "person_in_driveway_at_night", "zone_intrusion", "high",
                       "fired", i, None, f"alert #{i}", None, 40.0)


def run(use_outbox: bool) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "hg.sqlite"
        clock = Clock()
        transport = FlakyTransport(clock)

        def make_bot():
            db = Database(db_path, EmbeddingCipher(Fernet.generate_key()))
            outbox = Outbox(db, transport, clock=clock, seed=0) if use_outbox else None
            return db, AlertBot(transport, db, 1, clock=clock, outbox=outbox), outbox

        db, bot, outbox = make_bot()
        created: dict[str, datetime] = {}
        lost = 0
        for second in range(0, 20 * 60):  # run 20 minutes so retries can finish
            clock.now = T0 + timedelta(seconds=second)
            if clock.now == RESTART:
                db, bot, outbox = make_bot()  # restart: in-memory state gone, the database file stays
            if second < 600 and second % 10 == 0:
                i = second // 10
                r = record(i, clock.now)
                db.add_event(r)
                created[str(i)] = clock.now
                try:
                    bot.alert(r)
                except ConnectionError:
                    lost += 1  # direct sending: the alert is gone
            if outbox is not None and second % 2 == 0:
                outbox.deliver_due()
        delays = [(transport.delivered_at[k] - created[k]).total_seconds() for k in transport.delivered_at]
        return {"alerts": len(created), "delivered": len(transport.delivered_at), "lost": len(created) - len(transport.delivered_at),
                "max_delay_s": max(delays) if delays else None,
                "in_order": list(transport.delivered_at) == sorted(transport.delivered_at, key=int)}


def main() -> None:
    result = {"before_direct_send": run(False), "after_outbox": run(True)}
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
