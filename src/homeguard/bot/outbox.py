"""Telegram outbox: alerts are written to the database FIRST, then delivered, with retries.

Without it, an alert sent while the internet (or Telegram) is down is simply lost, and so is any
alert still in memory when the machine restarts. With it:
- every alert / clip / summary becomes a row in the `outbox` table (status "pending");
- delivery is tried at once; on failure the row gets attempts + 1 and a next try time with
  exponential backoff (5 s, 10 s, 20 s ... capped at 15 min, plus random jitter so many queued
  messages don't all hit Telegram at the same second);
- after MAX_AGE (24 h) a message is marked "failed" (an alert from yesterday is noise, but it stays
  visible in the database and dashboard);
- rows survive a restart, so the next start delivers what was left. Delivery is AT LEAST once: a
  kill between Telegram's reply and our "sent" commit sends that one message again after the restart.
  A repeated alert is better than a lost one.
Messages go out oldest first (see deliver_due), so the owner sees events in the order they happened.
"""

from __future__ import annotations

import json
import logging
import random
import threading
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy import select

from homeguard.bot.transport import Button, Transport
from homeguard.storage.db import Database, OutboxMessage

log = logging.getLogger(__name__)

BASE_DELAY_S = 5.0
MAX_DELAY_S = 900.0
MAX_AGE = timedelta(hours=24)


def backoff(attempts: int, rng: random.Random) -> float:
    """Seconds to wait after the n-th failed attempt: doubling from 5 s, capped at 15 min, +/-20 % jitter."""
    delay = min(BASE_DELAY_S * 2 ** (attempts - 1), MAX_DELAY_S)
    return delay * rng.uniform(0.8, 1.2)


class Outbox:
    def __init__(self, db: Database, transport: Transport, clock=datetime.now, seed: int | None = None) -> None:
        self.db = db
        self.transport = transport
        self.clock = clock
        self.rng = random.Random(seed)
        self._lock = threading.Lock()  # one delivery pass at a time (writer thread + retry thread)

    def enqueue(self, chat_id: int, kind: str, text: str, event_id: str | None = None, photo: Path | None = None,
                video: Path | None = None, buttons: list[list[Button]] | None = None) -> int:
        now = self.clock()
        with self.db.session.begin() as s:
            row = OutboxMessage(created_at=now, chat_id=chat_id, kind=kind, event_id=event_id, text=text,
                                photo=str(photo) if photo else None, video=str(video) if video else None,
                                buttons=json.dumps([[[b.text, b.data] for b in r] for r in buttons]) if buttons else None,
                                next_attempt_at=now)
            s.add(row)
            s.flush()
            return row.id

    def deliver_due(self) -> dict:
        """If any message is due, send pending messages oldest first, up to the newest due one.

        Older messages go first even if their own retry time has not come yet, so the owner always
        receives events in the order they happened. The pass stops at the first failure: the network
        is evidently still down, and hammering it with the rest would only add failed attempts."""
        counts = {"sent": 0, "retry": 0, "failed": 0}
        with self._lock:
            now = self.clock()
            with self.db.session() as s:
                pending = list(s.scalars(select(OutboxMessage).where(OutboxMessage.status == "pending")
                                         .order_by(OutboxMessage.created_at, OutboxMessage.id)).all())
            # After a long shutdown the queue may hold old alerts: they are noise now, so they are
            # marked failed WITHOUT sending (the rows stay visible in the database).
            expired = [m for m in pending if now - m.created_at >= MAX_AGE]
            if expired:
                with self.db.session.begin() as s:
                    for m in expired:
                        row = s.get(OutboxMessage, m.id)
                        row.status, row.last_error = "failed", "expired: older than 24 h, not sent"
                counts["failed"] += len(expired)
                log.warning("outbox: %d message(s) older than 24 h marked failed, not sent", len(expired))
                pending = [m for m in pending if m not in expired]
            due_idx = [i for i, m in enumerate(pending) if m.next_attempt_at <= now]
            if not due_idx:
                return counts
            for msg in pending[: due_idx[-1] + 1]:
                outcome = self._try(msg, now)
                counts[outcome] += 1
                if outcome != "sent":
                    break
        return counts

    def _try(self, msg: OutboxMessage, now: datetime) -> str:
        buttons = ([[Button(t, d) for t, d in row] for row in json.loads(msg.buttons)] if msg.buttons else None)
        photo = Path(msg.photo) if msg.photo and Path(msg.photo).is_file() else None
        video = Path(msg.video) if msg.video and Path(msg.video).is_file() else None
        try:
            message_id = self.transport.send(msg.chat_id, msg.text, photo=photo, video=video, buttons=buttons)
        except Exception as e:  # network down, Telegram 5xx, timeouts...
            attempts = msg.attempts + 1
            give_up = now - msg.created_at >= MAX_AGE
            with self.db.session.begin() as s:
                row = s.get(OutboxMessage, msg.id)
                row.attempts = attempts
                row.last_error = f"{type(e).__name__}: {e}"[:300]
                row.status = "failed" if give_up else "pending"
                row.next_attempt_at = now + timedelta(seconds=backoff(attempts, self.rng))
            if attempts == 1 or give_up:
                log.warning("telegram send failed (%s), %s", type(e).__name__, "giving up" if give_up else "will retry")
            return "failed" if give_up else "retry"
        with self.db.session.begin() as s:
            row = s.get(OutboxMessage, msg.id)
            row.status, row.sent_at, row.attempts = "sent", now, msg.attempts + 1
        if msg.kind == "alert" and msg.event_id:
            self.db.update_event(msg.event_id, telegram_message_id=message_id)
        return "sent"

    def pending_count(self) -> int:
        with self.db.session() as s:
            return len(s.scalars(select(OutboxMessage.id).where(OutboxMessage.status == "pending")).all())

    def run_forever(self, stop: threading.Event, every_s: float = 2.0) -> None:
        """Background retry loop (main.py starts it in a thread)."""
        while not stop.wait(every_s):
            try:
                self.deliver_due()
            except Exception:
                log.exception("outbox delivery pass failed")
