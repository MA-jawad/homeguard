"""Alerts and the guest flow, as plain synchronous logic over a Transport.

Alert: a photo (snapshot) with a caption, then the clip. If the event is about a person we do not
know, it has two buttons:

  [Intruder]  -> the event is marked "intruder"; that person's pending embeddings are deleted.
  [Allow as guest] -> the bot asks:  name? -> relationship? -> how long? (buttons)
                      -> a guest with that expiry is created, the pending face/body embeddings from
                         the event become theirs, and the live galleries are refreshed.

Only the configured chat (TELEGRAM_CHAT_ID) is obeyed: anyone else who finds the bot gets nothing.
One conversation per chat; /cancel stops it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from homeguard.bot.transport import Button, Transport
from homeguard.events.sink import EventRecord
from homeguard.storage.db import Database

log = logging.getLogger(__name__)

EXPIRY_CHOICES = {"today": "Until midnight", "1d": "1 day", "7d": "7 days", "30d": "30 days"}
ASK_NAME, ASK_RELATIONSHIP, ASK_EXPIRY = "name", "relationship", "expiry"


def expiry_time(choice: str, now: datetime) -> datetime:
    if choice == "today":
        return datetime(now.year, now.month, now.day) + timedelta(days=1)  # midnight tonight
    return now + timedelta(days=int(choice.rstrip("d")))


@dataclass
class Conversation:
    event_id: str
    step: str
    name: str = ""
    relationship: str = ""


def caption(record: EventRecord) -> str:
    icon = "\U0001F6A8" if record.severity == "high" else "⚠️"  # siren / warning sign
    when = datetime.fromisoformat(record.time).strftime("%d %b %H:%M:%S")
    who = f"\nWho: {record.identity}" if record.identity else ""
    return f"{icon} {record.severity.upper()} - {record.message}\nCamera: {record.camera} at {when}{who}"


def is_unknown_person(record: EventRecord) -> bool:
    """Ask the owner only about people the system could not name (not tamper, not vehicles)."""
    return record.identity is not None and "(" not in record.identity  # known ones look like "asha (face)"


class AlertBot:
    def __init__(self, transport: Transport, db: Database, chat_id: int,
                 on_guest_added: Callable[[str, datetime], None] | None = None,
                 clock: Callable[[], datetime] = datetime.now, outbox=None) -> None:
        self.outbox = outbox  # bot/outbox.py: alerts, clips and summaries survive network drops and restarts
        self.transport = transport
        self.db = db
        self.chat_id = chat_id
        self.on_guest_added = on_guest_added  # e.g. reload the face gallery, add body crops to today's gallery
        self.clock = clock
        self.conversations: dict[int, Conversation] = {}

    # -- out --

    def alert(self, record: EventRecord, clip: Path | None = None) -> int:
        buttons = None
        if is_unknown_person(record):
            buttons = [[Button("❌ Intruder", f"intruder:{record.id}"),
                        Button("✅ Allow as guest", f"guest:{record.id}")]]
        if self.outbox is not None:
            self.outbox.enqueue(self.chat_id, "alert", caption(record), event_id=record.id,
                                photo=Path(record.snapshot) if record.snapshot else None, video=clip, buttons=buttons)
            self.outbox.deliver_due()
            row = self.db.get_event(record.id)
            return row.telegram_message_id if row else None
        photo = Path(record.snapshot) if record.snapshot and Path(record.snapshot).is_file() else None
        message_id = self.transport.send(self.chat_id, caption(record), photo=photo,
                                         video=clip if clip and Path(clip).is_file() else None, buttons=buttons)
        self.db.update_event(record.id, telegram_message_id=message_id)
        return message_id

    def daily_summary(self, day: str, totals: list, events_by_severity: dict[str, int],
                      digest: dict[str, int] | None = None) -> int:
        """Once a day: people/vehicles IN/OUT per line, how many alerts there were, and the digest: the
        LOW events of the day per rule, which are not sent one by one (events/policy.py)."""
        lines = [f"HomeGuard summary for {day}"]
        for row in totals:
            lines.append(f"{row.camera_id} / {row.line} / {row.class_name}: {row.direction.upper()} {row.count}")
        if len(lines) == 1:
            lines.append("No counting-line crossings.")
        alerts = {sev: n for sev, n in events_by_severity.items() if sev != "review"}
        lines.append("Alerts: " + (", ".join(f"{n} {sev}" for sev, n in sorted(alerts.items())) or "none"))
        if digest:
            lines.append("Today's low-priority events:")
            lines += [f"  {rule}: {n}" for rule, n in sorted(digest.items())]
        if events_by_severity.get("review"):
            lines.append(f"{events_by_severity['review']} detection(s) waiting for review on the dashboard "
                         "(possible fights, falls on cameras not marked eye-level, experimental rules; not sent as alerts).")
        if self.outbox is not None:
            self.outbox.enqueue(self.chat_id, "summary", "\n".join(lines))
            self.outbox.deliver_due()
            return 0
        return self.transport.send(self.chat_id, "\n".join(lines))

    def send_clip(self, event_id: str, clip: Path) -> None:
        """Clips finish a few seconds after the alert (they include time AFTER the event)."""
        if Path(clip).is_file():
            if self.outbox is not None:
                self.outbox.enqueue(self.chat_id, "clip", f"Clip for event {event_id}", event_id=event_id, video=Path(clip))
                self.outbox.deliver_due()
            else:
                self.transport.send(self.chat_id, f"Clip for event {event_id}", video=Path(clip))

    # -- in --

    def _authorised(self, chat_id: int) -> bool:
        if chat_id != self.chat_id:
            log.warning("ignored message from unknown chat %s", chat_id)
            return False
        return True

    def on_callback(self, chat_id: int, data: str) -> None:
        if not self._authorised(chat_id):
            return
        action, _, rest = data.partition(":")
        if action == "expiry":
            self._finish_guest(chat_id, rest)
            return
        event = self.db.get_event(rest)
        if event is None:
            self.transport.send(chat_id, "That event no longer exists.")
            return
        if event.status != "new":
            self.transport.send(chat_id, f"Already handled: marked as {event.status}.")
            return
        if event.telegram_message_id:
            self.transport.remove_buttons(chat_id, event.telegram_message_id)  # one decision per alert
        if action == "intruder":
            self.db.update_event(event.id, status="intruder")
            deleted = self.db.delete_pending(event_id=event.id)
            clip = f"\nClip: {event.clip}" if event.clip else ""
            self.transport.send(chat_id, f"Marked as INTRUDER. Snapshot and clip are kept as evidence.{clip}\n"
                                         f"({deleted} face/body samples of this person were deleted.)")
        elif action == "guest":
            self.conversations[chat_id] = Conversation(event.id, ASK_NAME)
            self.transport.send(chat_id, "Guest's name? (/cancel to stop)")

    def on_text(self, chat_id: int, text: str) -> None:
        if not self._authorised(chat_id):
            return
        text = (text or "").strip()
        conv = self.conversations.get(chat_id)
        if text == "/cancel":
            self.conversations.pop(chat_id, None)
            self.transport.send(chat_id, "Cancelled. The alert is still open.")
            return
        if conv is None:
            self.transport.send(chat_id, "Nothing to answer right now. Alerts with buttons will come here.")
            return
        if conv.step == ASK_NAME:
            if not text or len(text) > 100:
                self.transport.send(chat_id, "Please send a name (1-100 characters).")
                return
            family = {name for pid, name in self.db.active_people(self.clock()).items()}
            if text in family and not self._is_guest(text):
                self.transport.send(chat_id, f"{text} is already a family member. Please use another name.")
                return
            conv.name, conv.step = text, ASK_RELATIONSHIP
            self.transport.send(chat_id, f"How is {text} related to you? (e.g. friend, aunt, plumber)")
        elif conv.step == ASK_RELATIONSHIP:
            if not text or len(text) > 100:
                self.transport.send(chat_id, "Please send a relationship (1-100 characters).")
                return
            conv.relationship, conv.step = text, ASK_EXPIRY
            self.transport.send(chat_id, f"How long may {conv.name} visit without alerts?",
                                buttons=[[Button(label, f"expiry:{key}") for key, label in EXPIRY_CHOICES.items()]])
        else:
            self.transport.send(chat_id, "Please choose one of the buttons above (or /cancel).")

    def _is_guest(self, name: str) -> bool:
        from sqlalchemy import select

        from homeguard.storage.db import Person
        with self.db.session() as s:
            person = s.scalar(select(Person).where(Person.name == name))
            return person is not None and person.kind == "guest"

    def _finish_guest(self, chat_id: int, choice: str) -> None:
        conv = self.conversations.get(chat_id)
        if conv is None or conv.step != ASK_EXPIRY or choice not in EXPIRY_CHOICES:
            self.transport.send(chat_id, "That button has expired. Open the alert again.")
            return
        now = self.clock()
        expires = expiry_time(choice, now)
        person_id = self.db.add_guest(conv.name, conv.relationship, now, expires, event_id=conv.event_id,
                                      consent_note=f"added by the owner via Telegram from event {conv.event_id} "
                                                   f"on {now:%Y-%m-%d %H:%M}")
        linked = self.db.attach_pending(conv.event_id, person_id)
        self.db.update_event(conv.event_id, status="guest")
        del self.conversations[chat_id]
        if self.on_guest_added is not None:
            self.on_guest_added(conv.name, now)
        self.transport.send(chat_id, f"Added {conv.name} ({conv.relationship}) as a guest until "
                                     f"{expires:%d %b %H:%M}. {linked} face/body samples linked.\n"
                                     f"Low-risk alerts about them stop now; night alerts still need a face match.")
