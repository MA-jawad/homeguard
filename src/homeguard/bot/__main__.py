"""Try the whole alert + guest flow without Telegram (--dry-run), or check the real bot setup.

    uv run python -m homeguard.bot --dry-run     # synthetic event, scripted owner, nothing sent anywhere
    uv run python -m homeguard.bot               # needs TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env;
                                                 # sends one test message, then listens until Ctrl-C

Dry run: an in-memory database with a fresh random key (nothing is written to disk), a synthetic
snapshot (coloured rectangles, no person), random "embeddings", and a scripted owner who presses
"Allow as guest", types a name and relationship and picks "7 days"; then a second alert answered
with "Intruder". Every message the bot would send is printed.
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from cryptography.fernet import Fernet

from homeguard.bot.alerts import AlertBot
from homeguard.bot.transport import FakeTransport, TelegramTransport
from homeguard.config import REPO_ROOT
from homeguard.events.sink import EventRecord
from homeguard.logging_setup import setup_logging
from homeguard.storage.crypto import EmbeddingCipher
from homeguard.storage.db import Database

OWNER = 1001  # pretend chat id


def synthetic_event(event_id: str, folder: Path, now: datetime, severity: str = "high") -> EventRecord:
    img = np.full((360, 640, 3), 40, np.uint8)
    cv2.rectangle(img, (280, 120), (360, 340), (40, 40, 220), 3)  # a box where a person would be
    cv2.putText(img, "synthetic snapshot", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    snap = folder / f"{event_id}.jpg"
    cv2.imwrite(str(snap), img)
    return EventRecord(event_id, now.isoformat(timespec="seconds"), "door", "person_in_driveway_at_night",
                       "zone_intrusion", severity, "fired", 7, "unknown", "person #7 in driveway", str(snap), 45.0)


def dry_run() -> None:
    now = datetime(2026, 11, 1, 23, 15)
    transport = FakeTransport(echo=True)
    db = Database(":memory:", EmbeddingCipher(Fernet.generate_key()))
    added = []
    bot = AlertBot(transport, db, OWNER, on_guest_added=lambda name, t: added.append(name), clock=lambda: now)
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        for event_id in ("ev_guest", "ev_intruder"):
            record = synthetic_event(event_id, Path(tmp), now)
            db.add_event(record)
            db.add_embeddings(list(rng.normal(size=(3, 512))), "body", now, event_id=event_id)  # pending
            db.add_embeddings(list(rng.normal(size=(2, 512))), "face", now, event_id=event_id)
            bot.alert(record)

        print("\n--- owner presses 'Allow as guest' on the first alert ---")
        bot.on_callback(OWNER, "guest:ev_guest")
        bot.on_text(OWNER, "Ravi Kumar")
        bot.on_text(OWNER, "cousin")
        bot.on_callback(OWNER, "expiry:7d")
        print("\n--- owner presses 'Intruder' on the second alert ---")
        bot.on_callback(OWNER, "intruder:ev_intruder")
        print("\n--- a stranger's chat presses a button (ignored) ---")
        bot.on_callback(999, "guest:ev_intruder")

    print("\nResult:")
    print("  events:", {e: db.get_event(e).status for e in ("ev_guest", "ev_intruder")})
    print("  active people:", db.active_people(now))
    print("  guest face/body samples:", {k: len(v) for k, v in db.gallery("face", now).items()},
          {k: len(v) for k, v in db.gallery("body", now).items()})
    print("  gallery refresh hook called for:", added)
    print(f"  messages the bot sent: {len(transport.sent)}")


def live_check() -> None:
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env", override=False)
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        raise SystemExit("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set in .env (see .env.example). "
                         "Use --dry-run to try the flow without Telegram.")
    replies = []
    transport = TelegramTransport(token, on_callback=lambda c, d: replies.append(d), on_text=lambda c, t: replies.append(t))
    transport.send(int(chat), "HomeGuard bot connected. This is a test message.")
    print("sent a test message; listening (Ctrl-C to stop)")
    try:
        while True:
            time.sleep(1)
            while replies:
                print("received:", replies.pop(0))
    except KeyboardInterrupt:
        transport.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    setup_logging()
    dry_run() if args.dry_run else live_check()


if __name__ == "__main__":
    main()
