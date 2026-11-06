"""Helper for test_crash_recovery.py: does the real storage work in a loop until it is killed.

    python tests/crash_worker.py <folder>

Per round: an event through the real EventSink (snapshot + log line, on the background writer), its
database row, an outbox message (the network is down, so it stays pending), a line count, and a clip
encoded by ffmpeg in the background. Only AFTER the database commits does it print the event id, so
every printed id is a promise the parent can check after killing this process.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from homeguard.bot.outbox import Outbox
from homeguard.bot.transport import FakeTransport
from homeguard.events.counting import Crossing
from homeguard.events.rules import Event
from homeguard.events.sink import EventSink
from homeguard.events.trigger import Edge
from homeguard.storage.clips import ClipRecorder
from homeguard.storage.config import ClipConfig
from homeguard.storage.db import Database
from homeguard.storage.writer import BackgroundWriter


class Down(FakeTransport):
    def send(self, *args, **kwargs):
        raise ConnectionError("network down")


def main() -> None:
    folder = Path(sys.argv[1])
    db = Database(folder / "db.sqlite")
    db.upsert_camera("cam")
    writer = BackgroundWriter()
    sink = EventSink(folder / "events", True, writer)
    clips = ClipRecorder(ClipConfig(pre_s=1, post_s=0, fps=100, max_width=640), folder / "events")
    outbox = Outbox(db, Down())
    frame = np.random.default_rng(0).integers(0, 255, (360, 640, 3), np.uint8)
    while True:
        t = time.monotonic()
        now = datetime.now()
        record = sink.write(Event("r", "zone_intrusion", "cam", now, Edge.FIRED, 1, "crash test", "high"), frame, None, None, 1.0)
        clips.push("cam", frame, t)
        job = clips.start("cam", record.id, t, now.strftime("%Y-%m-%d"))
        db.add_event(record, clip=str(job.path))
        db.add_crossings([Crossing(now, "cam", "gate", "person", "in", 1)])
        outbox.enqueue(1, "alert", record.id, event_id=record.id)
        print(record.id, flush=True)
        clips.push("cam", frame, t + 0.01)  # past job.until: encoding starts in the background


if __name__ == "__main__":
    main()
