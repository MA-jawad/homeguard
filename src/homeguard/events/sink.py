"""Where events go: a JSON line per event plus an annotated snapshot, under ~/hg-data/events.

Phase 7 adds the database and Telegram; until then this file is the record of what happened.
Snapshots can show people, so they live in hg-data (outside the repo), never in Git.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from homeguard.events.rules import Event

log = logging.getLogger(__name__)

SEVERITY_COLOUR = {"high": (40, 40, 220), "low": (40, 170, 240)}  # BGR: red / amber


@dataclass(frozen=True)
class EventRecord:
    id: str
    time: str                  # ISO local time
    camera: str
    rule_id: str
    type: str
    severity: str
    edge: str
    track_id: int | None
    identity: str | None       # e.g. "asha (face)", "unknown", None for tamper events
    message: str
    snapshot: str | None       # path to the JPEG, or None
    latency_ms: float | None   # frame grab -> event created


class EventSink:
    def __init__(self, folder: Path, snapshots: bool = True) -> None:
        self.folder = folder
        self.snapshots = snapshots
        self.folder.mkdir(parents=True, exist_ok=True)
        self.log_path = folder / "events.jsonl"
        self._lock = threading.Lock()
        self.records: list[EventRecord] = []

    def write(self, event: Event, frame: np.ndarray | None, box: tuple | None, identity: str | None,
              latency_ms: float | None) -> EventRecord:
        event_id = uuid.uuid4().hex[:10]
        snapshot = None
        if self.snapshots and frame is not None:
            snapshot = self._snapshot(event, event_id, frame, box)
        record = EventRecord(event_id, event.time.isoformat(timespec="milliseconds"), event.camera, event.rule_id,
                             event.type, event.severity, event.edge.value, event.track_id, identity,
                             event.message, str(snapshot) if snapshot else None, latency_ms)
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(record)) + "\n")
            self.records.append(record)
        log.info("EVENT [%s] %s on %s: %s (%s)", event.severity, event.rule_id, event.camera, event.message,
                 identity or "-")
        return record

    def _snapshot(self, event: Event, event_id: str, frame: np.ndarray, box: tuple | None) -> Path:
        day = self.folder / event.time.strftime("%Y-%m-%d")
        day.mkdir(exist_ok=True)
        path = day / f"{event.time:%H%M%S}_{event.camera}_{event.rule_id}_{event_id}.jpg"
        view = frame.copy()  # never draw on the reader's shared frame
        colour = SEVERITY_COLOUR.get(event.severity, (255, 255, 255))
        if box is not None:
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(view, (x1, y1), (x2, y2), colour, 3)
        cv2.rectangle(view, (0, 0), (view.shape[1], 36), (0, 0, 0), -1)
        cv2.putText(view, f"{event.time:%Y-%m-%d %H:%M:%S}  {event.camera}  {event.severity.upper()}  {event.message}",
                    (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
        cv2.imwrite(str(path), view, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return path


def default_event_dir() -> Path:
    from homeguard.config import data_dir
    return data_dir() / "events"


def now_local() -> datetime:
    return datetime.now()
