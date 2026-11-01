"""What happens after the rules fire: store, record a clip, keep samples, tell the owner.

Pipeline (vision + rules) -> EventRecords -> EventHub:
  1. database row for every event (with snapshot and clip paths);
  2. a clip: the camera's last few seconds from the ring buffer + a few seconds after;
  3. for an unknown person: their face/body embeddings from this track, stored ENCRYPTED as "pending",
     so the owner can still say "allow as guest" (deleted after 2 days otherwise);
  4. a Telegram alert (snapshot now, clip when it is encoded);
  5. housekeeping every hour: retention of media, expired guests, old pending samples.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta

import numpy as np

from homeguard.bot.alerts import AlertBot, is_unknown_person
from homeguard.events.sink import EventRecord
from homeguard.storage.clips import ClipRecorder
from homeguard.storage.config import StorageConfig
from homeguard.storage.db import Database
from homeguard.storage.retention import apply_retention

log = logging.getLogger(__name__)

MAX_PENDING_BODY = 10  # newest body samples kept from an unknown person's track


class EventHub:
    def __init__(self, pipeline, db: Database, clips: ClipRecorder, storage: StorageConfig,
                 bot: AlertBot | None = None) -> None:
        self.pipeline = pipeline
        self.db = db
        self.clips = clips
        self.storage = storage
        self.bot = bot
        self.last_housekeeping: datetime | None = None
        self.last_visit_write: dict[tuple[str, int], datetime] = {}
        self.summary_sent_for: str | None = None

    def on_crossings(self, crossings) -> None:
        self.db.add_crossings(crossings)

    def maybe_send_summary(self, now: datetime) -> bool:
        """Send today's summary once, at the configured time (pipeline.yaml daily_summary_at)."""
        at = getattr(getattr(self.pipeline, "cfg", None), "daily_summary_at", None)
        today = now.strftime("%Y-%m-%d")
        if self.bot is None or not at or self.summary_sent_for == today or now.strftime("%H:%M") < at:
            return False
        start = datetime(now.year, now.month, now.day)
        self.bot.daily_summary(today, self.db.line_totals(today), self.db.event_counts(start, start + timedelta(days=1)))
        self.summary_sent_for = today
        return True

    def on_frame(self, camera: str, frame: np.ndarray, t: float, now: datetime | None = None) -> None:
        self.clips.push(camera, frame, t)
        if now is not None:
            self.record_visits(camera, now)

    def record_visits(self, camera: str, now: datetime, every: timedelta = timedelta(seconds=10)) -> None:
        """Known people's presence per camera ("who came today"), written at most every 10 s per track."""
        people = None
        for (cam, tid), track in self.pipeline.identity.tracks.items():
            if cam != camera or not track.identity.is_known_person:
                continue
            last = self.last_visit_write.get((cam, tid))
            if last is not None and now - last < every:
                continue
            if people is None:
                people = {name: pid for pid, name in self.db.active_people(now).items()}
            person_id = people.get(track.identity.name)
            if person_id is not None:
                self.db.record_visit(person_id, camera, tid, now)
                self.last_visit_write[(cam, tid)] = now

    def on_records(self, camera: str, records: list[EventRecord], now: datetime, t: float) -> None:
        for r in records:
            job = None
            if r.edge == "fired":
                job = self.clips.start(camera, r.id, t, now.strftime("%Y-%m-%d"))
            self.db.add_event(r, clip=str(job.path) if job else None)
            if is_unknown_person(r) and r.track_id is not None:
                self._store_pending(camera, r, now)
            if self.bot is not None and r.edge == "fired":
                try:
                    self.bot.alert(r)
                except Exception:
                    log.exception("telegram alert failed for %s (event is still in the database)", r.id)
                if job is not None:
                    threading.Thread(target=self._send_clip_when_done, args=(r.id, job), daemon=True,
                                     name="clip-send").start()

    def _send_clip_when_done(self, event_id: str, job) -> None:
        if job.done.wait(self.storage.clips.post_s + 60):
            try:
                self.bot.send_clip(event_id, job.path)
            except Exception:
                log.exception("sending clip %s failed", job.path)

    def _store_pending(self, camera: str, r: EventRecord, now: datetime) -> None:
        if self.db.cipher is None:
            return  # no key: never store biometric vectors
        track = self.pipeline.identity.tracks.get((camera, r.track_id))
        bodies = track.bodies[-MAX_PENDING_BODY:] if track is not None else []
        faces = self.pipeline.face_samples.get((camera, r.track_id), [])
        if bodies:
            self.db.add_embeddings(bodies, "body", now, event_id=r.id)
        if faces:
            self.db.add_embeddings(faces, "face", now, event_id=r.id)

    def refresh_galleries(self, name: str, now: datetime) -> None:
        """After a guest is approved: their faces into the live face gallery, their body samples into
        today's ReID gallery."""
        faces = self.db.gallery("face", now).get(name)
        if faces and getattr(self.pipeline, "gallery", None) is not None:
            self.pipeline.gallery.add(name, np.stack(faces))
        bodies = self.db.gallery("body", now).get(name)
        if bodies:
            self.pipeline.identity.add_known_body(name, bodies, now)
        log.info("galleries refreshed for %s (%d face, %d body samples)", name, len(faces or []), len(bodies or []))

    def load_face_gallery(self, now: datetime) -> int:
        """Add family + active guests' faces from the database to the live gallery (at start-up)."""
        if self.db.cipher is None or getattr(self.pipeline, "gallery", None) is None:
            return 0
        people = self.db.gallery("face", now)
        for name, faces in people.items():
            self.pipeline.gallery.add(name, np.stack(faces))
        return len(people)

    def housekeeping(self, now: datetime, every: timedelta = timedelta(hours=1)) -> None:
        self.maybe_send_summary(now)
        if self.last_housekeeping is not None and now - self.last_housekeeping < every:
            return
        self.last_housekeeping = now
        result = apply_retention(self.storage.media_dir, self.storage.retention)
        expired = self.db.remove_expired_guests(now)
        purged = self.db.delete_pending(older_than=now - timedelta(days=self.storage.retention.pending_embedding_days))
        if expired:
            # Expired guests' faces must also leave the live gallery (it was built from the database).
            for name in expired:
                if getattr(self.pipeline, "gallery", None) is not None:
                    self.pipeline.gallery.remove(name)
        log.info("housekeeping: media %d+%d files deleted; expired guests %s; %d pending samples purged",
                 result.deleted_old, result.deleted_for_space, expired or "none", purged)
