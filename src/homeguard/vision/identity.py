"""Identity fusion: who is on each track, from face (door camera) and body appearance (any camera).

The idea, in the order things happen during a day:
1. Someone walks up to the door. The door camera's track gets face matches (vision/face.py).
   After `min_face_votes` agreeing matches the track is KNOWN, source "face".
2. While that track is visible, its body embeddings (vision/reid.py) go into a same-day gallery
   under that name. Today's clothes are now part of "what this person looks like today".
3. Later a track appears on another camera with no usable face. We average its body embeddings and
   compare them with each person's same-day template. If the best score passes `body_threshold`
   and beats the next person by `body_margin`, the track is PROBABLE, source "body".
4. At `day_rollover_hour` the galleries are cleared: tomorrow's clothes are different.

Everything that is not a confident answer is said explicitly:
- PENDING: not enough evidence yet (too few faces or crops).
- UNKNOWN: evidence says "nobody we know", e.g. clear faces that match no enrolled person, or no
  body template close enough.
- AMBIGUOUS: the body looks like a known person, but not clearly more than another one, or a
  presence source says that person is not home.
- CONFLICT: the evidence disagrees: the face says two different names, or the same name is on two
  cameras that cannot see the same spot at the same time.
Downstream rules treat only KNOWN and PROBABLE as "a known person".

Body evidence never overrides face evidence: a face is far more distinctive (LFW TAR 0.9987 at
FAR 1e-5) than clothes (Market-1501 TAR 0.38 at FAR 1e-3).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, fields
from datetime import date, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Protocol

import numpy as np

from homeguard.config import CONFIG_DIR, ConfigError, load_yaml

log = logging.getLogger(__name__)


# ---- config -------------------------------------------------------------------------

@dataclass(frozen=True)
class IdentityConfig:
    min_face_votes: int = 2
    min_unknown_face_votes: int = 3
    body_threshold: float = 0.80
    body_margin: float = 0.05
    min_body_crops: int = 3
    max_gallery_crops: int = 200
    overlapping_cameras: tuple[frozenset[str], ...] = ()
    simultaneous_s: float = 2.0
    day_rollover_hour: int = 4


def load_identity_config(path: Path | None = None, **overrides: object) -> IdentityConfig:
    data = load_yaml(path or CONFIG_DIR / "identity.yaml")
    data.update({k: v for k, v in overrides.items() if v is not None})
    unknown = set(data) - {f.name for f in fields(IdentityConfig)}
    if unknown:
        raise ConfigError(f"unknown identity settings: {sorted(unknown)}")
    data["overlapping_cameras"] = tuple(frozenset(pair) for pair in data.get("overlapping_cameras") or ())
    return IdentityConfig(**data)


# ---- presence hook --------------------------------------------------------------------

class PresenceSource(Protocol):
    """Who is home right now, from another sensor (e.g. phones on the home Wi-Fi, later).

    Return None when there is no information; then presence is simply ignored."""

    def who_is_home(self, now: datetime) -> set[str] | None: ...


class NoPresence:
    def who_is_home(self, now: datetime) -> set[str] | None:
        return None


# ---- state ------------------------------------------------------------------------------

class Status(str, Enum):
    PENDING = "pending"
    KNOWN = "known"          # named by face
    PROBABLE = "probable"    # named by body appearance (same day)
    UNKNOWN = "unknown"
    AMBIGUOUS = "ambiguous"
    CONFLICT = "conflict"


@dataclass
class Identity:
    status: Status = Status.PENDING
    name: str | None = None
    source: str | None = None    # "face" or "body"
    score: float = 0.0           # face: mean match score; body: cosine to the template
    note: str = ""               # why, in a few words (for logs and the alert text)
    face_time: datetime | None = None  # last face match on this track (only for source "face")

    @property
    def is_known_person(self) -> bool:
        return self.status in (Status.KNOWN, Status.PROBABLE)


@dataclass
class TrackState:
    camera: str
    track_id: int
    last_seen: datetime
    face_votes: dict[str, list[float]] = field(default_factory=dict)  # name -> match scores
    unknown_faces: int = 0
    last_face_match: datetime | None = None
    bodies: list[np.ndarray] = field(default_factory=list)
    identity: Identity = field(default_factory=Identity)


TrackKey = tuple[str, int]  # (camera id, tracker id)


class DayGallery:
    """Body embeddings of people confirmed by face today. Cleared every day."""

    def __init__(self, day: date, max_crops: int) -> None:
        self.day = day
        self.max_crops = max_crops
        self.crops: dict[str, list[np.ndarray]] = {}

    def add(self, name: str, embeddings: list[np.ndarray]) -> None:
        crops = self.crops.setdefault(name, [])
        crops.extend(embeddings)
        del crops[:-self.max_crops]  # keep the newest: the latest look is the most relevant

    def templates(self) -> dict[str, np.ndarray]:
        out = {}
        for name, crops in self.crops.items():
            mean = np.mean(crops, axis=0)
            out[name] = mean / np.linalg.norm(mean)
        return out


def mean_unit(embeddings: list[np.ndarray]) -> np.ndarray:
    """Average of a track's crops, renormalised: averaging cancels pose and blur of single crops."""
    mean = np.mean(embeddings, axis=0)
    return mean / np.linalg.norm(mean)


# ---- the resolver ---------------------------------------------------------------------

class IdentityResolver:
    def __init__(self, cfg: IdentityConfig, presence: PresenceSource | None = None) -> None:
        self.cfg = cfg
        self.presence = presence or NoPresence()
        self.tracks: dict[TrackKey, TrackState] = {}
        self.gallery: DayGallery | None = None

    # -- day handling --

    def day_of(self, now: datetime) -> date:
        """The "day" a moment belongs to: before the rollover hour it is still yesterday."""
        return (now - timedelta(hours=self.cfg.day_rollover_hour)).date()

    def _gallery_for(self, now: datetime) -> DayGallery:
        day = self.day_of(now)
        if self.gallery is None or self.gallery.day != day:
            if self.gallery is not None:
                log.info("new day %s: clearing body gallery of %d people", day, len(self.gallery.crops))
                # Names that came only from yesterday's clothes are no longer trusted.
                for track in self.tracks.values():
                    if track.identity.source == "body":
                        track.identity = Identity(note="day rolled over")
            self.gallery = DayGallery(day, self.cfg.max_gallery_crops)
        return self.gallery

    def _track(self, camera: str, track_id: int, now: datetime) -> TrackState:
        key = (camera, track_id)
        if key not in self.tracks:
            self.tracks[key] = TrackState(camera, track_id, now)
        track = self.tracks[key]
        track.last_seen = now
        return track

    # -- evidence in --

    def observe_face(self, camera: str, track_id: int, name: str | None, score: float, now: datetime) -> Identity:
        """A face on this track passed the quality gate. `name` is the gallery match or None (unknown face)."""
        gallery = self._gallery_for(now)
        track = self._track(camera, track_id, now)
        if name is None:
            track.unknown_faces += 1
        else:
            track.face_votes.setdefault(name, []).append(score)
            track.last_face_match = now
        self._decide_face(track)
        if track.identity.status == Status.KNOWN:
            gallery.add(track.identity.name, track.bodies)  # back-fill crops seen before the name was known
        return track.identity

    def observe_body(self, camera: str, track_id: int, embedding: np.ndarray, now: datetime) -> Identity:
        """One OSNet embedding (unit length) of this track's person crop."""
        gallery = self._gallery_for(now)
        track = self._track(camera, track_id, now)
        track.bodies.append(np.asarray(embedding, np.float32))
        if track.identity.status == Status.KNOWN:
            gallery.add(track.identity.name, [track.bodies[-1]])
        return track.identity

    def add_known_body(self, name: str, embeddings: list[np.ndarray], now: datetime) -> None:
        """Add body samples of a person named outside the face step (e.g. a guest the owner just
        approved in Telegram) to today's gallery. They expire with the day like all body samples."""
        self._gallery_for(now).add(name, [np.asarray(e, np.float32) for e in embeddings])

    def end_track(self, camera: str, track_id: int) -> None:
        self.tracks.pop((camera, track_id), None)

    # -- decisions --

    def _decide_face(self, track: TrackState) -> None:
        confident = {n: s for n, s in track.face_votes.items() if len(s) >= self.cfg.min_face_votes}
        if len(confident) > 1:
            track.identity = Identity(Status.CONFLICT, note=f"face matched {sorted(confident)}")
        elif len(confident) == 1:
            name, scores = next(iter(confident.items()))
            track.identity = Identity(Status.KNOWN, name, "face", float(np.mean(scores)),
                                      f"{len(scores)} face matches", track.last_face_match)
        elif not track.face_votes and track.unknown_faces >= self.cfg.min_unknown_face_votes:
            track.identity = Identity(Status.UNKNOWN, source="face",
                                      note=f"{track.unknown_faces} clear faces, no match")

    def resolve(self, camera: str, track_id: int, now: datetime) -> Identity:
        """Current identity of a track. Face results stand; otherwise try the same-day body gallery."""
        gallery = self._gallery_for(now)
        track = self._track(camera, track_id, now)
        if track.identity.source == "face" or track.identity.status == Status.CONFLICT:
            return track.identity
        if len(track.bodies) < self.cfg.min_body_crops:
            track.identity = Identity(Status.PENDING, note=f"{len(track.bodies)} crops so far")
            return track.identity
        templates = gallery.templates()
        if not templates:
            track.identity = Identity(Status.UNKNOWN, source="body", note="nobody confirmed by face today")
            return track.identity

        query = mean_unit(track.bodies)
        names = list(templates)
        scores = np.array([float(templates[n] @ query) for n in names])
        order = np.argsort(-scores)
        best, best_score = names[order[0]], float(scores[order[0]])
        second = float(scores[order[1]]) if len(names) > 1 else -1.0

        if best_score < self.cfg.body_threshold:
            identity = Identity(Status.UNKNOWN, source="body", score=best_score,
                                note=f"closest {best} {best_score:.2f} < {self.cfg.body_threshold}")
        elif best_score - second < self.cfg.body_margin:
            identity = Identity(Status.AMBIGUOUS, best, "body", best_score,
                                f"{best} {best_score:.2f} vs {names[order[1]]} {second:.2f}")
        else:
            identity = Identity(Status.PROBABLE, best, "body", best_score, f"body {best_score:.2f}")
            home = self.presence.who_is_home(now)
            if home is not None and best not in home:
                identity = Identity(Status.AMBIGUOUS, best, "body", best_score, f"{best} not home per presence")
            else:
                identity = self._check_elsewhere(track, identity, now)
        track.identity = identity
        return identity

    def _check_elsewhere(self, track: TrackState, identity: Identity, now: datetime) -> Identity:
        """The same person cannot be on two non-overlapping cameras at the same moment."""
        for other in self.tracks.values():
            if other is track or other.identity.name != identity.name or not other.identity.is_known_person:
                continue
            if (now - other.last_seen).total_seconds() > self.cfg.simultaneous_s:
                continue
            if other.camera == track.camera or frozenset((other.camera, track.camera)) in self.cfg.overlapping_cameras:
                continue
            # The other track wins if it is face-confirmed or a stronger body match.
            if other.identity.source == "face" or other.identity.score >= identity.score:
                return Identity(Status.CONFLICT, identity.name, "body", identity.score,
                                f"{identity.name} is on {other.camera} now")
            other.identity = Identity(Status.CONFLICT, other.identity.name, "body", other.identity.score,
                                      f"{identity.name} matched better on {track.camera}")
        return identity
