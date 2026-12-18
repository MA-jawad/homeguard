"""Rule engine: configs/zones.yaml + configs/rules.yaml -> events.

The engine is pure logic: it gets observations (tracks with class, box and identity; camera
health) with their time, and returns events. No camera, model or network inside, so every rule
can be unit-tested with made-up tracks and timestamps.

    engine = RuleEngine.from_config()
    events = engine.on_tracks("replay", now, frame_w, frame_h, tracks)
    events += engine.on_camera_health("replay", now, frame_age_s=reader.frame_age(), frame=frame)

Each rule keeps one Trigger (debounce / grace / cooldown) per (rule, camera, object), so two
people in the same zone are two alerts, and one person flickering is one.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, time
from pathlib import Path

import numpy as np

from homeguard.config import CONFIG_DIR, ConfigError, load_yaml
from homeguard.events.geometry import LineSideTracker, Point, anchor, inside_vehicle, point_in_polygon, unit_point
from homeguard.events.tamper import TamperConfig, TamperMonitor
from homeguard.events.trigger import Edge, Trigger

log = logging.getLogger(__name__)

FORGET_S = 600.0
ENCLOSING_VEHICLES = ("car", "truck", "bus")   # vehicles a person can sit INSIDE (not a bicycle or motorcycle)
RULE_TYPES = {"zone_intrusion", "line_crossing", "loitering", "object_moved",
              "camera_offline", "camera_covered", "camera_moved", "action", "vandalism"}
ACTIONS = {"fight", "crouch", "climb", "fall", "run"}
VIEWS = ("eye_level", "looking_down", "unknown")   # zones.yaml `view:` per camera


# ---- inputs and outputs ------------------------------------------------------------------

@dataclass(frozen=True)
class TrackObs:
    """One tracked object in one frame, as the vision pipeline reports it."""
    track_id: int
    class_name: str
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    known: bool = False                      # identity is KNOWN or PROBABLE (Phase 5)
    name: str | None = None
    known_by: str | None = None              # "face" or "body"
    face_age_s: float | None = None          # seconds since this track's last face match

    def trusted(self, severity: str, fresh_face_s: float) -> bool:
        """May this person's identity silence an alert of this severity?

        LOW: any known identity (face, or same-day body ReID) is enough.
        HIGH: only a FRESH face match on this very track. Body ReID gives a stranger a family name
        in ~1-2 % of tracks (Market-1501 simulation, docs/metrics.md), which is fine for a
        nuisance alert but not for a break-in."""
        if not self.known:
            return False
        if severity == "low":
            return True
        return self.known_by == "face" and self.face_age_s is not None and self.face_age_s <= fresh_face_s


@dataclass(frozen=True)
class Event:
    rule_id: str
    type: str
    camera: str
    time: datetime
    edge: Edge                  # FIRED = new alert; CLEARED = the condition ended (e.g. camera back)
    track_id: int | None = None
    message: str = ""
    severity: str = "low"


# ---- config -------------------------------------------------------------------------------

@dataclass(frozen=True)
class Line:
    a: Point
    b: Point
    in_side: str  # "left" or "right" of a -> b


@dataclass(frozen=True)
class CameraGeometry:
    zones: dict[str, list[Point]] = field(default_factory=dict)
    lines: dict[str, Line] = field(default_factory=dict)
    # How the camera looks at people (zones.yaml `view:`): eye_level | looking_down | unknown. Only the owner knows,
    # so it is never guessed. The fall rule alerts the phone only on eye_level cameras (docs/decisions.md 2026-12-19).
    view: str = "unknown"


@dataclass(frozen=True)
class Rule:
    id: str
    type: str
    camera: str = "*"
    zone: str | None = None
    line: str | None = None
    direction: str = "any"
    classes: tuple[str, ...] = ()
    when: str = "always"
    severity: str = "low"        # low | high: who may silence it (see TrackObs.trusted)
    ignore_known: bool = False
    debounce_s: float = 0.0
    grace_s: float = 0.0
    cooldown_s: float = 0.0
    min_move: float = 0.08
    settle_s: float = 30.0
    gone_s: float = 5.0
    known_person_window_s: float = 60.0
    max_frame_age_s: float = 10.0
    action: str | None = None         # action rules: fight | crouch | climb | fall | run
    min_score: float = 0.0            # action rules: minimum score (fight probability, run speed, ...)
    min_interaction_s: float = 2.0    # object_moved: a stranger must have touched the object this long
    review: bool = False              # action rules: first emit a "review" event (stored, listed, no instant alert)
    # ... except on cameras whose view (zones.yaml) is listed here: there the event keeps the rule's severity. Fall:
    # [eye_level], the only view its model was trained on (on cameras looking down it fired 38.5 times an hour).
    instant_views: tuple[str, ...] = ()
    # No demonstrated recall on real video (docs/evidence_map.md): every event goes to the dashboard's review list,
    # never to the phone, whatever its severity. Climbing, bike theft and vandalism ship like this (2026-12-09).
    experimental: bool = False
    escalate_after_s: float = 5.0     # ... and a HIGH alert only if it lasts this long
    escalate_zones: tuple[str, ...] = ()  # ... with one of the people in one of these zones
    protected_classes: tuple[str, ...] = ("car", "motorcycle", "bicycle")  # vandalism: parked vehicles
    # Fall: no alert while the person lies ON a bed or couch the detector found (auto), or in these drawn zones.
    furniture: str = "off"            # off | auto (off by default: docs/metrics.md "Furniture zones")
    exclude_zones: tuple[str, ...] = ()
    # Against flicker (chosen after the MOT17 replay test, docs/metrics.md):
    line_margin: float = 0.02    # a track's side of a line counts only when it is this far from the line
    dedupe_s: float = 10.0       # zones/loitering: do not fire again at (nearly) the same place this soon,
    dedupe_dist: float = 0.05    # even for a new track id (the tracker lost and restarted one person)

    def applies_to(self, camera: str) -> bool:
        return self.camera in ("*", camera)


def _hhmm(text: str) -> time:
    hours, minutes = map(int, str(text).split(":"))
    return time(hours, minutes)


def in_window(t: time, start: time, end: time) -> bool:
    """Is t in [start, end)? Handles windows that wrap past midnight, like 22:00-06:00."""
    if start <= end:
        return start <= t < end
    return t >= start or t < end


def load_rules(rules_path: Path | None = None, zones_path: Path | None = None
               ) -> tuple[list[Rule], dict[str, CameraGeometry], tuple[time, time], TamperConfig, float]:
    rules_cfg = load_yaml(rules_path or CONFIG_DIR / "rules.yaml")
    zones_cfg = load_yaml(zones_path or CONFIG_DIR / "zones.yaml")

    geometry: dict[str, CameraGeometry] = {}
    for cam, g in (zones_cfg.get("cameras") or {}).items():
        lines = {}
        for name, ln in (g.get("lines") or {}).items():
            if ln.get("in_side") not in ("left", "right"):
                raise ConfigError(f"line {cam}/{name}: in_side must be left or right")
            lines[name] = Line(tuple(ln["a"]), tuple(ln["b"]), ln["in_side"])
        zones = {name: [tuple(p) for p in poly] for name, poly in (g.get("zones") or {}).items()}
        for name, poly in zones.items():
            if len(poly) < 3:
                raise ConfigError(f"zone {cam}/{name} needs at least 3 points")
        view = g.get("view") or "unknown"
        if view not in VIEWS:
            raise ConfigError(f"camera {cam}: view must be one of {', '.join(VIEWS)}")
        geometry[cam] = CameraGeometry(zones, lines, view)

    rules = []
    for raw in rules_cfg.get("rules") or []:
        raw = dict(raw)
        raw["classes"] = tuple(raw.get("classes") or ())
        if "escalate_zones" in raw:
            raw["escalate_zones"] = tuple(raw["escalate_zones"] or ())
        if isinstance(raw.get("furniture"), bool):  # YAML reads a bare off / on as false / true
            raw["furniture"] = "auto" if raw["furniture"] else "off"
        if "exclude_zones" in raw:
            raw["exclude_zones"] = tuple(raw["exclude_zones"] or ())
        if "instant_views" in raw:
            raw["instant_views"] = tuple(raw["instant_views"] or ())
        if "protected_classes" in raw:
            raw["protected_classes"] = tuple(raw["protected_classes"] or ())
        try:
            rule = Rule(**raw)
        except TypeError as e:
            raise ConfigError(f"bad rule {raw.get('id')}: {e}") from e
        if rule.type not in RULE_TYPES:
            raise ConfigError(f"rule {rule.id}: unknown type {rule.type!r}")
        if rule.when not in ("always", "night", "day"):
            raise ConfigError(f"rule {rule.id}: when must be always, night or day")
        if rule.severity not in ("low", "high"):
            raise ConfigError(f"rule {rule.id}: severity must be low or high")
        if rule.review and rule.type != "action":
            raise ConfigError(f"rule {rule.id}: review is only for action rules")
        if rule.instant_views and not rule.review:
            raise ConfigError(f"rule {rule.id}: instant_views only makes sense with review: true")
        if any(v not in VIEWS for v in rule.instant_views):
            raise ConfigError(f"rule {rule.id}: instant_views must be among {', '.join(VIEWS)}")
        if rule.type == "action" and rule.action not in ACTIONS:
            raise ConfigError(f"rule {rule.id}: action must be one of {sorted(ACTIONS)}")
        if rule.furniture not in ("auto", "off"):
            raise ConfigError(f"rule {rule.id}: furniture must be auto or off")
        if rule.type.startswith("camera_") and rule.severity != "high":
            raise ConfigError(f"rule {rule.id}: tamper/offline rules are always high severity")
        if rule.type.startswith("camera_") and rule.experimental:
            raise ConfigError(f"rule {rule.id}: tamper/offline rules cannot be experimental")
        cams = list(geometry) if rule.camera == "*" else [rule.camera]
        for cam in cams:
            g = geometry.get(cam, CameraGeometry())
            if rule.zone and rule.zone not in g.zones and rule.camera != "*":
                raise ConfigError(f"rule {rule.id}: camera {cam} has no zone {rule.zone!r}")
            if rule.line and rule.line not in g.lines and rule.camera != "*":
                raise ConfigError(f"rule {rule.id}: camera {cam} has no line {rule.line!r}")
            for z in rule.exclude_zones:
                if z not in g.zones and rule.camera != "*":
                    raise ConfigError(f"rule {rule.id}: camera {cam} has no zone {z!r} to exclude")
        rules.append(rule)
    if len({r.id for r in rules}) != len(rules):
        raise ConfigError("rule ids must be unique")

    night = rules_cfg.get("night") or {"start": "22:00", "end": "06:00"}
    tamper = TamperConfig(**(rules_cfg.get("tamper") or {}))
    fresh_face_s = float(rules_cfg.get("fresh_face_s", 120.0))
    return rules, geometry, (_hhmm(night["start"]), _hhmm(night["end"])), tamper, fresh_face_s


# ---- per-object memory --------------------------------------------------------------------

@dataclass
class TrackMemory:
    class_name: str
    last_anchor: Point
    last_seen: float
    known: bool = False
    # For parked objects (object_moved): where it settled and since when it has been still.
    still_since: float = 0.0
    still_at: Point | None = None
    parked_at: Point | None = None
    last_box: tuple | None = None   # pixels, where it was last seen
    unseen_clear_s: float = 0.0     # time unseen while nobody stood in front of that spot


# ---- the engine -----------------------------------------------------------------------------

class RuleEngine:
    def __init__(self, rules: list[Rule], geometry: dict[str, CameraGeometry],
                 night: tuple[time, time], tamper: TamperConfig, fresh_face_s: float = 120.0) -> None:
        self.rules = rules
        self.fresh_face_s = fresh_face_s
        self.geometry = geometry
        self.night = night
        self.tamper_cfg = tamper
        self.triggers: dict[tuple[str, str, object], Trigger] = {}
        self.tracks: dict[tuple[str, int], TrackMemory] = {}
        # camera -> {severity -> time a person trusted at that severity was last seen}
        self.last_known_seen: dict[str, dict[str, float]] = {}
        self.last_unknown_near: dict[tuple[str, int], float] = {}  # (camera, parked object id) -> time
        self.tamper: dict[str, TamperMonitor] = {}
        self.interaction_s: dict[tuple[str, int], float] = {}  # (camera, parked object) -> seconds a stranger touched it
        self.last_frame_ts: dict[str, float] = {}
        self.line_trackers: dict[tuple[str, str], LineSideTracker] = {}  # (camera, rule) -> crossing detector
        self.recent_fires: dict[tuple[str, str], list[tuple[float, Point]]] = {}  # (rule, camera) -> (time, anchor)

    @classmethod
    def from_config(cls, rules_path: Path | None = None, zones_path: Path | None = None) -> RuleEngine:
        return cls(*load_rules(rules_path, zones_path))

    # -- helpers --

    def _trigger(self, rule: Rule, camera: str, key: object) -> Trigger:
        k = (rule.id, camera, key)
        if k not in self.triggers:
            self.triggers[k] = Trigger(rule.debounce_s, rule.cooldown_s, rule.grace_s)
        return self.triggers[k]

    def _active(self, rule: Rule, now: datetime) -> bool:
        if rule.when == "always":
            return True
        is_night = in_window(now.time(), *self.night)
        return is_night if rule.when == "night" else not is_night

    def _event(self, rule: Rule, camera: str, now: datetime, edge: Edge, track_id=None, message="") -> Event:
        log.info("event %s %s on %s track %s: %s", rule.id, edge.value, camera, track_id, message)
        if rule.experimental:  # unproven rule: listed for the owner to look at, never an instant alert
            return Event(rule.id, rule.type, camera, now, edge, track_id, "experimental: " + message, "review")
        return Event(rule.id, rule.type, camera, now, edge, track_id, message, rule.severity)

    def _duplicate(self, rule: Rule, camera: str, ts: float, where: Point) -> bool:
        """Did this rule fire on this camera within dedupe_s, within dedupe_dist of here?
        The attempt is remembered either way, so a chain of fragments of one person stays one event."""
        fires = self.recent_fires.setdefault((rule.id, camera), [])
        fires[:] = [(t, p) for t, p in fires if ts - t <= rule.dedupe_s]
        dup = any(np.hypot(where[0] - p[0], where[1] - p[1]) <= rule.dedupe_dist for _, p in fires)
        fires.append((ts, where))
        return dup

    def _relevant(self, rule: Rule, t: TrackObs) -> bool:
        if rule.classes and t.class_name not in rule.classes:
            return False
        return not (rule.ignore_known and t.trusted(rule.severity, self.fresh_face_s))

    # -- tracks --

    def on_tracks(self, camera: str, now: datetime, width: int, height: int,
                  tracks: Iterable[TrackObs]) -> list[Event]:
        ts = now.timestamp()
        tracks = list(tracks)
        geo = self.geometry.get(camera, CameraGeometry())
        events: list[Event] = []
        anchors = {t.track_id: anchor(t.box, width, height) for t in tracks}
        seen = self.last_known_seen.setdefault(camera, {})
        for severity in ("low", "high"):
            if any(t.class_name == "person" and t.trusted(severity, self.fresh_face_s) for t in tracks):
                seen[severity] = ts

        for rule in self.rules:
            if not rule.applies_to(camera) or rule.type.startswith("camera_") or rule.type in ("action", "vandalism"):
                continue
            active = self._active(rule, now)
            if rule.type in ("zone_intrusion", "loitering"):
                polygon = geo.zones.get(rule.zone)
                if polygon is None:
                    continue
                for t in tracks:
                    inside = active and self._relevant(rule, t) and point_in_polygon(anchors[t.track_id], polygon)
                    edge = self._trigger(rule, camera, t.track_id).update(inside, ts)
                    if edge == Edge.FIRED and not self._duplicate(rule, camera, ts, anchors[t.track_id]):
                        what = "in" if rule.type == "zone_intrusion" else f"in for {rule.debounce_s:.0f} s at"
                        events.append(self._event(rule, camera, now, edge, t.track_id,
                                                  f"{t.class_name} #{t.track_id} {what} {rule.zone}"))
                self._expire_missing(rule, camera, {t.track_id for t in tracks}, ts)
            elif rule.type == "line_crossing":
                line = geo.lines.get(rule.line)
                if line is None:
                    continue
                tracker = self.line_trackers.setdefault(
                    (camera, rule.id), LineSideTracker(line.a, line.b, rule.line_margin))  # per rule: two rules may share a line
                for t in tracks:
                    p = anchors[t.track_id]
                    direction = tracker.update(t.track_id, p)
                    if direction == 0 or not active or not self._relevant(rule, t):
                        continue
                    went_in = (direction > 0) == (line.in_side == "left")  # +1 = moved to the left side
                    if rule.direction == "any" or (rule.direction == "in") == went_in:
                        # A crossing is an instant: fire if the cooldown allows, then reset.
                        trig = self._trigger(rule, camera, t.track_id)
                        # No dedupe here: two people crossing at the same doorway seconds apart is normal.
                        if trig.update(True, ts) == Edge.FIRED:
                            events.append(self._event(rule, camera, now, Edge.FIRED, t.track_id,
                                                      f"{t.class_name} #{t.track_id} crossed {rule.line} "
                                                      f"{'in' if went_in else 'out'}"))
                        trig.update(False, ts + trig.grace_s + 1e-6)
            elif rule.type == "object_moved":
                events += self._object_moved(rule, camera, now, tracks, anchors)

        # Remember positions last, so line crossings compare with the previous frame.
        for t in tracks:
            mem = self.tracks.get((camera, t.track_id))
            if mem is None:
                self.tracks[(camera, t.track_id)] = TrackMemory(t.class_name, anchors[t.track_id], ts, t.known,
                                                                still_since=ts, still_at=anchors[t.track_id])
            else:
                mem.last_anchor, mem.last_seen, mem.known = anchors[t.track_id], ts, t.known
        self.last_frame_ts[camera] = ts
        # Forget tracks gone for 10 minutes (tracker ids are never reused), except parked objects.
        for key, mem in list(self.tracks.items()):
            if key[0] == camera and ts - mem.last_seen > FORGET_S and mem.parked_at is None:
                del self.tracks[key]
                for (cam, _), tracker in self.line_trackers.items():
                    if cam == camera:
                        tracker.forget(key[1])
        return events

    def _expire_missing(self, rule: Rule, camera: str, present: set[int], ts: float) -> None:
        """Tracks that vanished count as "condition false", so their triggers can clear."""
        for (rid, cam, key), trig in list(self.triggers.items()):
            if rid == rule.id and cam == camera and key not in present:
                trig.update(False, ts)
                if trig.since is None and not trig.fired and (trig.last_fired is None or
                                                              ts - trig.last_fired >= rule.cooldown_s):
                    del self.triggers[(rid, cam, key)]  # keep memory small

    def _object_moved(self, rule: Rule, camera: str, now: datetime, tracks: list[TrackObs],
                      anchors: dict[int, Point]) -> list[Event]:
        """A parked bike/motorbike moves away (or disappears) with no known person around.

        Parked = its anchor stayed within min_move/2 for settle_s. Then:
        - moved: the anchor is now more than min_move from the parked spot;
        - gone: the parked object has not been seen for gone_s, and an unknown person was near it.
        Either way, no alert if a known person was on this camera in the last known_person_window_s
        (the owner taking their own bike)."""
        ts = now.timestamp()
        events = []
        last_trusted = self.last_known_seen.get(camera, {}).get(rule.severity, -np.inf)
        known_recently = ts - last_trusted <= rule.known_person_window_s
        # People near the bike who are NOT trusted at this rule's severity count as strangers.
        strangers = [t for t in tracks if t.class_name == "person" and not t.trusted(rule.severity, self.fresh_face_s)]
        people = [anchors[t.track_id] for t in strangers]
        dt = ts - self.last_frame_ts.get(camera, ts)
        seen = set()
        for t in tracks:
            if t.class_name not in rule.classes:
                continue
            seen.add(t.track_id)
            mem = self.tracks.get((camera, t.track_id))
            if mem is None:
                continue
            p = anchors[t.track_id]
            mem.last_box, mem.unseen_clear_s = t.box, 0.0
            if mem.still_at is None or _dist(p, mem.still_at) > rule.min_move / 2:
                mem.still_at, mem.still_since = p, ts  # moving: restart the "still" clock
            elif mem.parked_at is None and ts - mem.still_since >= rule.settle_s:
                mem.parked_at = mem.still_at
            if mem.parked_at is not None and any(_dist(q, mem.parked_at) < 0.15 for q in people):
                self.last_unknown_near[(camera, t.track_id)] = ts
            # Interaction: a stranger's box overlapping the parked object's box, summed over time.
            key = (camera, t.track_id)
            if mem.parked_at is not None and any(_overlap(s_.box, t.box) for s_ in strangers):
                self.interaction_s[key] = self.interaction_s.get(key, 0.0) + dt
            touched = self.interaction_s.get(key, 0.0) >= rule.min_interaction_s
            moved = mem.parked_at is not None and _dist(p, mem.parked_at) > rule.min_move
            if moved and touched and not known_recently:
                if self._trigger(rule, camera, t.track_id).update(True, ts) == Edge.FIRED:
                    events.append(self._event(rule, camera, now, Edge.FIRED, t.track_id,
                                              f"parked {t.class_name} #{t.track_id} moved, no known person"))
            if moved:
                mem.parked_at = None  # it is travelling now; a new parking spot is learnt later
                self.interaction_s.pop(key, None)
        # Parked objects that disappeared. Only time with the spot in plain view counts: a person standing in front
        # of a parked bike hides it from the detector, and 5 s of that read as "gone" (the false alert of the
        # 2026-11-06 held-out run, G638). A thief who takes it leaves the spot empty, and that is when it counts.
        all_people = [t.box for t in tracks if t.class_name == "person"]
        for (cam, tid), mem in list(self.tracks.items()):
            if cam != camera or tid in seen or mem.class_name not in rule.classes or mem.parked_at is None:
                continue
            # The tracker sometimes gives a parked bike a new id: the old id "disappears" while the bike has
            # not moved (a false theft alert on MEVA dev). A bike at the same spot means it is still there,
            # and the new id inherits the parked state, so it stays protected.
            twin = next((t for t in tracks if t.class_name in rule.classes and t.track_id != tid
                         and _dist(anchors[t.track_id], mem.parked_at) <= rule.min_move), None)
            if twin is not None:
                other = self.tracks.get((camera, twin.track_id))
                if other is None:
                    continue  # the new id is remembered at the end of this frame; hand over on the next one
                if other.parked_at is None:
                    other.parked_at = mem.parked_at
                mem.parked_at = None
                continue
            hidden = mem.last_box is not None and any(_overlap(b, mem.last_box) for b in all_people)
            if not hidden:
                mem.unseen_clear_s += dt
            if mem.unseen_clear_s < rule.gone_s:
                continue
            near = ts - self.last_unknown_near.get((camera, tid), -np.inf) <= rule.known_person_window_s
            touched = self.interaction_s.get((camera, tid), 0.0) >= rule.min_interaction_s
            if near and touched and not known_recently:
                if self._trigger(rule, camera, tid).update(True, ts) == Edge.FIRED:
                    events.append(self._event(rule, camera, now, Edge.FIRED, tid,
                                              f"parked {mem.class_name} #{tid} gone after an unknown person was near"))
            mem.parked_at = None  # judged once; do not repeat for a vanished track
        return events

    # -- actions (pose) --

    def on_actions(self, camera: str, now: datetime, width: int, height: int, actions,
                   tracks: list[TrackObs]) -> list[Event]:
        """Action observations (vision/actions.py ActionObs) -> events for `action` and `vandalism` rules.
        An action involving only people trusted at the rule's severity is ignored (with ignore_known)."""
        ts = now.timestamp()
        by_id = {t.track_id: t for t in tracks}
        geo = self.geometry.get(camera, CameraGeometry())
        # People sitting INSIDE a vehicle are left out of every skeleton rule: what shows of them through the glass
        # is a small box that moves with the car, which read as fast hands on a vehicle (events/geometry.py).
        cabins = [t.box for t in tracks if t.class_name in ENCLOSING_VEHICLES]
        actions = [a for a in actions
                   if not any(inside_vehicle(by_id[i].box, c) for i in a.track_ids if i in by_id for c in cabins)]
        events: list[Event] = []
        for rule in self.rules:
            if not rule.applies_to(camera) or rule.type not in ("action", "vandalism") or not self._active(rule, now):
                continue
            present = set()
            for a in actions:
                people = [by_id[i] for i in a.track_ids if i in by_id]
                if rule.ignore_known and people and all(p.trusted(rule.severity, self.fresh_face_s) for p in people):
                    continue
                if rule.type == "action":
                    if a.kind != rule.action or a.score < rule.min_score:
                        continue
                    if rule.zone:
                        polygon = geo.zones.get(rule.zone)
                        if polygon is None or not any(point_in_polygon(unit_point(x, y, width, height), polygon) for x, y in a.points):
                            continue
                    body = getattr(a, "body", None)  # only fall observations carry these two
                    if rule.furniture == "auto" and getattr(a, "on_furniture", False):
                        continue  # lying on a bed or sofa: resting, not a fall (docs/decisions.md)
                    if body is not None and any(z in geo.zones and point_in_polygon(
                            unit_point(*body, width, height), geo.zones[z]) for z in rule.exclude_zones):
                        continue
                    what = f"{rule.action} ({', '.join('#' + str(i) for i in a.track_ids)}, score {a.score:.2f})"
                else:  # vandalism: fast limb movement ON protected property (a zone or a parked vehicle)
                    if a.kind != "fast_limb" or a.score < rule.min_score:
                        continue
                    on_zone = rule.zone and geo.zones.get(rule.zone) and any(
                        point_in_polygon(unit_point(x, y, width, height), geo.zones[rule.zone]) for x, y in a.points)
                    vehicle = next((t for t in tracks if t.class_name in rule.protected_classes and
                                    any(t.box[0] <= x <= t.box[2] and t.box[1] <= y <= t.box[3] for x, y in a.points)),
                                   None)
                    if not on_zone and vehicle is None:
                        continue
                    target = f"{vehicle.class_name} #{vehicle.track_id}" if vehicle else rule.zone
                    what = f"fast hand movement by #{a.track_ids[0]} on {target}"
                review_here = rule.review and geo.view not in rule.instant_views
                key = a.track_ids
                present.add(key)
                if self._trigger(rule, camera, key).update(True, ts) == Edge.FIRED:
                    ev = self._event(rule, camera, now, Edge.FIRED, a.track_ids[0], what)
                    if review_here:  # weak detector (on this camera): list it for the owner to look at, don't wake them
                        ev = Event(ev.rule_id, ev.type, ev.camera, ev.time, ev.edge, ev.track_id,
                                   "for review: " + what, "review")
                    events.append(ev)
                if review_here and rule.escalate_zones:
                    # Escalate once: it has lasted escalate_after_s AND someone involved is in a home zone.
                    in_zone = any(point_in_polygon(anchor(by_id[i].box, width, height), geo.zones[z])
                                  for i in a.track_ids if i in by_id for z in rule.escalate_zones if z in geo.zones)
                    esc = self._trigger(rule, camera, ("escalate",) + key)
                    esc.debounce_s, esc.cooldown_s = rule.escalate_after_s, rule.cooldown_s
                    if esc.update(in_zone, ts) == Edge.FIRED:
                        events.append(self._event(rule, camera, now, Edge.FIRED, a.track_ids[0],
                                                  f"{what}, lasting {rule.escalate_after_s:.0f} s near "
                                                  f"{'/'.join(rule.escalate_zones)}"))
            escalating = {("escalate",) + k for k in present}
            for (rid, cam, key), trig in list(self.triggers.items()):
                if rid == rule.id and cam == camera and key not in present and key not in escalating:
                    trig.update(False, ts)
        return events

    # -- camera health --

    def on_camera_health(self, camera: str, now: datetime, frame_age_s: float | None,
                         frame: np.ndarray | None = None) -> list[Event]:
        """frame_age_s from CameraReader.frame_age() (None = no frame yet). frame: the newest frame,
        checked for covered/moved; pass None when there is no new frame."""
        ts = now.timestamp()
        events = []
        covered = moved = False
        if frame is not None:
            monitor = self.tamper.setdefault(camera, TamperMonitor(self.tamper_cfg))
            covered, moved, _ = monitor.check(frame, ts)
        for rule in self.rules:
            if not rule.applies_to(camera) or not rule.type.startswith("camera_"):
                continue
            if rule.type == "camera_offline":
                condition = frame_age_s is None or frame_age_s > rule.max_frame_age_s
                message = "no frames" if frame_age_s is None else f"newest frame {frame_age_s:.0f} s old"
            elif frame is None:
                continue  # no new image: covered/moved cannot change
            elif rule.type == "camera_covered":
                condition, message = covered, "view dark or featureless"
            else:
                condition, message = moved, "view no longer matches the reference"
            edge = self._trigger(rule, camera, None).update(condition, ts)
            if edge != Edge.NONE:
                events.append(self._event(rule, camera, now, edge, None,
                                          message if edge == Edge.FIRED else "back to normal"))
        return events


def _overlap(a, b) -> bool:
    """Do two xyxy boxes overlap at all?"""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _dist(p: Point, q: Point) -> float:
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))
