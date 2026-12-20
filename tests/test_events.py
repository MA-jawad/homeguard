"""Tests for the Phase 6 event engine: geometry, debounce/cooldown, every rule, tamper checks."""

from __future__ import annotations

from datetime import datetime, time, timedelta

import cv2
import numpy as np
import pytest

from homeguard.config import ConfigError
from homeguard.events.geometry import anchor, crossing, point_in_polygon
from homeguard.events.rules import (CameraGeometry, Line, Rule, RuleEngine, TrackObs, in_window,
                                    load_rules)
from homeguard.events.tamper import TamperConfig, TamperMonitor, analyse_frame, edge_overlap
from homeguard.events.trigger import Edge, Trigger

W, H = 1000, 1000  # frame size: a box's bottom centre (x/1000, y2/1000) is its anchor
NIGHT = (time(22, 0), time(6, 0))
DAY_T = datetime(2026, 11, 1, 14, 0, 0)
NIGHT_T = datetime(2026, 11, 1, 23, 0, 0)

GEO = {"cam": CameraGeometry(
    zones={"yard": [(0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)],
           "porch": [(0.6, 0.2), (0.9, 0.2), (0.9, 0.4), (0.6, 0.4)]},
    lines={"gate": Line((0.2, 0.8), (0.8, 0.8), "left")},  # a->b points right; left = up the image
)}


def engine(*rules: Rule) -> RuleEngine:
    return RuleEngine(list(rules), GEO, NIGHT, TamperConfig())


def at(x: float, y: float, tid: int = 1, cls: str = "person", known: bool = False) -> TrackObs:
    """A 40x100 px box whose bottom centre (anchor) is at normalised (x, y)."""
    return TrackObs(tid, cls, (x * W - 20, y * H - 100, x * W + 20, y * H), known)


def run(e: RuleEngine, start: datetime, frames: list[list[TrackObs]], step_s: float = 1.0):
    events = []
    for i, tracks in enumerate(frames):
        events += e.on_tracks("cam", start + timedelta(seconds=i * step_s), W, H, tracks)
    return events


# ---- geometry ------------------------------------------------------------------------------

def test_point_in_concave_polygon():
    u_shape = [(0, 0), (3, 0), (3, 3), (2, 3), (2, 1), (1, 1), (1, 3), (0, 3)]
    assert point_in_polygon((0.5, 2), u_shape)
    assert not point_in_polygon((1.5, 2), u_shape)  # inside the U's gap
    assert not point_in_polygon((5, 1), u_shape)


def test_crossing_direction_and_segment_ends():
    a, b = (0.2, 0.8), (0.8, 0.8)
    assert crossing(a, b, (0.5, 0.9), (0.5, 0.7)) == 1    # bottom -> top = right -> left of a->b
    assert crossing(a, b, (0.5, 0.7), (0.5, 0.9)) == -1
    assert crossing(a, b, (0.9, 0.9), (0.9, 0.7)) == 0    # beside the segment, not through it
    assert crossing(a, b, (0.5, 0.9), (0.5, 0.85)) == 0   # did not reach the line


def test_anchor_is_bottom_centre():
    assert anchor((100, 200, 300, 600), 1000, 1000) == (0.2, 0.6)


# ---- trigger -----------------------------------------------------------------------------------

def test_trigger_debounce_grace_cooldown():
    t = Trigger(debounce_s=2, cooldown_s=10, grace_s=1)
    assert t.update(True, 0) == Edge.NONE
    assert t.update(True, 1.5) == Edge.NONE
    assert t.update(True, 2.0) == Edge.FIRED
    assert t.update(True, 3.0) == Edge.NONE        # fires once per episode
    assert t.update(False, 3.5) == Edge.NONE       # within grace: still active
    assert t.update(False, 4.5) == Edge.CLEARED
    for s in (5, 6, 7, 8):                         # new episode inside the cooldown: silent
        assert t.update(True, s) == Edge.NONE
    assert t.update(True, 12.0) == Edge.FIRED      # cooldown over (10 s after 2.0)


def test_trigger_gap_longer_than_grace_restarts_debounce():
    t = Trigger(debounce_s=3, grace_s=1)
    t.update(True, 0)
    t.update(True, 2)
    t.update(False, 4)                             # 2 s gap > grace: reset
    assert t.update(True, 4.5) == Edge.NONE
    assert t.update(True, 7.4) == Edge.NONE
    assert t.update(True, 7.5) == Edge.FIRED


def test_night_window_wraps_midnight():
    assert in_window(time(23, 0), *NIGHT) and in_window(time(5, 59), *NIGHT)
    assert not in_window(time(6, 0), *NIGHT) and not in_window(time(14, 0), *NIGHT)
    assert in_window(time(9, 0), time(8, 0), time(17, 0))


# ---- zone intrusion -----------------------------------------------------------------------------

ZONE_RULE = Rule("night_yard", "zone_intrusion", "cam", zone="yard", classes=("person",), when="night",
                 ignore_known=True, debounce_s=1.0, cooldown_s=60)


def test_zone_intrusion_at_night_only():
    frames = [[at(0.5, 0.7)]] * 3
    assert run(engine(ZONE_RULE), DAY_T, frames) == []
    events = run(engine(ZONE_RULE), NIGHT_T, frames)
    assert [(e.rule_id, e.track_id, e.edge) for e in events] == [("night_yard", 1, Edge.FIRED)]


def test_zone_intrusion_ignores_known_people_and_other_classes():
    frames = [[at(0.5, 0.7, known=True), at(0.4, 0.7, tid=2, cls="car")]] * 3
    assert run(engine(ZONE_RULE), NIGHT_T, frames) == []


def test_zone_intrusion_outside_zone_and_per_track():
    frames = [[at(0.5, 0.3), at(0.5, 0.7, tid=2), at(0.6, 0.9, tid=3)]] * 3
    assert sorted(e.track_id for e in run(engine(ZONE_RULE), NIGHT_T, frames)) == [2, 3]


# ---- line crossing ----------------------------------------------------------------------------------

LINE_RULE = Rule("gate_in", "line_crossing", "cam", line="gate", direction="in", classes=("person",), cooldown_s=30)


def test_line_crossing_in_but_not_out():
    walk_in = [[at(0.5, y)] for y in (0.95, 0.85, 0.75, 0.65)]
    walk_out = [[at(0.5, y, tid=2)] for y in (0.65, 0.75, 0.85, 0.95)]
    events = run(engine(LINE_RULE), DAY_T, walk_in + walk_out)
    assert [(e.track_id, "in" in e.message) for e in events] == [(1, True)]


def test_line_crossing_cooldown_per_track():
    back_and_forth = [[at(0.5, y)] for y in (0.9, 0.7, 0.9, 0.7)]  # crosses in twice within 30 s
    assert len(run(engine(LINE_RULE), DAY_T, back_and_forth)) == 1
    assert len(run(engine(LINE_RULE), DAY_T, back_and_forth, step_s=20)) == 2  # 40 s apart


# ---- loitering -------------------------------------------------------------------------------------

LOITER = Rule("loiter", "loitering", "cam", zone="porch", classes=("person",), debounce_s=60, grace_s=5,
              cooldown_s=600)


def test_loitering_needs_the_full_dwell_time():
    assert run(engine(LOITER), DAY_T, [[at(0.75, 0.3)]] * 59, step_s=1) == []
    events = run(engine(LOITER), DAY_T, [[at(0.75, 0.3)]] * 62, step_s=1)
    assert len(events) == 1 and events[0].type == "loitering"


def test_loitering_survives_short_occlusion_but_not_leaving():
    occluded = [[at(0.75, 0.3)]] * 30 + [[]] * 3 + [[at(0.75, 0.3)]] * 30   # 3 s gap < grace 5 s
    assert len(run(engine(LOITER), DAY_T, occluded)) == 1
    left = [[at(0.75, 0.3)]] * 30 + [[]] * 10 + [[at(0.75, 0.3)]] * 30      # 10 s gap: timer restarts
    assert run(engine(LOITER), DAY_T, left) == []


# ---- bike moved ----------------------------------------------------------------------------------------

BIKE = Rule("bike_moved", "object_moved", "cam", classes=("bicycle", "motorcycle"), min_move=0.08, settle_s=10,
            gone_s=5, known_person_window_s=30, cooldown_s=300, min_interaction_s=2.0)


def parked_bike(seconds: int = 12) -> list[list[TrackObs]]:
    return [[at(0.2, 0.5, tid=9, cls="bicycle")]] * seconds


def handled(seconds: int = 3, known: bool = False) -> list[list[TrackObs]]:
    """A person standing ON the parked bike (boxes overlap) for a few seconds."""
    return [[at(0.2, 0.5, tid=9, cls="bicycle"), at(0.21, 0.52, tid=4, known=known)]] * seconds


def ride_away(known: bool = False) -> list[list[TrackObs]]:
    return [[at(0.2 + 0.05 * i, 0.5, tid=9, cls="bicycle"), at(0.21 + 0.05 * i, 0.52, tid=4, known=known)]
            for i in range(1, 5)]


def test_parked_bike_handled_then_moved_by_stranger_alerts():
    events = run(engine(BIKE), DAY_T, parked_bike() + handled() + ride_away())
    assert [(e.rule_id, e.track_id) for e in events] == [("bike_moved", 9)]


def test_bike_moved_after_a_brief_brush_past_is_quiet():
    # Under 2 s of contact: e.g. someone squeezing past, then the wind / a car bumps the bike.
    frames = parked_bike() + handled(seconds=1) + [[at(0.2 + 0.05 * i, 0.5, tid=9, cls="bicycle")] for i in range(1, 5)]
    assert run(engine(BIKE), DAY_T, frames) == []


def test_bike_moved_with_known_person_is_quiet():
    assert run(engine(BIKE), DAY_T, parked_bike() + handled(known=True) + ride_away(known=True)) == []


def test_bike_not_parked_yet_is_quiet():
    frames = [[at(0.2 + 0.05 * i, 0.5, tid=9, cls="bicycle")] for i in range(6)]  # riding through
    assert run(engine(BIKE), DAY_T, frames) == []


def test_experimental_rule_goes_to_the_review_list_not_the_phone():
    rule = Rule(**{**BIKE.__dict__, "experimental": True})
    events = run(engine(rule), DAY_T, parked_bike() + handled() + ride_away())
    assert [(e.rule_id, e.severity) for e in events] == [("bike_moved", "review")]
    assert events[0].message.startswith("experimental: ")


def test_shipped_unproven_rules_are_experimental():
    """Climbing, bike theft and vandalism have no real-video recall (docs/evidence_map.md): review list only."""
    rules = {r.id: r for r in load_rules()[0]}
    assert all(rules[r].experimental for r in ("climbing", "bike_moved", "vandalism", "crouching_at_door"))
    assert not any(rules[r].experimental for r in ("fall", "fight", "camera_offline"))


def test_parked_bike_gone_after_stranger_handled_it():
    frames = parked_bike() + handled() + [[at(0.6, 0.9, tid=4)]] * 8
    events = run(engine(BIKE), DAY_T, frames)
    assert len(events) == 1 and "gone" in events[0].message


def test_parked_bike_hidden_without_anyone_near_is_quiet():
    frames = parked_bike() + [[]] * 8  # e.g. a parked car hides it: no person was near
    assert run(engine(BIKE), DAY_T, frames) == []


# ---- camera health ----------------------------------------------------------------------------------------

def textured(seed: int = 0, w: int = 640, h: int = 360) -> np.ndarray:
    """A synthetic 'scene': high-contrast rectangles and lines (strong edges, like walls and a gate)."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 30, np.uint8)
    for _ in range(25):
        x, y = int(rng.integers(0, w - 60)), int(rng.integers(0, h - 60))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(20, 120)), y + int(rng.integers(20, 120))),
                      tuple(int(c) for c in rng.integers(120, 255, 3)), -1)
    for _ in range(10):
        cv2.line(img, tuple(int(v) for v in rng.integers(0, w, 2)), tuple(int(v) for v in rng.integers(0, h, 2)),
                 (255, 255, 255), 3)
    return img


HEALTH = [Rule("offline", "camera_offline", "*", max_frame_age_s=10, cooldown_s=900),
          Rule("covered", "camera_covered", "*", debounce_s=5, grace_s=2, cooldown_s=900),
          Rule("moved", "camera_moved", "*", debounce_s=10, grace_s=2, cooldown_s=900)]


def health_run(frames_or_ages, start=DAY_T, step_s=1.0):
    e = engine(*HEALTH)
    events = []
    for i, item in enumerate(frames_or_ages):
        frame, age = item if isinstance(item, tuple) else (item, 0.1)
        events += e.on_camera_health("cam", start + timedelta(seconds=i * step_s), age, frame)
    return [(ev.rule_id, ev.edge) for ev in events]


def test_camera_offline_and_back():
    ages = [(None, 0.1)] * 2 + [(None, 12.0)] * 3 + [(None, 0.2)]
    assert health_run(ages) == [("offline", Edge.FIRED), ("offline", Edge.CLEARED)]
    assert health_run([(None, None)]) == [("offline", Edge.FIRED)]  # never had a frame


def test_camera_covered_after_debounce():
    scene, black = textured(), np.zeros((360, 640, 3), np.uint8)
    assert health_run([scene] * 3 + [black] * 4) == []                       # 4 s < 5 s debounce
    assert health_run([scene] * 3 + [black] * 7 + [scene] * 4) == [("covered", Edge.FIRED), ("covered", Edge.CLEARED)]


def test_flat_grey_frame_counts_as_covered():
    h = analyse_frame(np.full((360, 640, 3), 128, np.uint8))  # e.g. a cloth: bright but no detail
    assert TamperMonitor(TamperConfig()).covered(h)


def test_camera_moved_vs_lighting_change():
    scene = textured()
    turned = textured(seed=5)                       # a different view entirely
    darker = (scene * 0.5).astype(np.uint8)         # evening: same view, half as bright
    assert edge_overlap(analyse_frame(scene).edges, analyse_frame(darker).edges) > 0.8
    assert health_run([scene] * 3 + [darker] * 15) == []
    assert health_run([scene] * 3 + [turned] * 12) == [("moved", Edge.FIRED)]


def test_brief_occlusion_is_not_moved():
    scene = textured()
    person_close = scene.copy()
    person_close[:, 100:600] = 60  # someone walks right past the lens for 3 s
    assert health_run([scene] * 3 + [person_close] * 3 + [scene] * 10) == []


# ---- config ------------------------------------------------------------------------------------------------

def test_shipped_configs_load():
    rules, geometry, night, _, fresh = load_rules()
    assert fresh == 120
    assert {r.type for r in rules} >= {"zone_intrusion", "line_crossing", "loitering", "object_moved",
                                       "camera_offline", "camera_covered", "camera_moved"}
    assert night == NIGHT and "replay" in geometry


def test_config_errors(tmp_path):
    zones = tmp_path / "zones.yaml"
    zones.write_text("cameras:\n  cam:\n    zones:\n      yard: [[0,0],[1,0],[1,1]]\n")
    bad = {
        "unknown zone": "rules:\n  - {id: a, type: zone_intrusion, camera: cam, zone: nope}\n",
        "bad type": "rules:\n  - {id: a, type: teleport, camera: cam}\n",
        "duplicate id": "rules:\n  - {id: a, type: camera_offline}\n  - {id: a, type: camera_moved}\n",
        "bad when": "rules:\n  - {id: a, type: camera_offline, when: sometimes}\n",
        "bad severity": "rules:\n  - {id: a, type: zone_intrusion, camera: cam, zone: yard, severity: medium}\n",
        "low tamper": "rules:\n  - {id: a, type: camera_covered, severity: low}\n",
    }
    for text in bad.values():
        rules = tmp_path / "rules.yaml"
        rules.write_text(text)
        with pytest.raises(ConfigError):
            load_rules(rules, zones)


# ---- severity policy ------------------------------------------------------------------------------------

def person(x, y, tid=1, known_by=None, face_age_s=None):
    t = at(x, y, tid)
    return TrackObs(t.track_id, t.class_name, t.box, known=known_by is not None, name="asha" if known_by else None,
                    known_by=known_by, face_age_s=face_age_s)


HIGH_ZONE = Rule("night_yard", "zone_intrusion", "cam", zone="yard", classes=("person",), when="night",
                 severity="high", ignore_known=True, debounce_s=1.0, cooldown_s=60)
LOW_ZONE = Rule("day_yard", "zone_intrusion", "cam", zone="yard", classes=("person",), when="day",
                severity="low", ignore_known=True, debounce_s=1.0, cooldown_s=60)


def test_body_reid_never_silences_a_high_alert():
    frames = [[person(0.5, 0.7, known_by="body")]] * 3
    events = run(engine(HIGH_ZONE), NIGHT_T, frames)
    assert [(e.rule_id, e.severity) for e in events] == [("night_yard", "high")]


def test_fresh_face_silences_a_high_alert_but_a_stale_one_does_not():
    assert run(engine(HIGH_ZONE), NIGHT_T, [[person(0.5, 0.7, known_by="face", face_age_s=10)]] * 3) == []
    stale = run(engine(HIGH_ZONE), NIGHT_T, [[person(0.5, 0.7, known_by="face", face_age_s=300)]] * 3)
    assert len(stale) == 1  # older than fresh_face_s = 120


def test_body_reid_silences_a_low_alert():
    assert run(engine(LOW_ZONE), DAY_T, [[person(0.5, 0.7, known_by="body")]] * 3) == []
    assert len(run(engine(LOW_ZONE), DAY_T, [[person(0.5, 0.7)]] * 3)) == 1  # a stranger still alerts


def test_bike_rule_high_ignores_body_only_owner():
    bike_high = Rule("bike_moved", "object_moved", "cam", classes=("bicycle",), severity="high", min_move=0.08,
                     settle_s=10, gone_s=5, known_person_window_s=30, cooldown_s=300, min_interaction_s=0.5)
    moving = lambda kb, age: parked_bike() + [[at(0.2 + 0.05 * i, 0.5, tid=9, cls="bicycle"),
                                               person(0.21 + 0.05 * i, 0.52, tid=4, known_by=kb, face_age_s=age)]
                                              for i in range(0, 5)]
    assert len(run(engine(bike_high), DAY_T, moving("body", None))) == 1
    assert run(engine(bike_high), DAY_T, moving("face", 5)) == []


# ---- flicker: line hysteresis and dedupe ---------------------------------------------------------------

def test_jitter_on_the_line_is_not_a_crossing():
    any_dir = Rule("gate_any", "line_crossing", "cam", line="gate", direction="any", classes=("person",))
    # Standing on the line (y = 0.80), the box bottom jitters +/- 0.01: within the 0.02 margin band.
    jitter = [[at(0.5, 0.80 + d)] for d in (0.01, -0.01, 0.012, -0.008, 0.01, -0.01)]
    assert run(engine(any_dir), DAY_T, jitter) == []
    # Coming from below, jittering on the line, then going up: exactly one crossing.
    walk = [[at(0.5, 0.9)]] + jitter + [[at(0.5, 0.7)]]
    assert len(run(engine(any_dir), DAY_T, walk)) == 1


def test_new_track_ids_at_the_same_spot_are_one_event():
    rule = Rule("yard_in", "zone_intrusion", "cam", zone="yard", classes=("person",), debounce_s=0.5, grace_s=0.5)
    # The tracker loses and restarts the same person 3 times at the same place (ids 1, 2, 3).
    fragments = [[at(0.5, 0.7, tid=1)]] * 3 + [[at(0.51, 0.7, tid=2)]] * 3 + [[at(0.5, 0.71, tid=3)]] * 3
    assert len(run(engine(rule), DAY_T, fragments)) == 1
    # Two people at clearly different places: two events.
    two = [[at(0.2, 0.7, tid=1), at(0.8, 0.9, tid=2)]] * 3
    assert len(run(engine(rule), DAY_T, two)) == 2


def test_two_rules_on_one_line_both_work():
    up = Rule("up", "line_crossing", "cam", line="gate", direction="in", classes=("person",))
    down = Rule("down", "line_crossing", "cam", line="gate", direction="out", classes=("person",))
    frames = [[at(0.5, 0.9)], [at(0.5, 0.7)], [at(0.5, 0.9)]]  # up, then back down (same track)
    assert sorted(e.rule_id for e in run(engine(up, down), DAY_T, frames, step_s=20)) == ["down", "up"]


def test_two_people_crossing_at_the_same_spot_are_two_events():
    rule = Rule("up", "line_crossing", "cam", line="gate", direction="in", classes=("person",))
    frames = [[at(0.5, 0.9, tid=1)], [at(0.5, 0.7, tid=1), at(0.5, 0.9, tid=2)], [at(0.5, 0.7, tid=2)]]
    assert len(run(engine(rule), DAY_T, frames)) == 2


def test_parked_bike_with_a_new_track_id_is_not_gone():
    """The tracker renumbers a parked bike while a stranger stands at it: same spot, so no theft alert."""
    renumbered = [[at(0.2, 0.5, tid=77, cls="bicycle"), at(0.21, 0.52, tid=4)]] * 8
    eng = engine(BIKE)
    assert run(eng, DAY_T, parked_bike() + handled() + renumbered) == []
    assert eng.tracks[("cam", 77)].parked_at is not None   # still protected under its new id


def test_feet_cut_by_the_frame_edge_are_still_in_a_zone_drawn_to_that_edge():
    from homeguard.events.geometry import anchor, point_in_polygon
    zone = [[0.3, 0.6], [0.7, 0.6], [0.7, 1.0], [0.3, 1.0]]
    cut = anchor((800, 700, 1100, 1080), 1920, 1080)   # box ends on the bottom edge
    assert point_in_polygon(cut, zone)
