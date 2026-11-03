"""Tests for skeleton actions (synthetic keypoints) and the action / vandalism rules."""

from __future__ import annotations

from datetime import datetime, time, timedelta

import numpy as np

from homeguard.events.rules import CameraGeometry, Rule, RuleEngine, TrackObs
from homeguard.events.tamper import TamperConfig
from homeguard.vision.actions import (FPS, PAIR_FEATURES, WINDOW, ActionMonitor, Person, climbing, crouching, fell,
                                      pair_features, rule_fight_score, speed_heights_per_s, windows)

T0 = datetime(2026, 11, 1, 14, 0)


def standing(tid: int, x: float, y_feet: float, h: float = 200.0, wrist_dy: float = 0.0, wrist_dx: float = 0.0) -> Person:
    """A simple upright skeleton: head at the top of a box of height h, feet at y_feet (pixels)."""
    top = y_feet - h
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = 0.9
    k[0] = [x, top + 0.08 * h, 0.9]                      # nose
    k[1:5] = [x, top + 0.06 * h, 0.9]                    # eyes, ears
    k[5], k[6] = [x - 0.12 * h, top + 0.2 * h, 0.9], [x + 0.12 * h, top + 0.2 * h, 0.9]   # shoulders
    k[7], k[8] = [x - 0.15 * h, top + 0.35 * h, 0.9], [x + 0.15 * h, top + 0.35 * h, 0.9]  # elbows
    k[9] = [x - 0.15 * h + wrist_dx, top + 0.48 * h + wrist_dy, 0.9]                       # wrists
    k[10] = [x + 0.15 * h - wrist_dx, top + 0.48 * h + wrist_dy, 0.9]
    k[11], k[12] = [x - 0.08 * h, top + 0.52 * h, 0.9], [x + 0.08 * h, top + 0.52 * h, 0.9]  # hips
    k[13], k[14] = [x - 0.08 * h, top + 0.75 * h, 0.9], [x + 0.08 * h, top + 0.75 * h, 0.9]  # knees
    k[15], k[16] = [x - 0.08 * h, y_feet, 0.9], [x + 0.08 * h, y_feet, 0.9]                  # ankles
    return Person(tid, np.array([x - 0.25 * h, top, x + 0.25 * h, y_feet], np.float32), k)


def crouched(tid: int, x: float, y_feet: float) -> Person:
    p = standing(tid, x, y_feet, h=200)
    k = p.kps.copy()
    k[11:13, 1] = y_feet - 60   # hips dropped close to the knees
    k[13:15, 1] = y_feet - 50
    k[5:7, 1] = y_feet - 120
    return Person(tid, np.array([x - 60, y_feet - 140, x + 60, y_feet], np.float32), k)


# ---- single-person rules ----------------------------------------------------------------------------

def test_crouch_vs_standing():
    assert crouching(crouched(1, 300, 500)) and not crouching(standing(1, 300, 500))


def test_climbing_needs_rising_feet_and_raised_hands():
    climb = [standing(1, 300, 500 - 8 * i, wrist_dy=-0.5 * 200) for i in range(FPS)]   # wrists above the head
    walk_up_stairs = [standing(1, 300, 500 - 8 * i) for i in range(FPS)]                 # hands low
    assert climbing(climb) and not climbing(walk_up_stairs)


def test_fall_tall_to_wide():
    tall = [standing(1, 300, 500) for _ in range(FPS)]
    lying = [Person(1, np.array([200, 450, 420, 500], np.float32), tall[0].kps) for _ in range(FPS // 2 + 1)]
    assert fell(tall + lying) and not fell(tall + tall)


def test_running_speed():
    run = [standing(1, 100 + 60 * i, 500) for i in range(FPS)]    # 60 px per frame, 200 px tall: 3 heights/s
    walk = [standing(1, 100 + 10 * i, 500) for i in range(FPS)]
    assert speed_heights_per_s(run) > 2.5 > speed_heights_per_s(walk)


# ---- fight features and rule -----------------------------------------------------------------------

def test_pair_features_shape_and_order_invariance():
    a, b = standing(1, 300, 500), standing(2, 420, 500)
    f1, f2 = pair_features([a, b]), pair_features([b, a])
    assert f1.shape == (PAIR_FEATURES,) and np.allclose(f1, f2)
    assert pair_features([])[-1] == 0 and pair_features([a, b])[-1] == 1   # has_pair flag


def test_windows_pad_short_sequences():
    assert windows(np.ones((5, 3), np.float32)).shape == (1, WINDOW, 3)
    assert windows(np.ones((30, 3), np.float32), stride=4).shape[0] == (30 - WINDOW) // 4 + 1


def fight_frames(n=WINDOW):
    """Two people half a body apart, wrists swinging 120 px per frame (6 body heights/s)."""
    return [[standing(1, 300, 500, wrist_dx=120 * (i % 2)), standing(2, 400, 500, wrist_dx=-120 * (i % 2))]
            for i in range(n)]


def test_rule_fight_score():
    walking_together = [[standing(1, 300 + 5 * i, 500), standing(2, 400 + 5 * i, 500)] for i in range(WINDOW)]
    far_apart_waving = [[standing(1, 100, 500, wrist_dx=120 * (i % 2)), standing(2, 900, 500)] for i in range(WINDOW)]
    assert rule_fight_score(fight_frames()) > 0.5
    assert rule_fight_score(walking_together) == 0.0 and rule_fight_score(far_apart_waving) == 0.0


def test_monitor_emits_fight_and_fast_limb_with_the_rule_fallback():
    mon = ActionMonitor(gru_weights=None, fight_threshold=0.3)
    kinds = set()
    for i, people in enumerate(fight_frames()):
        kinds |= {a.kind for a in mon.update("cam", i / FPS, people)}
    assert {"fight", "fast_limb"} <= kinds


def test_monitor_keeps_its_10_fps_rhythm():
    mon = ActionMonitor()
    mon.update("cam", 0.0, [standing(1, 300, 500)])
    mon.update("cam", 0.03, [standing(1, 300, 500)])  # 30 fps camera: this one is skipped
    assert len(mon.history["cam"]) == 1


# ---- action and vandalism rules ------------------------------------------------------------------------

GEO = {"cam": CameraGeometry(zones={"door": [(0.2, 0.4), (0.4, 0.4), (0.4, 0.6), (0.2, 0.6)]})}


def engine(*rules):
    return RuleEngine(list(rules), GEO, (time(22, 0), time(6, 0)), TamperConfig())


class Obs:  # minimal ActionObs stand-in
    def __init__(self, kind, ids, score=1.0, points=()):
        self.kind, self.track_ids, self.score, self.points = kind, ids, score, points


def person(tid, x=300, y=500, known_by=None):
    return TrackObs(tid, "person", (x - 50, y - 200, x + 50, y), known=known_by is not None, known_by=known_by,
                    face_age_s=5 if known_by == "face" else None)


def run(e, frames, step=0.1):
    out = []
    for i, (actions, tracks) in enumerate(frames):
        out += e.on_actions("cam", T0 + timedelta(seconds=i * step), 1000, 1000, actions, tracks)
    return out


FIGHT = Rule("fight", "action", "cam", action="fight", min_score=0.7, severity="high", debounce_s=1.0, cooldown_s=300)


def test_fight_rule_needs_persistence():
    tracks = [person(1), person(2, x=380)]
    short = [([Obs("fight", (1, 2), 0.9)], tracks)] * 5 + [([], tracks)] * 5            # 0.5 s, then gone
    assert run(engine(FIGHT), short) == []
    long = [([Obs("fight", (1, 2), 0.9)], tracks)] * 12                                 # 1.1 s
    events = run(engine(FIGHT), long)
    assert len(events) == 1 and events[0].severity == "high" and "fight" in events[0].message


def test_fight_never_silenced_by_body_reid():
    rule = Rule("fight", "action", "cam", action="fight", severity="high", ignore_known=True)
    tracks = [person(1, known_by="body"), person(2, x=380, known_by="body")]
    assert len(run(engine(rule), [([Obs("fight", (1, 2))], tracks)])) == 1
    face = [person(1, known_by="face"), person(2, x=380, known_by="face")]               # both fresh face matches
    assert run(engine(rule), [([Obs("fight", (1, 2))], face)]) == []


def test_crouch_only_in_its_zone():
    rule = Rule("crouch_door", "action", "cam", action="crouch", zone="door", severity="high")
    at_door = Obs("crouch", (1,), 1.0, ((300.0, 500.0),))          # (0.3, 0.5): inside the door zone
    elsewhere = Obs("crouch", (2,), 1.0, ((800.0, 900.0),))
    events = run(engine(rule), [([at_door, elsewhere], [person(1), person(2, 800, 900)])])
    assert [e.track_id for e in events] == [1]


def test_vandalism_on_a_parked_car_only():
    rule = Rule("vandalism", "vandalism", "cam", severity="high", min_score=3.0, debounce_s=0.2)
    car = TrackObs(7, "car", (500, 400, 900, 700))
    on_car = Obs("fast_limb", (1,), 5.0, ((600.0, 500.0),))
    in_air = Obs("fast_limb", (2,), 5.0, ((100.0, 100.0),))
    slow = Obs("fast_limb", (3,), 1.0, ((650.0, 550.0),))
    frames = [([on_car, in_air, slow], [person(1, 600, 700), person(2, 100, 400), person(3, 650, 700), car])] * 4
    events = run(engine(rule), frames)
    assert [e.track_id for e in events] == [1] and "car #7" in events[0].message



# ---- fight review policy ------------------------------------------------------------------------------

REVIEW = Rule("fight", "action", "cam", action="fight", min_score=0.7, severity="high", debounce_s=1.0, grace_s=0.5,
              cooldown_s=300, review=True, escalate_after_s=3.0, escalate_zones=("door",))


def test_fight_goes_to_review_first():
    tracks = [person(1, x=800, y=900), person(2, x=880, y=900)]          # far from the door zone
    events = run(engine(REVIEW), [([Obs("fight", (1, 2), 0.9)], tracks)] * 50)   # 5 s
    assert [e.severity for e in events] == ["review"] and events[0].message.startswith("for review")


def test_long_fight_at_the_door_escalates_once():
    tracks = [person(1, x=300, y=500), person(2, x=360, y=500)]          # (0.3, 0.5): inside "door"
    events = run(engine(REVIEW), [([Obs("fight", (1, 2), 0.9)], tracks)] * 50)
    assert [e.severity for e in events] == ["review", "high"]
    short = run(engine(REVIEW), [([Obs("fight", (1, 2), 0.9)], tracks)] * 20 + [([], tracks)] * 30)  # 2 s only
    assert [e.severity for e in short] == ["review"]


def test_review_only_for_action_rules(tmp_path):
    import pytest

    from homeguard.config import ConfigError
    from homeguard.events.rules import load_rules
    (tmp_path / "z.yaml").write_text("cameras: {}\n")
    (tmp_path / "r.yaml").write_text("rules:\n  - {id: a, type: zone_intrusion, camera: cam, review: true}\n")
    with pytest.raises(ConfigError):
        load_rules(tmp_path / "r.yaml", tmp_path / "z.yaml")
