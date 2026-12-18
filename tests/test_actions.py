"""Tests for skeleton actions (synthetic keypoints) and the action / vandalism rules."""

from __future__ import annotations

from datetime import datetime, time, timedelta

import numpy as np
import pytest

from homeguard.events.rules import CameraGeometry, Rule, RuleEngine, TrackObs
from homeguard.events.tamper import TamperConfig
import synthetic_skeletons as syn
from homeguard.vision.actions import (FPS, PAIR_FEATURES, WINDOW, ActionMonitor, CrouchLimits, Person, climbing,
                                      closest_pair, crouching, fell, pair_features, upright, rule_fight_score, speed_heights_per_s, windows)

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
    k[13:15, 0] += 45           # knees forward of hips and ankles: bent
    k[5:7, 1] = y_feet - 120
    return Person(tid, np.array([x - 60, y_feet - 140, x + 60, y_feet], np.float32), k)


# ---- single-person rules ----------------------------------------------------------------------------

def test_crouch_needs_the_head_to_come_down_with_the_feet_staying():
    upright_box = standing(1, 300, 500, h=200).box
    assert crouching(crouched(1, 300, 500), upright_box)
    assert not crouching(standing(1, 300, 500, h=200), upright_box)
    assert not crouching(crouched(1, 300, 500), None)                   # never seen upright: no claim
    assert not crouching(crouched(1, 300, 420), upright_box)            # box bottom moved 80 px: not the same spot


@pytest.mark.parametrize("tilt", [0, 20, 40])
def test_synthetic_postures_from_different_camera_angles(tilt):
    rng = np.random.default_rng(0)
    for _ in range(20):
        up = syn.stand(tilt_deg=tilt, rng=rng).box
        assert upright(syn.stand(tilt_deg=tilt, rng=rng))
        assert crouching(syn.squat(tilt_deg=tilt, rng=rng), up)
        assert crouching(syn.squat(tilt_deg=tilt, ankle_conf=0.1, rng=rng), up)  # ankles hidden by the body
        assert not crouching(syn.stand(tilt_deg=tilt, rng=rng), up)
        assert not crouching(syn.waist_bend(tilt_deg=tilt, rng=rng), up)         # straight legs: not a squat


def test_person_on_a_known_seat_is_not_crouching():
    up = syn.stand().box
    seated = syn.sit(tilt_deg=40)
    hip = seated.kps[11, :2]
    seat = np.array([hip[0] - 60, hip[1] - 30, hip[0] + 60, hip[1] + 60], np.float32)
    assert not crouching(seated, up, seats=[seat])
    far_seat = seat + 500
    assert crouching(syn.squat(), up, seats=[far_seat])  # a seat elsewhere changes nothing


def test_seat_map_keeps_one_box_per_seat():
    monitor = ActionMonitor()
    monitor.add_seats("cam", [[0, 0, 100, 100], [200, 0, 300, 100]])
    monitor.add_seats("cam", [[3, 2, 102, 101]])     # the same chair found again
    assert len(monitor.seats["cam"]) == 2


def test_monitor_reports_a_crouch_only_after_seeing_the_person_upright():
    monitor = ActionMonitor(crouch_limits=CrouchLimits())
    low = syn.squat()
    assert not [a for a in monitor.update("cam", 0.0, [low]) if a.kind == "crouch"]
    monitor.update("cam", 1.0, [syn.stand()])
    assert [a for a in monitor.update("cam", 2.0, [low]) if a.kind == "crouch"]
    assert not [a for a in ActionMonitor(crouch_mode="simple").update("c", 0.0, [syn.stand()]) if a.kind == "crouch"]


def test_fight_needs_the_pair_close_when_asked():
    """The rule score is forced high, so only the distance decides."""
    far = [standing(1, 100, 500), standing(2, 900, 500)]
    near = [standing(1, 100, 500), standing(2, 160, 500)]
    assert closest_pair(far)[2] > 1.0 > closest_pair(near)[2]

    def fights(people, limit):
        monitor = ActionMonitor(fight_max_pair_distance=limit)
        monitor.history["cam"] = [people] * WINDOW
        monitor.features["cam"] = [None] * WINDOW
        monitor.fight_threshold = -1.0
        return [a for a in monitor.update("cam", 0.0, people) if a.kind == "fight"]
    assert fights(far, None) and not fights(far, 1.0) and fights(near, 1.0)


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


def test_seat_scan_maps_tile_boxes_back_to_frame_pixels():
    """detect_seats runs the model on the frame and 4 overlapping tiles; boxes from a tile must be shifted back."""
    from types import SimpleNamespace

    import torch

    from homeguard.vision.detect import Detector

    calls = []

    class Model:
        def predict(self, crop, **kw):
            calls.append(crop.shape[:2])
            box = torch.tensor([[10.0, 20.0, 30.0, 40.0], [50.0, 60.0, 200.0, 150.0]])  # a chair and a bed, every crop
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=box, cls=torch.tensor([56.0, 59.0])))]

    det = Detector.__new__(Detector)
    det.model, det.half = Model(), False
    det.cfg = SimpleNamespace(backend="onnx", imgsz=640, device="cpu")
    boxes = det.detect_seats(np.zeros((900, 1800, 3), np.uint8))
    assert len(calls) == 5 and calls[0] == (900, 1800) and all(h < 900 and w < 1800 for h, w in calls[1:])
    starts = sorted({(float(b[0]) - 10, float(b[1]) - 20) for b in boxes})
    assert starts == [(0.0, 0.0), (0.0, 400.0), (800.0, 0.0), (800.0, 400.0)]
    seats, furniture = det.scan_room(np.zeros((900, 1800, 3), np.uint8))
    assert len(seats) == 5 and len(furniture) == 5 and float(furniture[0][2] - furniture[0][0]) == 150.0  # bed: not a seat


def test_fall_model_only_judges_people_seen_whole():
    from homeguard.vision.actions import FALL_WIN, fall_window_features, whole_body_at_start
    k = np.zeros((17, 3), np.float32)
    k[:, :2], k[:, 2] = 100.0, 0.9
    whole = [(np.array([80, 20, 120, 200], np.float32), k.copy())] * FALL_WIN
    cut = k.copy()
    cut[15:17, 2] = 0.05                                  # feet off the frame edge
    assert whole_body_at_start(fall_window_features(whole))
    assert not whole_body_at_start(fall_window_features([(whole[0][0], cut)] * FALL_WIN))


def test_monitor_without_fall_model_is_the_rule_alone():
    from homeguard.vision.actions import ActionMonitor
    assert ActionMonitor(None).fall_model is None


# ---- furniture zones for the fall rule (2026-11-08) ------------------------------------------------

def _fall_scenario_rules(tmp_path, furniture: str, exclude: list | None = None):
    import yaml

    from homeguard.recall_scenarios import RULES
    data = yaml.safe_load(RULES.read_text())
    for r in data["rules"]:
        if r["id"] == "fall":
            r["furniture"] = furniture
            if exclude is not None:
                r["exclude_zones"] = exclude
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_furniture_auto_skips_lying_on_a_known_bed_but_not_a_fall_beside_it(tmp_path):
    from homeguard.recall_scenarios import fall_beside_bed, fall_onto_bed, found, lie_down_on_bed, run_scenario
    auto, off = _fall_scenario_rules(tmp_path, "auto"), None  # None = the shipped rules (furniture: off)
    rngs = [np.random.default_rng(i) for i in range(4)]
    beside = [fall_beside_bed(r) for r in rngs]
    assert all(found(sc, run_scenario(sc, rules_path=auto)) for sc in beside)
    onto = fall_onto_bed(np.random.default_rng(7))
    assert found(onto, run_scenario(onto, rules_path=off))           # shipped default (off): alerted
    assert not found(onto, run_scenario(onto, rules_path=auto))      # auto: on the bed, skipped
    lie = lie_down_on_bed(np.random.default_rng(3))
    assert not found(lie, run_scenario(lie, rules_path=auto))


def test_fall_observation_says_whether_the_body_is_on_furniture():
    from homeguard.recall_scenarios import fall_onto_bed
    from homeguard.vision.actions import ActionMonitor, Person
    sc = fall_onto_bed(np.random.default_rng(1))
    monitor = ActionMonitor(None)
    monitor.add_furniture("cam", [sc.furniture[0][1:]])
    falls = []
    for f in sc.scene.frames:
        falls += [a for a in monitor.update("cam", f.t, [Person(*p) for p in f.people]) if a.kind == "fall"]
    assert falls and all(a.on_furniture and a.body is not None for a in falls)


def test_drawn_exclude_zone_silences_a_fall_inside_it(tmp_path, monkeypatch):
    """A fall whose body point lies in a zone listed in exclude_zones never alerts (zone drawn over the whole frame)."""
    import yaml

    import homeguard.recall_scenarios as R
    from homeguard.events.rules import RuleEngine
    zones = yaml.safe_load(R.ZONES.read_text())
    zones["cameras"]["replay"]["zones"]["bed"] = [[0, 0], [1, 0], [1, 1], [0, 1]]
    (tmp_path / "zones.yaml").write_text(yaml.safe_dump(zones))
    monkeypatch.setattr(R, "ZONES", tmp_path / "zones.yaml")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    excluded = _fall_scenario_rules(tmp_path / "a", "off", exclude=["bed"])
    plain = _fall_scenario_rules(tmp_path / "b", "off", exclude=[])
    RuleEngine.from_config(excluded, tmp_path / "zones.yaml")  # validates: the excluded zone exists
    sc = R.fall(np.random.default_rng(0))
    assert not R.found(sc, R.run_scenario(sc, rules_path=excluded))
    assert R.found(sc, R.run_scenario(sc, rules_path=plain))


def test_bare_yaml_off_and_bad_values():
    import pytest

    from homeguard.config import ConfigError
    from homeguard.events.rules import load_rules
    d = __import__("pathlib").Path(__import__("tempfile").mkdtemp())
    (d / "z.yaml").write_text("cameras: {}\n")
    (d / "r.yaml").write_text("rules:\n  - {id: f, type: action, action: fall, furniture: off}\n")
    assert load_rules(d / "r.yaml", d / "z.yaml")[0][0].furniture == "off"
    (d / "r.yaml").write_text("rules:\n  - {id: f, type: action, action: fall, furniture: sometimes}\n")
    with pytest.raises(ConfigError, match="furniture"):
        load_rules(d / "r.yaml", d / "z.yaml")


# ---- 2026-11-15: two false alerts seen on real footage ------------------------------------------------------------

def _standing(top: float, bottom: float, hips_y: float, hands_up: bool = True, legs_conf: float = 0.9) -> Person:
    """A person 100 px wide: box from top to bottom, hips at hips_y, both wrists above or below the head."""
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = 0.9
    k[0:5, :2] = [350, top + 40]                                 # nose, eyes, ears
    k[[5, 6], 1] = top + 70                                      # shoulders
    k[[9, 10], :2] = [[340, top + 5 if hands_up else top + 150], [360, top + 5 if hands_up else top + 150]]
    k[[11, 12], :2] = [[340, hips_y], [360, hips_y]]
    k[[13, 14, 15, 16], 2] = legs_conf
    return Person(1, np.array([300, top, 400, bottom], np.float32), k)


def test_climbing_needs_the_hips_to_rise_not_only_the_bottom_of_the_box():
    from homeguard.vision.actions import climbing

    # A real climb: box, feet and hips all go up 12 px a frame (0.4 body heights a second), hands up.
    climb = [_standing(400 - 12 * i, 700 - 12 * i, 560 - 12 * i) for i in range(12)]
    assert climbing(climb)
    # Somebody walks in front: the box suddenly ends at the hips, the hips stay where they were (MEVA dev, 2026-11-15).
    hidden = [_standing(400, 700, 560)] * 6 + [_standing(400, 590, 558, legs_conf=0.05)] * 6
    assert not climbing(hidden)
    # No visible hips at all: no evidence, so no climb.
    blind = [_standing(400 - 12 * i, 700 - 12 * i, 560 - 12 * i) for i in range(12)]
    for p in blind:
        p.kps[[11, 12], 2] = 0.1
    assert not climbing(blind)


def test_inside_vehicle_means_surrounded_by_the_car_not_standing_at_it():
    from homeguard.events.geometry import inside_vehicle

    car = (100, 300, 700, 560)                                   # 600 x 260
    assert inside_vehicle((380, 370, 450, 440), car)             # a driver's head and shoulders in the window area
    assert not inside_vehicle((380, 250, 460, 580), car)         # standing in front: head above the roof, feet on the ground
    assert not inside_vehicle((380, 280, 450, 420), car)         # behind the car: the head shows above the roof
    assert not inside_vehicle((380, 420, 450, 570), car)         # crouching at the door: feet below the car's bottom edge
    assert not inside_vehicle((650, 370, 760, 440), car)         # only half inside the car's box
    assert not inside_vehicle((800, 370, 870, 440), car)         # somewhere else


def test_people_inside_a_vehicle_are_left_out_of_the_skeleton_rules():
    rule = Rule("vandalism", "vandalism", "cam", severity="high", min_score=3.0, debounce_s=0.2)
    car = TrackObs(7, "car", (100, 300, 700, 560))
    at_car = TrackObs(1, "person", (380, 250, 460, 580))         # standing in front of it, hands on it
    driver = TrackObs(2, "person", (380, 370, 450, 440))         # head and shoulders in the window area
    vandal = [([Obs("fast_limb", (1,), 5.0, ((420.0, 400.0),))], [at_car, car])] * 4
    inside = [([Obs("fast_limb", (2,), 5.0, ((420.0, 420.0),))], [driver, car])] * 4
    assert [e.track_id for e in run(engine(rule), vandal)] == [1]
    assert run(engine(rule), inside) == []
    # The same holds for an action rule: a "fall" of someone inside a car is not reported.
    fall = Rule("fall", "action", "cam", action="fall", severity="high", debounce_s=0.2)
    assert run(engine(fall), [([Obs("fall", (2,))], [driver, car])] * 4) == []
    assert len(run(engine(fall), [([Obs("fall", (1,))], [at_car, car])] * 4)) == 1


def test_a_fall_alerts_the_phone_only_on_cameras_marked_eye_level():
    # Owner's decision 2026-12-19: the fall model misfires on cameras looking down, so a fall is a review item unless
    # the owner marked the camera eye_level in zones.yaml.
    fall = Rule("fall", "action", "*", action="fall", severity="high", debounce_s=0.2, review=True,
                instant_views=("eye_level",))
    person = TrackObs(1, "person", (380, 250, 460, 580))
    seen = [([Obs("fall", (1,))], [person])] * 4
    for view, expected in (("eye_level", "high"), ("looking_down", "review"), ("unknown", "review")):
        eng = RuleEngine([fall], {"cam": CameraGeometry(view=view)}, (time(22, 0), time(6, 0)), TamperConfig())
        assert [e.severity for e in run(eng, seen)] == [expected], view
    # a camera with no zones.yaml entry at all is "unknown"
    assert [e.severity for e in run(engine(fall), seen)] == ["review"]


def test_the_shipped_fall_rule_is_review_unless_eye_level(tmp_path):
    from homeguard.config import CONFIG_DIR
    from homeguard.events.rules import ConfigError, load_rules
    rules, geometry, *_ = load_rules()
    fall = next(r for r in rules if r.id == "fall")
    assert fall.review and fall.instant_views == ("eye_level",) and fall.severity == "high"
    assert all(g.view != "eye_level" for g in geometry.values())    # no example camera is marked
    for path in (CONFIG_DIR / "eval" / "meva_rules.yaml",):          # the eval scripts' copy of the shipped rules
        rules, *_ = load_rules(path, CONFIG_DIR / "eval" / "no_zones.yaml")
        assert next(r for r in rules if r.id == "fall").instant_views == ("eye_level",)
    bad = tmp_path / "zones.yaml"
    bad.write_text("cameras:\n  hall:\n    view: sideways\n")
    with pytest.raises(ConfigError):
        load_rules(None, bad)


def test_doctor_says_where_fall_alerts_go():
    from homeguard.setup_check import review_route_lines
    fall = Rule("fall", "action", "*", action="fall", severity="high", review=True, instant_views=("eye_level",))
    lines = review_route_lines([fall], {"hall": CameraGeometry(view="eye_level")}, ["hall", "yard"])
    assert lines == ["fall: phone alert on hall; review list only on yard (set view: eye_level for a camera in "
                     "zones.yaml to get phone alerts there)"]
