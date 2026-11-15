"""Synthetic scenarios for the recall suite: each one is a short scene the shipped rules should (or should not) fire on.

A POSITIVE scenario is the event itself (a 6-15 s squat at the door, a climb, a fall, a bike taken), with the
seconds in which an alert counts as correct. A CONTROL is the look-alike the rule must ignore (tying a shoe,
sitting on a bench, climbing stairs, lying down slowly, walking past a bike). Every scenario is drawn many times
with random camera tilt, person size, viewing angle, timing and keypoint noise (seeded, so reruns match).
Used by scripts/recall_suite.py and tests/test_recall_suite.py.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from homeguard.config import REPO_ROOT
from homeguard.evaluation import DAY_START
from homeguard.events.rules import RuleEngine
from homeguard.replay import replay
from homeguard.synth import BEND, LYING, REACH, SIT, SQUAT, STAND, Pose, Scene, View, hold, move, skeleton, walk
from homeguard.vision.actions import Person


@dataclass
class Scenario:
    name: str
    rule: str                                # rule id in configs/rules.yaml
    positive: bool
    scene: Scene
    window: tuple[float, float] | None       # positives: an alert inside counts as found
    seats: list | None = None                # [time, x1, y1, x2, y2] rows known to the seat map
    note: str = ""
    furniture: list | None = None            # same rows: beds / couches known to the furniture map


def random_view(rng: np.random.Generator, foot_y: float = 600.0) -> View:
    return View(x=float(rng.uniform(150, 350)), foot_y=foot_y, scale=float(rng.uniform(0.6, 1.3)),
                yaw_deg=float(rng.uniform(0, 60)), tilt_deg=float(rng.uniform(0, 40)),
                noise_px=float(rng.uniform(1.0, 3.0)), rng=rng)


# ---- crouch -------------------------------------------------------------------------------------

def crouch_at_door(rng, hold_s=None, hidden_ankles=None, name="squat_at_door") -> Scenario:
    s, v = Scene(name), random_view(rng)
    walk(s, v, v.x + 250, 3.0)
    t0 = s.t
    move(s, v, STAND, SQUAT, 0.8)
    if hidden_ankles if hidden_ankles is not None else rng.random() < 0.5:
        v.ankle_conf = 0.1  # seen from above, the body hides the feet (the real dev crouch)
    hold(s, v, SQUAT, hold_s if hold_s is not None else float(rng.uniform(6, 15)))
    t1 = s.t
    v.ankle_conf = 0.9
    move(s, v, SQUAT, STAND, 0.8)
    walk(s, v, v.x + 200, 2.0)
    return Scenario(name, "crouching_at_door", True, s, (t0, t1 + 1.0))


def tie_shoe(rng) -> Scenario:
    sc = crouch_at_door(rng, hold_s=float(rng.uniform(1.5, 3.5)), name="tie_shoe_2-3s")
    return replace(sc, positive=False, window=None)


def waist_bend(rng) -> Scenario:
    s, v = Scene("waist_bend_8s"), random_view(rng)
    walk(s, v, v.x + 250, 3.0)
    move(s, v, STAND, BEND, 0.8)
    hold(s, v, BEND, 8.0)
    move(s, v, BEND, STAND, 0.8)
    walk(s, v, v.x + 200, 2.0)
    return Scenario("waist_bend_8s", "crouching_at_door", False, s, None)


def sit(rng, seat_known: bool) -> Scenario:
    name = "sit_on_known_seat" if seat_known else "sit_on_seat_detector_missed"
    s, v = Scene(name), random_view(rng)
    walk(s, v, v.x + 250, 3.0)
    move(s, v, STAND, SIT, 1.0)
    hold(s, v, SIT, float(rng.uniform(15, 30)))
    move(s, v, SIT, STAND, 1.0)
    walk(s, v, v.x + 200, 2.0)
    hips = skeleton(SIT, replace(v, noise_px=0.0)).kps[11:13, :2].mean(0)
    w = 70 * v.scale
    seats = [[0.0, hips[0] - w, hips[1] - 0.4 * w, hips[0] + w, hips[1] + 0.8 * w]] if seat_known else None
    return Scenario(name, "crouching_at_door", False, s, None, seats,
                    "" if seat_known else "the seat map is the only thing that tells sitting from squatting here")


# ---- fall ---------------------------------------------------------------------------------------

def fall(rng, toward_camera: bool = False) -> Scenario:
    name = "fall_toward_camera" if toward_camera else "fall_sideways"
    s, v = Scene(name), random_view(rng)
    walk(s, v, v.x + 250, 2.0)
    down = Pose(pitch=0.25, arm_deg=40) if toward_camera else replace(LYING, roll_deg=float(rng.choice([-1, 1]) * rng.uniform(75, 95)))
    t0 = s.t
    move(s, v, STAND, down, float(rng.uniform(0.4, 1.0)))
    hold(s, v, down, float(rng.uniform(5, 15)))
    return Scenario(name, "fall", True, s, (t0, t0 + 6.0),
                    note="along the view axis the box gets short, not wide" if toward_camera else "")


def lie_down_slowly(rng) -> Scenario:
    s, v = Scene("lie_down_slowly"), random_view(rng)
    walk(s, v, v.x + 250, 2.0)
    move(s, v, STAND, SIT, 1.5)
    lying = replace(LYING, roll_deg=float(rng.choice([-1, 1]) * 88))
    move(s, v, SIT, lying, 3.0)
    hold(s, v, lying, 10.0)
    return Scenario("lie_down_slowly", "fall", False, s, None, note="someone lying down on purpose (a lawn, a bench); used to design the head-drop condition, so not evidence")


def _lying_box(sc: Scenario, seconds: float = 3.0) -> np.ndarray:
    """Union of the person's boxes over the scene's last `seconds` (they lie still by then)."""
    end = sc.scene.t - seconds
    boxes = np.array([box for f in sc.scene.frames if f.t >= end for _, box, _ in (f.people or [])], np.float32)
    return np.concatenate([boxes[:, :2].min(0), boxes[:, 2:].max(0)])


def lie_down_on_bed(rng) -> Scenario:
    """The slow lie-down, with a bed under the body that the seat scan found (a bed box 30 % larger than the body)."""
    sc = replace(lie_down_slowly(rng), name="lie_down_on_bed", note="")
    x1, y1, x2, y2 = _lying_box(sc)
    mx, my = 0.15 * (x2 - x1), 0.4 * (y2 - y1)
    return replace(sc, furniture=[[0.0, x1 - mx, y1 - my, x2 + mx, y2 + my]])


def fall_beside_bed(rng) -> Scenario:
    """A real fall onto the floor right next to a known bed: must still alert (the bed ends where the body begins)."""
    sc = replace(fall(rng), name="fall_beside_bed")
    x1, y1, x2, y2 = _lying_box(sc)
    w = x2 - x1
    bed = [x2 + 0.05 * w, y1 - w * 0.3, x2 + 1.6 * w, y2] if rng.random() < 0.5 else [x1 - 1.6 * w, y1 - w * 0.3, x1 - 0.05 * w, y2]
    return replace(sc, furniture=[[0.0, *bed]])


def fall_onto_bed(rng) -> Scenario:
    """A fall that ends ON a known bed or sofa (fainting onto it). Not alerted by design: furniture: auto."""
    sc = replace(fall(rng), name="fall_onto_bed")
    x1, y1, x2, y2 = _lying_box(sc)
    mx, my = 0.15 * (x2 - x1), 0.4 * (y2 - y1)
    return replace(sc, furniture=[[0.0, x1 - mx, y1 - my, x2 + mx, y2 + my]])


def sit_down(rng) -> Scenario:
    s, v = Scene("sit_down"), random_view(rng)
    walk(s, v, v.x + 250, 2.0)
    move(s, v, STAND, SIT, 0.8)
    hold(s, v, SIT, 10.0)
    return Scenario("sit_down", "fall", False, s, None)


def bend_to_pick_up(rng) -> Scenario:
    s, v = Scene("bend_to_pick_up"), random_view(rng)
    walk(s, v, v.x + 250, 2.0)
    move(s, v, STAND, BEND, 0.5)
    hold(s, v, BEND, 3.0)
    move(s, v, BEND, STAND, 0.5)
    walk(s, v, v.x + 200, 2.0)
    return Scenario("bend_to_pick_up", "fall", False, s, None)


# ---- climb --------------------------------------------------------------------------------------

def climb(rng) -> Scenario:
    s, v = Scene("climb_gate"), random_view(rng, foot_y=650.0)
    walk(s, v, v.x + 250, 2.0)
    move(s, v, STAND, REACH, 0.5)
    t0 = s.t
    seconds = float(rng.uniform(1.5, 3.0))
    move(s, v, REACH, REACH, seconds, rise_px=300 * float(rng.uniform(1.0, 1.6)))
    t1 = s.t
    for _ in range(20):
        s.frame([])  # over the top, out of view
    return Scenario("climb_gate", "climbing", True, s, (t0, t1 + 1.0))


def stairs(rng) -> Scenario:
    s, v = Scene("walk_up_stairs"), random_view(rng, foot_y=650.0)
    walk(s, v, v.x + 150, 2.0)
    n = 30
    for i in range(n):  # 3 s, feet rise one body height, arms swing low
        v.foot_y -= 300 * v.scale / n
        v.x += 3
        s.frame([skeleton(replace(STAND, arm_deg=10 + 15 * np.sin(i * 1.3)), v)])
    return Scenario("walk_up_stairs", "climbing", False, s, None)


def reach_up(rng) -> Scenario:
    s, v = Scene("reach_up_shelf"), random_view(rng)
    walk(s, v, v.x + 250, 2.0)
    move(s, v, STAND, REACH, 0.5)
    hold(s, v, REACH, 6.0)
    return Scenario("reach_up_shelf", "climbing", False, s, None)


def jump(rng) -> Scenario:
    s, v = Scene("jump_hands_up"), random_view(rng)
    walk(s, v, v.x + 250, 2.0)
    for _ in range(3):
        move(s, v, STAND, REACH, 0.3, rise_px=100)
        move(s, v, REACH, STAND, 0.3, rise_px=-100)
        hold(s, v, STAND, 0.5)
    return Scenario("jump_hands_up", "climbing", False, s, None)


# ---- bike ---------------------------------------------------------------------------------------

BIKE_ID, OTHER_BIKE_ID = 50, 51


def bike_box(x: float, foot_y: float, scale: float) -> tuple:
    return (x - 80 * scale, foot_y - 100 * scale, x + 80 * scale, foot_y)


def _parked_bike(rng) -> tuple[Scene, View, float, float, float]:
    """A bike parked for 35-60 s with nobody around, then a person walks up to it."""
    scale = float(rng.uniform(0.6, 1.3))
    bx, by = float(rng.uniform(700, 1000)), 600.0
    s = Scene("bike")
    for _ in range(round(float(rng.uniform(35, 60)) * s.fps)):
        s.frame([], [(BIKE_ID, "bicycle", bike_box(bx, by, scale))])
    v = View(x=100.0, foot_y=by + 5, scale=scale, yaw_deg=float(rng.uniform(0, 60)), tilt_deg=float(rng.uniform(0, 40)),
             noise_px=float(rng.uniform(1.0, 3.0)), rng=rng)
    walk(s, v, bx - 70 * scale, 4.0, objects=[(BIKE_ID, "bicycle", bike_box(bx, by, scale))])
    return s, v, bx, by, scale


def bike_ridden_off(rng) -> Scenario:
    s, v, bx, by, scale = _parked_bike(rng)
    hold(s, v, BEND, float(rng.uniform(3, 6)), objects=[(BIKE_ID, "bicycle", bike_box(bx, by, scale))])
    t0 = s.t
    start = v.x
    n = 30
    for i in range(n):  # the person and the bike leave together, 350 px in 3 s
        dx = 350 * scale * (i + 1) / n
        v.x = start + dx
        s.frame([skeleton(STAND, v)], [(BIKE_ID, "bicycle", bike_box(bx + dx, by, scale))])
    s.name = "bike_ridden_off"
    return Scenario(s.name, "bike_moved", True, s, (t0, t0 + 4.0))


def bike_carried_off_lost(rng) -> Scenario:
    """The detector loses the bike the moment it is lifted; only the 'gone' branch can catch this."""
    s, v, bx, by, scale = _parked_bike(rng)
    hold(s, v, BEND, float(rng.uniform(3, 6)), objects=[(BIKE_ID, "bicycle", bike_box(bx, by, scale))])
    t0 = s.t
    walk(s, v, v.x + 500 * scale, 4.0)
    for _ in range(80):
        s.frame([])
    s.name = "bike_carried_off_detector_lost_it"
    return Scenario(s.name, "bike_moved", True, s, (t0, t0 + 15.0))


def bike_walk_past(rng) -> Scenario:
    s, v, bx, by, scale = _parked_bike(rng)
    v.foot_y = by + 160 * scale  # a lane in front of the bike, never touching it
    walk(s, v, bx + 400, 5.0, objects=[(BIKE_ID, "bicycle", bike_box(bx, by, scale))])
    hold(s, v, STAND, 1.0, objects=[(BIKE_ID, "bicycle", bike_box(bx, by, scale))])
    s.name = "walk_past_parked_bike"
    return Scenario(s.name, "bike_moved", False, s, None)


def bike_occluded(rng, new_id: bool = False) -> Scenario:
    """A stranger stands in front of the bike; the detector loses it for 6-8 s, then sees it again where it was.
    The false alert of the last held-out run (G638): 'gone' was judged while the bike was only hidden."""
    s, v, bx, by, scale = _parked_bike(rng)
    hold(s, v, STAND, 3.0, objects=[(BIKE_ID, "bicycle", bike_box(bx, by, scale))])
    hold(s, v, STAND, float(rng.uniform(6, 8)))
    back = OTHER_BIKE_ID if new_id else BIKE_ID
    hold(s, v, STAND, 2.0, objects=[(back, "bicycle", bike_box(bx, by, scale))])
    walk(s, v, 100.0, 4.0, objects=[(back, "bicycle", bike_box(bx, by, scale))])
    hold(s, v, STAND, 10.0, objects=[(back, "bicycle", bike_box(bx, by, scale))])
    s.name = "bike_hidden_by_person" + ("_new_id" if new_id else "")
    return Scenario(s.name, "bike_moved", False, s, None)


# ---- look-alikes found on real footage on 2026-11-15, and the vandalism rule -------------------------------------

LEGS = (13, 14, 15, 16)   # knees and ankles
CAR_ID = 60


def arms_up_legs_hidden(rng) -> Scenario:
    """A person stands with both arms raised; someone walks in front, so for 2-4 s the detector's box ends just
    below the hips and the leg keypoints lose their confidence. Nothing went up. (MEVA dev, bus-station corridor:
    the box bottom jumped up by 0.6 body heights in 0.2 s and the old rule read that as feet rising.)"""
    s, v = Scene("arms_up_legs_hidden"), random_view(rng)
    walk(s, v, v.x + 250, 2.0)
    move(s, v, STAND, REACH, 0.5)
    hold(s, v, REACH, 2.0)
    for _ in range(round(float(rng.uniform(2.0, 4.0)) * s.fps)):
        p = skeleton(REACH, v)
        kps, box = p.kps.copy(), p.box.copy()
        box[3] = kps[[11, 12], 1].mean() + 0.08 * (box[3] - box[1])   # the box now ends just under the hips
        kps[list(LEGS), 2] = rng.uniform(0.03, 0.15, 4)
        s.frame([Person(1, box, kps)])
    hold(s, v, REACH, 2.0)
    return Scenario("arms_up_legs_hidden", "climbing", False, s, None)


def stand_up_and_stretch(rng) -> Scenario:
    """Squat down, then stand up and stretch both arms over the head: the hips rise fast with the hands up, the
    feet stay on the ground. (Why the climbing rule must not look at the hips alone.)"""
    s, v = Scene("stand_up_and_stretch"), random_view(rng)
    walk(s, v, v.x + 250, 2.0)
    move(s, v, STAND, SQUAT, 1.0)
    hold(s, v, SQUAT, 1.0)
    move(s, v, SQUAT, REACH, float(rng.uniform(0.5, 0.9)))
    hold(s, v, REACH, 3.0)
    return Scenario("stand_up_and_stretch", "climbing", False, s, None)


def _car_box(v: View, width: float = 520.0, height: float = 260.0) -> tuple:
    """A car behind the person: its bottom edge is a little above the person's feet (the person is nearer)."""
    return (v.x - width / 2 * v.scale, v.foot_y - (height + 10) * v.scale, v.x + width / 2 * v.scale, v.foot_y - 10 * v.scale)


def hit_parked_car(rng) -> Scenario:
    """The vandalism event: a person stands at a parked car and strikes it again and again for 2-4 s (the hands
    move more than 3 body heights a second, on the car). Feet on the ground, head above the roof."""
    s, v = Scene("hit_parked_car"), random_view(rng)
    v.x += 250 * v.scale
    car = [(CAR_ID, "car", _car_box(v))]
    v.x -= 250 * v.scale
    walk(s, v, v.x + 250 * v.scale, 2.0, objects=car)
    hold(s, v, STAND, 1.0, objects=car)
    t0 = s.t
    for i in range(round(float(rng.uniform(2.0, 4.0)) * s.fps)):
        s.frame([skeleton(replace(STAND, arm_deg=20 if i % 2 else 80), v)], car)
    t1 = s.t
    hold(s, v, STAND, 2.0, objects=car)
    return Scenario("hit_parked_car", "vandalism", True, s, (t0, t1 + 1.0))


def _person_in_car(v: View, car: tuple, arm_deg: float, rng) -> Person:
    """Head, shoulders and arms of someone sitting in the car, as a detector sees them through the glass: a small
    box in the window area, no hips or legs."""
    seat = View(x=0.0, foot_y=0.0, scale=0.45 * v.scale, yaw_deg=v.yaw_deg, noise_px=v.noise_px, rng=v.rng)
    p = skeleton(replace(STAND, arm_deg=arm_deg), seat)
    kps = p.kps.copy()
    upper = [i for i in range(11)]                       # nose, eyes, ears, shoulders, elbows, wrists
    kps[11:, 2] = rng.uniform(0.02, 0.1, 6)             # hips, knees, ankles: hidden by the car body
    centre = np.array([(car[0] + car[2]) / 2, car[1] + 0.42 * (car[3] - car[1])])
    kps[:, :2] += centre - kps[upper, :2].mean(0)
    pad = 6 * v.scale
    box = np.array([kps[upper, 0].min() - pad, kps[upper, 1].min() - pad, kps[upper, 0].max() + pad, kps[upper, 1].max() + pad], np.float32)
    return Person(1, box, kps)


def driver_in_moving_car(rng) -> Scenario:
    """A car drives through the view and the detector finds the DRIVER through the windscreen. The hands move
    with the car, fast in the picture and "on a vehicle". (MEVA test, 2026-11-15: a false vandalism alert.)"""
    s, v = Scene("driver_in_moving_car"), random_view(rng)
    speed = float(rng.uniform(250, 450)) * v.scale       # pixels per second
    v.x = 200.0
    for _ in range(round(float(rng.uniform(2.5, 4.0)) * s.fps)):
        v.x += speed / s.fps
        car = _car_box(v)
        s.frame([_person_in_car(v, car, 60, rng)], [(CAR_ID, "car", car)])
    return Scenario("driver_in_moving_car", "vandalism", False, s, None)


def passenger_waving_in_parked_car(rng) -> Scenario:
    """Someone sits in a parked car and moves their hands fast (talking, waving): inside the car, not at it."""
    s, v = Scene("passenger_waving_in_parked_car"), random_view(rng)
    car = _car_box(v)
    for i in range(round(float(rng.uniform(4.0, 6.0)) * s.fps)):
        s.frame([_person_in_car(v, car, 30 if i % 2 else 120, rng)], [(CAR_ID, "car", car)])
    return Scenario("passenger_waving_in_parked_car", "vandalism", False, s, None)


SCENARIOS = [crouch_at_door, tie_shoe, waist_bend, lambda r: sit(r, True), lambda r: sit(r, False),
             fall, lambda r: fall(r, True), lie_down_slowly, sit_down, bend_to_pick_up,
             climb, stairs, reach_up, jump,
             bike_ridden_off, bike_carried_off_lost, bike_walk_past, bike_occluded, lambda r: bike_occluded(r, True),
             # Added 2026-11-08 (furniture zones); at the end so the earlier scenarios keep their random seeds.
             lie_down_on_bed, fall_beside_bed, fall_onto_bed]
# Written 2026-11-15, NOT yet in SCENARIOS: with today's rules arms_up_legs_hidden fires 20/20 and the two
# in-car look-alikes 20/20 (they reproduce the two false alerts), and hit_parked_car is found only 8/20. They join
# the suite and the selftest together with the rule fixes (step C, in progress).
PENDING_SCENARIOS = [arms_up_legs_hidden, stand_up_and_stretch, hit_parked_car, driver_in_moving_car,
                     passenger_waving_in_parked_car]


def draw_all(variants: int, seed: int = 0) -> list[Scenario]:
    out = []
    for k, make in enumerate(SCENARIOS):
        for i in range(variants):
            out.append(make(np.random.default_rng(seed * 100003 + k * 1009 + i)))
    return out


RULES = REPO_ROOT / "configs" / "rules.yaml"
ZONES = REPO_ROOT / "configs" / "eval" / "recall_zones.yaml"


def run_scenario(sc: Scenario, monitor_args: dict | None = None, rules_path=None) -> list:
    """Alerts of the scenario's rule: the shipped rules, a fresh engine and monitor, the scene starting at noon."""
    from homeguard.vision.actions import ActionMonitor
    engine = RuleEngine.from_config(rules_path or RULES, ZONES)
    fired = replay(sc.scene.cache(), "replay", engine, ActionMonitor(None, **(monitor_args or {})), DAY_START, sc.seats,
                   sc.furniture)
    return [f for f in fired if f.rule_id == sc.rule]


def found(sc: Scenario, fired: list) -> bool:
    """Positives: an alert inside the window. Controls: any alert at all (a false alarm)."""
    return any(sc.window[0] <= f.t <= sc.window[1] for f in fired) if sc.positive else bool(fired)


# ---- homeguard selftest --recall ---------------------------------------------------------------------

KNOWN_LIMITS = {"fall_toward_camera": "a fall along the camera's view axis keeps the box tall: missed by design",
                "fall_onto_bed": "ends lying ON a bed/sofa: not alerted when the fall rule has furniture: auto"}
MIN_RECALL = 0.6


def selftest(variants: int = 10, seed: int = 0, rules_path=None) -> tuple[bool, list[dict]]:
    """Synthetic evidence only: the rules in configs/rules.yaml fire on their events and stay quiet on look-alikes.
    Checks the rule logic and timing on this machine (no camera, no GPU, no learned models); it says nothing about
    how well the detector and pose model see real people. Runs on a COPY of your rules in which the tested rules
    watch the test camera, so a rule pointed at your own camera ids is still tested with your thresholds."""
    import tempfile

    import yaml
    data = yaml.safe_load(Path(rules_path or RULES).read_text())
    tested = {sc_rule for sc_rule in ("crouching_at_door", "climbing", "fall", "bike_moved")}
    present = {r["id"] for r in data.get("rules", [])}
    # Keep only the tested rules: the others are not scored here, and their zones live on the user's cameras,
    # which the test zones file does not have (found by the fresh-clone test: selftest crashed right after init).
    data["rules"] = [r for r in data.get("rules", []) if r["id"] in tested]
    for r in data["rules"]:
        r["camera"] = "replay"
        r.pop("exclude_zones", None)  # the user's zones are not drawn on the test camera
    # A fall onto a bed is a known limit only when the user turned on furniture: auto; otherwise it must alert.
    fall_rule = next((r for r in data["rules"] if r["id"] == "fall"), {})
    limits = dict(KNOWN_LIMITS)
    if fall_rule.get("furniture") not in ("auto", True):
        limits.pop("fall_onto_bed")
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(data, f)
    copy = Path(f.name)
    rows: dict[str, dict] = {}
    for rule in sorted(tested - present):
        rows[rule] = {"rule": rule, "scenario": "-", "kind": "event", "n": 0, "fired": 0, "result": "FAIL (rule missing)"}
    for sc in draw_all(variants, seed):
        if sc.rule not in present:
            continue
        r = rows.setdefault(sc.name, {"rule": sc.rule, "scenario": sc.name, "kind": "event" if sc.positive else "look-alike",
                                      "n": 0, "fired": 0})
        r["n"] += 1
        r["fired"] += found(sc, run_scenario(sc, rules_path=copy))
    copy.unlink(missing_ok=True)
    ok = True
    for r in rows.values():
        if "result" in r:
            ok = False
        elif r["scenario"] in limits:
            r["result"] = "known limit"
        elif r["kind"] == "event":
            r["result"] = "PASS" if r["fired"] / r["n"] >= MIN_RECALL else "FAIL"
        else:
            r["result"] = "PASS" if r["fired"] == 0 else "FAIL"
        ok &= not r["result"].startswith("FAIL")
    return ok, list(rows.values())
