"""Semi-synthetic recall scenarios: REAL tracks and skeletons from the MEVA dev cache, edited into the event.

Synthetic stick figures have clean keypoints. Real ones jitter, lose joints and come with detector boxes that
breathe. Here the people and bikes are real (dev split only: 2018-03-07, already tuned on, never test or fresh
days), and only the event is made up:
- fall:   a real walking person's frames keep playing, rotated about the feet by ~85 degrees within 0.4-1 s;
- climb:  real frames lifted by 1-1.6 body heights over 1.5-3 s, wrists and elbows moved above the head;
- crouch: the one real squat found on dev (G340 track 29, 1.6 s) re-timed: its bottom frames (box within
          10 % of its lowest) played back and forth to last 6-12 s. One person only, so this is weak evidence of anything but timing;
- bike:   a real parked bicycle track, a real person moved next to it, then both leave together (ridden off),
          or the bike vanishes (lost by the detector while carried), or a control where the person only hides it.
Added 2026-11-15 for two false alerts seen on real footage (the clip of the first one is not used as a source):
- arms up, legs hidden: a real person in place, wrists and elbows moved above the head, then for 2-4 s the box cut
          just under the hips and the leg keypoints' confidence taken away (a passer-by in front): must NOT be a climb;
- at a car: a real parked car track from dev; the real person stands at it and their wrists strike it (vandalism
          event), or only their head, shoulders and arms are kept, shrunk and put in the car's window area, with
          a parked car (hands waving) or a real MOVING car track (the driver): must NOT be vandalism.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from homeguard import eval_models
from homeguard.config import CONFIG_DIR, data_dir, load_yaml
from homeguard.recall_scenarios import BIKE_ID, CAR_ID, LEGS, Scenario, found, run_scenario
from homeguard.replay import load_cache
from homeguard.synth import Scene
from homeguard.vision.actions import Person, body_height, upright

DEV = ("dev_seen", "dev_labelled")
REAL_CROUCH = ("2018-03-07.16-55-00.17-00-00.bus.G340", 29, 90.8, 92.4)  # configs/eval/meva_crouch_labels.yaml
FALSE_CLIMB_CLIP = "2018-03-07.17-00-00.17-05-00.bus.G508"   # where the false climbing alert was: not a source


@dataclass
class Walker:
    clip: str
    width: int
    height: int
    frames: list[tuple[np.ndarray, np.ndarray]]  # (box, keypoints) at 10 fps


def dev_stems() -> list[str]:
    splits = load_yaml(CONFIG_DIR / "eval" / "meva_splits.yaml")
    return [c["stem"] for k in DEV for c in splits[k]]


def find_sources(max_walkers: int = 30) -> tuple[list[Walker], list[tuple], list]:
    """Upright people (3 s, mostly upright, >= 80 px tall), parked bicycles (still for 40 s), the real squat."""
    walkers, bikes, crouch = [], [], []
    for stem in dev_stems():
        cache = load_cache(eval_models.cache_dir("meva") / f"{stem}.pkl.gz")
        per_track: dict[int, list] = {}
        for f in cache.frames:
            for tid, box, kps in f.people or []:
                per_track.setdefault(tid, []).append((f.t, np.asarray(box), np.asarray(kps)))
        for tid, seq in per_track.items():
            for s in range(0, len(seq) - 30, 30):
                part = seq[s:s + 30]
                if part[-1][0] - part[0][0] > 3.2:
                    continue  # gaps in the track
                people = [Person(tid, b, k) for _, b, k in part]
                if np.mean([upright(p) for p in people]) >= 0.8 and min(body_height(p) for p in people) >= 80:
                    walkers.append(Walker(stem, cache.width, cache.height, [(b, k) for _, b, k in part]))
                    break
            if stem == REAL_CROUCH[0] and tid == REAL_CROUCH[1]:
                crouch = [(t, b, k) for t, b, k in seq if REAL_CROUCH[2] - 3.0 <= t <= REAL_CROUCH[3] + 2.0]
        bike_tracks: dict[int, list] = {}
        for f in cache.frames:
            for tid, name, box in f.tracks:
                if name == "bicycle":
                    bike_tracks.setdefault(tid, []).append(np.asarray(box, np.float32))
        for tid, boxes in bike_tracks.items():
            b = np.array(boxes)
            if len(b) >= 400:
                bottoms = np.c_[(b[:, 0] + b[:, 2]) / 2 / cache.width, b[:, 3] / cache.height]
                if np.abs(bottoms[:400] - bottoms[0]).max() < 0.02:
                    bikes.append((stem, cache.width, cache.height, b[:400]))
    rng = np.random.default_rng(0)
    rng.shuffle(walkers)
    return walkers[:max_walkers], bikes, crouch


def _rotate(points: np.ndarray, centre: np.ndarray, degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (points - centre) @ r.T + centre


def _box_of(points: np.ndarray, pad: float) -> np.ndarray:
    return np.array([points[:, 0].min() - pad, points[:, 1].min() - pad, points[:, 0].max() + pad, points[:, 1].max() + pad / 2], np.float32)


def _frames_in_place(w: Walker, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """n frames of the walker's real jitter, all shifted so the feet stay where the segment ended."""
    end_box = w.frames[-1][0]
    foot = np.array([(end_box[0] + end_box[2]) / 2, end_box[3]])
    out = []
    for i in range(n):
        box, kps = w.frames[(len(w.frames) - 1 - i % len(w.frames)) if (i // len(w.frames)) % 2 == 0 else i % len(w.frames)]
        shift = foot - np.array([(box[0] + box[2]) / 2, box[3]])
        k = kps.copy()
        k[:, :2] += shift
        out.append((box + np.r_[shift, shift], k))
    return out


def _scene(name: str, w: Walker) -> Scene:
    s = Scene(name, w.width, w.height)
    for box, kps in w.frames:  # the real 3 s first: the track is seen upright, as the rules need
        s.frame([Person(1, box.astype(np.float32), kps.astype(np.float32))])
    return s


def semi_fall(w: Walker, rng) -> Scenario:
    s = _scene("real_walker_falls", w)
    t0, fall_s, sign = s.t, float(rng.uniform(0.4, 1.0)), float(rng.choice([-1, 1]))
    for i, (box, kps) in enumerate(_frames_in_place(w, round((fall_s + 8.0) * 10))):
        angle = sign * 85.0 * min(1.0, (i + 1) / (fall_s * 10))
        foot = np.array([(box[0] + box[2]) / 2, box[3]])
        k = kps.copy()
        k[:, :2] = _rotate(kps[:, :2], foot, angle)
        corners = _rotate(np.array([[box[0], box[1]], [box[2], box[1]], [box[0], box[3]], [box[2], box[3]]]), foot, angle)
        s.frame([Person(1, _box_of(corners, 0.0), k.astype(np.float32))])
    return Scenario("real_walker_falls", "fall", True, s, (t0, t0 + fall_s + 6.0), note=w.clip.split(".")[-1])


def semi_climb(w: Walker, rng) -> Scenario:
    s = _scene("real_walker_climbs", w)
    t0, climb_s = s.t, float(rng.uniform(1.5, 3.0))
    h = body_height(Person(1, w.frames[-1][0], w.frames[-1][1]))
    rise = h * float(rng.uniform(1.0, 1.6))
    n = round(climb_s * 10)
    for i, (box, kps) in enumerate(_frames_in_place(w, n)):
        k = kps.copy()
        lift = rise * (i + 1) / n
        k[:, 1] -= lift
        nose = k[0, :2] if k[0, 2] >= 0.3 else k[5:7, :2].mean(0) - [0, 0.15 * h]
        for side, (elbow, wrist) in enumerate(((7, 9), (8, 10))):
            dx = (-1) ** side * 0.08 * h
            k[elbow, :2] = nose + [dx, -0.15 * h] + rng.normal(0, 2, 2)
            k[wrist, :2] = nose + [dx, -0.35 * h] + rng.normal(0, 2, 2)
            k[[elbow, wrist], 2] = np.maximum(k[[elbow, wrist], 2], 0.5)
        b = box.copy()
        b[[1, 3]] -= lift
        b[1] = min(b[1], k[[9, 10], 1].min() - 5)
        s.frame([Person(1, b, k.astype(np.float32))])
    t1 = s.t
    for _ in range(20):
        s.frame([])
    return Scenario("real_walker_climbs", "climbing", True, s, (t0, t1 + 1.0), note=w.clip.split(".")[-1])


def semi_crouch(crouch: list, hold_s: float, width: int = 1920, height: int = 1080) -> Scenario:
    """The real dev squat, its low part played back and forth for hold_s seconds."""
    positive = hold_s >= 5.0
    name = "real_squat_retimed_6-12s" if positive else "real_squat_retimed_2-3s"
    s = Scene(name, width, height)
    # Holding a squat = staying at its bottom. The bottom is picked by box height alone (within 10 % of the
    # lowest), never by the rule's own answer; the labelled 1.6 s also holds the way down and back up.
    heights = np.array([b[3] - b[1] for _, b, _ in crouch])
    bottom = [i for i, h in enumerate(heights) if h <= 1.1 * heights.min()]
    first, last = bottom[0], bottom[-1]
    before = [(b, k) for _, b, k in crouch[:first]]
    low = [(b, k) for _, b, k in crouch[first:last + 1]]
    after = [(b, k) for _, b, k in crouch[last + 1:]]
    for b, k in before:
        s.frame([Person(1, b.astype(np.float32), k.astype(np.float32))])
    t0 = s.t
    loop = low + low[::-1]
    for i in range(round(hold_s * 10)):
        b, k = loop[i % len(loop)]
        s.frame([Person(1, b.astype(np.float32), k.astype(np.float32))])
    t1 = s.t
    for b, k in after:
        s.frame([Person(1, b.astype(np.float32), k.astype(np.float32))])
    return Scenario(name, "crouching_at_door", positive, s, (t0, t1 + 1.0) if positive else None, note="one real squat (G340)")


def semi_bike(bike: tuple, w: Walker, rng, mode: str) -> Scenario:
    """mode: ridden_off | lost_while_carried | hidden (control: the person only stands in front of it for 6-8 s)."""
    stem, width, height, boxes = bike
    names = {"ridden_off": "real_bike_ridden_off", "lost_while_carried": "real_bike_lost_while_carried",
             "hidden": "real_bike_hidden_by_person"}
    s = Scene(names[mode], width, height)
    parked = list(boxes[:350])
    for b in parked:
        s.frame([], [(BIKE_ID, "bicycle", tuple(map(float, b)))])
    bike_box = parked[-1]
    target = np.array([bike_box[0] - 0.1 * (bike_box[2] - bike_box[0]), bike_box[3]])
    # The real person walks in: their own steps, shifted so the last one ends next to the bike.
    shift = target - np.array([(w.frames[-1][0][0] + w.frames[-1][0][2]) / 2, w.frames[-1][0][3]])
    scale = (bike_box[3] - bike_box[1]) * 1.7 / max(body_height(Person(1, w.frames[-1][0], w.frames[-1][1])), 1.0)

    def place(box, kps, extra=np.zeros(2)):
        foot = np.array([(w.frames[-1][0][0] + w.frames[-1][0][2]) / 2, w.frames[-1][0][3]])
        k = kps.copy()
        k[:, :2] = (kps[:, :2] - foot) * scale + foot + shift + extra
        b = np.r_[(box[:2] - foot) * scale + foot + shift + extra, (box[2:] - foot) * scale + foot + shift + extra]
        return Person(1, b.astype(np.float32), k.astype(np.float32))

    for i, (box, kps) in enumerate(w.frames):
        s.frame([place(box, kps)], [(BIKE_ID, "bicycle", tuple(map(float, parked[i % len(parked)])))])
    still = _frames_in_place(w, 200)
    handle = round(float(rng.uniform(3, 6)) * 10)
    for i in range(handle):
        s.frame([place(*still[i])], [(BIKE_ID, "bicycle", tuple(map(float, bike_box)))])
    t0 = s.t
    if mode == "ridden_off":
        away = 0.3 * width
        for i in range(30):
            dx = np.array([away * (i + 1) / 30, 0.0])
            s.frame([place(*still[handle + i], dx)], [(BIKE_ID, "bicycle", tuple(map(float, bike_box + np.r_[dx, dx])))])
        return Scenario(s.name, "bike_moved", True, s, (t0, t0 + 4.0), note=stem.split(".")[-1])
    if mode == "lost_while_carried":
        for i in range(40):
            s.frame([place(*still[handle + i], np.array([0.3 * width * (i + 1) / 40, 0.0]))])
        for _ in range(80):
            s.frame([])
        return Scenario(s.name, "bike_moved", True, s, (t0, t0 + 15.0), note=stem.split(".")[-1])
    hidden = round(float(rng.uniform(6, 8)) * 10)
    for i in range(hidden):
        s.frame([place(*still[handle + i])])
    for i in range(150):
        s.frame([place(*still[(handle + hidden + i) % len(still)])] if i < 40 else [],
                [(BIKE_ID, "bicycle", tuple(map(float, bike_box)))])
    return Scenario(s.name, "bike_moved", False, s, None, note=stem.split(".")[-1])


def find_cars(max_each: int = 6) -> tuple[list[tuple], list[tuple]]:
    """Real car tracks from the dev cache: PARKED (still for 30 s, at least 150 px wide) and MOVING (a 4 s stretch in
    which the box travels more than a fifth of the picture width). Each: (clip, width, height, boxes at 10 fps)."""
    parked, moving = [], []
    for stem in dev_stems():
        cache = load_cache(eval_models.cache_dir("meva") / f"{stem}.pkl.gz")
        tracks: dict[int, list] = {}
        for f in cache.frames:
            for tid, name, box in f.tracks:
                if name == "car":
                    tracks.setdefault(tid, []).append((f.t, np.asarray(box, np.float32)))
        took_parked = took_moving = False
        for seq in tracks.values():
            b = np.array([x[1] for x in seq])
            if len(b) < 40 or b[0, 2] - b[0, 0] < 150:
                continue
            cx = (b[:, 0] + b[:, 2]) / 2
            if not took_parked and len(b) >= 300 and np.abs(b[:300] - b[0]).max() < 0.02 * cache.width:
                parked.append((stem, cache.width, cache.height, b[:300]))
                took_parked = True
            for start in range(0, len(b) - 40, 10):
                gap = seq[start + 40][0] - seq[start][0]
                if not took_moving and gap < 4.3 and abs(cx[start + 40] - cx[start]) > 0.2 * cache.width:
                    moving.append((stem, cache.width, cache.height, b[start:start + 40]))
                    took_moving = True
    return parked[:max_each], moving[:max_each]


def _raise_arms(kps: np.ndarray, h: float, rng) -> np.ndarray:
    """The same edit as in semi_climb: elbows and wrists moved above the head."""
    k = kps.copy()
    nose = k[0, :2] if k[0, 2] >= 0.3 else k[5:7, :2].mean(0) - [0, 0.15 * h]
    for side, (elbow, wrist) in enumerate(((7, 9), (8, 10))):
        dx = (-1) ** side * 0.08 * h
        k[elbow, :2] = nose + [dx, -0.15 * h] + rng.normal(0, 2, 2)
        k[wrist, :2] = nose + [dx, -0.35 * h] + rng.normal(0, 2, 2)
        k[[elbow, wrist], 2] = np.maximum(k[[elbow, wrist], 2], 0.5)
    return k


def semi_arms_up_legs_hidden(w: Walker, rng) -> Scenario:
    # Only source frames in which the person's own legs are visible. The scene is rebuilt "in place" by lining the
    # frames up at the bottom of the box; a source frame whose legs are ALREADY hidden has its box ending at the
    # hips, so lining it up moves the hips of the built scene by half a body. With the accuracy models' skeletons one
    # source (a person in the G329 stairwell, legs hidden in its first frames) did exactly that and the look-alike
    # "fired" 1 of 28: an error of this construction, not a person who rose.
    legs = [(b, k) for b, k in w.frames if k[[15, 16], 2].min() >= 0.3]
    if len(legs) >= 10:
        w = Walker(w.clip, w.width, w.height, legs)
    s = _scene("real_person_arms_up_legs_hidden", w)
    h = body_height(Person(1, w.frames[-1][0], w.frames[-1][1]))
    hidden = round(float(rng.uniform(2.0, 4.0)) * 10)
    for i, (box, kps) in enumerate(_frames_in_place(w, 20 + hidden + 20)):
        k = _raise_arms(kps, h, rng)
        b = box.copy()
        b[1] = min(b[1], k[[9, 10], 1].min() - 5)
        if 20 <= i < 20 + hidden:      # a passer-by in front: no legs in the box, no confident leg keypoints
            hips = k[[11, 12], 1][k[[11, 12], 2] >= 0.3]
            b[3] = (hips.mean() if len(hips) else (b[1] + b[3]) / 2) + 0.08 * h
            k[list(LEGS), 2] = rng.uniform(0.03, 0.15, 4)
        s.frame([Person(1, b.astype(np.float32), k.astype(np.float32))])
    return Scenario(s.name, "climbing", False, s, None, note=w.clip.split(".")[-1])


def _place_at(w: Walker, target_foot: np.ndarray, height_px: float):
    """A function that moves one of the walker's frames so the feet stand at target_foot and the body is height_px tall."""
    ref_box = w.frames[-1][0]
    foot = np.array([(ref_box[0] + ref_box[2]) / 2, ref_box[3]])
    scale = height_px / max(float(ref_box[3] - ref_box[1]), 1.0)

    def place(box, kps):
        k = kps.copy()
        k[:, :2] = (kps[:, :2] - foot) * scale + target_foot
        b = np.r_[(box[:2] - foot) * scale + target_foot, (box[2:] - foot) * scale + target_foot]
        return b.astype(np.float32), k.astype(np.float32)
    return place


def semi_hit_parked_car(car: tuple, w: Walker, rng) -> Scenario:
    """The real person stands at the real parked car (feet on the ground just in front of it, head above its roof)
    and strikes it: the wrists jump between two points on the car body 10 times a second for 2-4 s."""
    stem, width, height, boxes = car
    s = Scene("real_person_hits_parked_car", width, height)
    cb = boxes[0]
    car_h = cb[3] - cb[1]
    place = _place_at(w, np.array([(cb[0] + cb[2]) / 2, cb[3] + 0.05 * car_h]), 1.25 * car_h)
    still = _frames_in_place(w, 100)
    for i in range(20):
        b, k = place(*still[i])
        s.frame([Person(1, b, k)], [(CAR_ID, "car", tuple(map(float, boxes[i % len(boxes)])))])
    t0 = s.t
    for i in range(round(float(rng.uniform(2.0, 4.0)) * 10)):
        b, k = place(*still[20 + i])
        chest = k[5:7, :2].mean(0)
        reach = np.array([0.3 * car_h, 0.0]) if i % 2 else np.array([0.05 * car_h, 0.45 * car_h])
        for side, wrist in enumerate((9, 10)):
            k[wrist, :2] = chest + reach + [0, 6 * side] + rng.normal(0, 2, 2)
            k[wrist, 2] = max(k[wrist, 2], 0.5)
        s.frame([Person(1, b, k)], [(CAR_ID, "car", tuple(map(float, boxes[(20 + i) % len(boxes)])))])
    t1 = s.t
    for i in range(20):
        b, k = place(*still[60 + i])
        s.frame([Person(1, b, k)], [(CAR_ID, "car", tuple(map(float, boxes[i % len(boxes)])))])
    return Scenario(s.name, "vandalism", True, s, (t0, t1 + 1.0), note=stem.split(".")[-1])


def semi_person_inside_car(car: tuple, w: Walker, rng, moving: bool) -> Scenario:
    """Head, shoulders and arms of the real person, shrunk and put in the window area of a real car track. Parked car:
    the hands wave fast. Moving car: nothing is edited, the person simply travels with the car (a driver)."""
    stem, width, height, boxes = car
    s = Scene("real_person_in_moving_car" if moving else "real_person_waving_in_parked_car", width, height)
    still = _frames_in_place(w, len(boxes))
    upper = list(range(11))
    for i, cb in enumerate(boxes):
        car_h, car_w = cb[3] - cb[1], cb[2] - cb[0]
        box, kps = still[i]
        k = kps.copy()
        seen = k[upper, 2] >= 0.3
        if not seen.any():
            seen = np.ones(len(upper), bool)
        span = max(float(np.ptp(k[upper, 1][seen])), 1.0)
        scale = 0.3 * car_h / span                                     # head-to-elbows fills ~30 % of the car's height
        centre = np.array([cb[0] + 0.55 * car_w, cb[1] + 0.42 * car_h])
        k[:, :2] = (k[:, :2] - k[upper, :2][seen].mean(0)) * scale + centre
        k[11:, 2] = rng.uniform(0.02, 0.1, 6)                         # hips and legs: hidden by the car body
        if not moving:                                                # waving: wrists jump 10 times a second
            sway = 0.12 * car_h * (1 if i % 2 else -1)
            k[[9, 10], 0] += sway
            k[[9, 10], 2] = np.maximum(k[[9, 10], 2], 0.5)
        pts = k[upper, :2][seen]
        b = np.array([pts[:, 0].min() - 4, pts[:, 1].min() - 4, pts[:, 0].max() + 4, pts[:, 1].max() + 4], np.float32)
        s.frame([Person(1, b, k.astype(np.float32))], [(CAR_ID, "car", tuple(map(float, cb)))])
    return Scenario(s.name, "vandalism", False, s, None, note=stem.split(".")[-1])


def semi_synthetic() -> list[dict]:
    walkers, bikes, crouch = find_sources()
    rng = np.random.default_rng(1)
    scenarios = [semi_fall(w, rng) for w in walkers] + [semi_climb(w, rng) for w in walkers]
    # 2026-11-15, with their own random stream so every earlier scenario keeps its draw.
    rng_new = np.random.default_rng(2)
    others = [w for w in walkers if w.clip != FALSE_CLIMB_CLIP]
    scenarios += [semi_arms_up_legs_hidden(w, rng_new) for w in others]
    parked_cars, moving_cars = find_cars()
    for i, car in enumerate(parked_cars):
        for j in range(5):
            w = others[(5 * i + j) % len(others)]
            scenarios += [semi_hit_parked_car(car, w, rng_new), semi_person_inside_car(car, w, rng_new, moving=False)]
    for i, car in enumerate(moving_cars):
        for j in range(5):
            scenarios.append(semi_person_inside_car(car, others[(5 * i + j + 2) % len(others)], rng_new, moving=True))
    if crouch:
        scenarios += [semi_crouch(crouch, float(h)) for h in rng.uniform(6, 12, 10)]
        scenarios += [semi_crouch(crouch, float(h)) for h in rng.uniform(2, 3, 10)]
    for i, bike in enumerate(bikes):
        for j in range(3):
            w = walkers[(3 * i + j) % len(walkers)]
            scenarios += [semi_bike(bike, w, rng, m) for m in ("ridden_off", "lost_while_carried", "hidden")]
    rows: dict[tuple, dict] = {}
    for sc in scenarios:
        r = rows.setdefault((sc.rule, sc.name), {"rule": sc.rule, "scenario": sc.name, "evidence": "semi-synthetic",
                                                 "kind": "event" if sc.positive else "look-alike", "n": 0, "fired": 0,
                                                 "sources": set()})
        r["n"] += 1
        r["fired"] += found(sc, run_scenario(sc))
        r["sources"].add(sc.note)
    for r in rows.values():
        r["rate"] = f"{r['fired']}/{r['n']}"
        r["reads_as"] = (f"recall {r['fired'] / r['n']:.2f}" if r["kind"] == "event"
                         else f"false alarms on {r['fired']} of {r['n']}")
        r["note"] = f"from {len(r.pop('sources'))} source camera(s)"
    (data_dir() / "logs" / "recall_semi_sources.json").write_text(json.dumps(
        {"walkers": len(walkers), "parked_bikes": [b[0] for b in bikes], "real_squat_frames": len(crouch)}, indent=1))
    return sorted(rows.values(), key=lambda r: (r["rule"], r["kind"], r["scenario"]))

