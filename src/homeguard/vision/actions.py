"""Suspicious activity from body pose: keypoint sequences per person -> fight / crouch / run / fall / climb.

Why skeletons and not raw video: a skeleton (17 COCO keypoints from YOLO26-pose) ignores clothes,
lighting and background, so a small model trained on few public clips can still generalise, and it
is cheap: the pose model already finds the people. A fight is mostly about TWO people: close
together and moving their arms fast. So the fight features describe the closest PAIR of people.

Two approaches, compared in docs/metrics.md:
- explainable RULES on the keypoints (no training), and
- a small GRU over 1.6 s windows of pair features (training/train_fight_gru.py).

Keypoint order (COCO): 0 nose, 1-4 eyes/ears, 5/6 shoulders, 7/8 elbows, 9/10 wrists,
11/12 hips, 13/14 knees, 15/16 ankles.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

FPS = 10            # every sequence is resampled to this rate
WINDOW = 16         # frames per window: 1.6 s
WRISTS = (9, 10)
HIPS = (11, 12)
SHOULDERS = (5, 6)
KNEES = (13, 14)
ANKLES = (15, 16)


@dataclass
class Person:
    """One tracked person in one frame."""
    track_id: int
    box: np.ndarray   # x1, y1, x2, y2 (pixels)
    kps: np.ndarray   # (17, 3): x, y, confidence


def body_height(p: Person) -> float:
    return max(float(p.box[3] - p.box[1]), 1.0)


def centre(p: Person) -> np.ndarray:
    return np.array([(p.box[0] + p.box[2]) / 2, (p.box[1] + p.box[3]) / 2])


def normalised_skeleton(p: Person, origin: np.ndarray, scale: float) -> np.ndarray:
    """(17, 3): keypoints relative to `origin`, divided by `scale`, with their confidence.
    Low-confidence keypoints are zeroed, so the model never learns from guessed joints."""
    xy = (p.kps[:, :2] - origin) / scale
    conf = p.kps[:, 2:3]
    xy = np.where(conf >= 0.3, xy, 0.0)
    return np.concatenate([xy, conf], axis=1)


def closest_pair(people: list[Person]) -> tuple[Person, Person | None, float]:
    """The two people closest to each other, relative to their size; distance in body heights.
    With one person: (that person, None, inf)."""
    best = (people[0], None, np.inf)
    for i in range(len(people)):
        for j in range(i + 1, len(people)):
            a, b = people[i], people[j]
            d = np.linalg.norm(centre(a) - centre(b)) / ((body_height(a) + body_height(b)) / 2)
            if d < best[2]:
                best = (a, b, d)
    return best


PAIR_FEATURES = 17 * 3 * 2 + 4  # two skeletons + (dx, dy, distance, has_pair)


def pair_features(people: list[Person]) -> np.ndarray:
    """One frame -> a fixed-size vector describing the closest pair (zeros when nobody is there).
    Both skeletons are expressed around the PAIR's centre and scaled by their mean height, so the
    model sees where each person's limbs are relative to the other person."""
    out = np.zeros(PAIR_FEATURES, np.float32)
    if not people:
        return out
    a, b, dist = closest_pair(people)
    if b is None:
        scale = body_height(a)
        out[:51] = normalised_skeleton(a, centre(a), scale).ravel()
        return out
    scale = (body_height(a) + body_height(b)) / 2
    mid = (centre(a) + centre(b)) / 2
    # Order the pair left-to-right so the features do not depend on track ids.
    if centre(a)[0] > centre(b)[0]:
        a, b = b, a
    out[:51] = normalised_skeleton(a, mid, scale).ravel()
    out[51:102] = normalised_skeleton(b, mid, scale).ravel()
    dx, dy = (centre(b) - centre(a)) / scale
    out[102:] = [dx, dy, min(dist, 5.0), 1.0]
    return out


def windows(frames: np.ndarray, size: int = WINDOW, stride: int = 4) -> np.ndarray:
    """(T, F) -> (N, size, F) sliding windows; short sequences are zero-padded at the end."""
    if len(frames) < size:
        frames = np.concatenate([frames, np.zeros((size - len(frames), frames.shape[1]), frames.dtype)])
    starts = range(0, len(frames) - size + 1, stride)
    return np.stack([frames[s:s + size] for s in starts])


# ---- the learned model ------------------------------------------------------------------------

class FightGRU(nn.Module):
    """A small recurrent model over a window of pair features plus their frame-to-frame change
    (speed is the strongest fight cue). Mean over time -> one logit. About 50k parameters."""

    def __init__(self, features: int = PAIR_FEATURES, hidden: int = 64) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(features * 2)
        self.gru = nn.GRU(features * 2, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden * 2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, time, features)
        velocity = torch.diff(x, dim=1, prepend=x[:, :1])
        h, _ = self.gru(self.norm(torch.cat([x, velocity], dim=2)))
        return self.head(h.mean(dim=1)).squeeze(1)


# ---- explainable rules ------------------------------------------------------------------------

def wrist_speed(seq: list[list[Person]], fps: float = FPS) -> np.ndarray:
    """Per frame: the fastest wrist of the closest pair, in body heights per second (0 if unknown)."""
    speeds = np.zeros(len(seq))
    previous: dict[int, np.ndarray] = {}
    for t, people in enumerate(seq):
        current = {}
        for p in people:
            current[p.track_id] = p
            if p.track_id in previous:
                old = previous[p.track_id]
                for w in WRISTS:
                    if p.kps[w, 2] >= 0.3 and old.kps[w, 2] >= 0.3:
                        v = np.linalg.norm(p.kps[w, :2] - old.kps[w, :2]) * fps / body_height(p)
                        speeds[t] = max(speeds[t], v)
        previous = current
    return speeds


def rule_fight_score(seq: list[list[Person]], max_dist: float = 1.0, min_speed: float = 2.0) -> float:
    """Share of frames where two people are within `max_dist` body heights AND a wrist moves faster
    than `min_speed` body heights per second. A score, so a threshold can be chosen on training data."""
    if not seq:
        return 0.0
    speeds = wrist_speed(seq)
    close = np.array([len(f) >= 2 and closest_pair(f)[2] <= max_dist for f in seq])
    return float(np.mean(close & (speeds >= min_speed)))


def crouching_simple(p: Person) -> bool:
    """The first rule (Phase 9): hips near the knees and a short, wide box. It cannot tell crouching from
    sitting: 10 of 10 alerts on MEVA were people sitting. Kept only to compare with (crouch_mode=simple)."""
    k = p.kps
    if min(k[HIPS, 2].min(), k[KNEES, 2].min(), k[SHOULDERS, 2].min()) < 0.3:
        return False
    hip_y, knee_y, shoulder_y = k[HIPS, 1].mean(), k[KNEES, 1].mean(), k[SHOULDERS, 1].mean()
    torso = max(hip_y - shoulder_y, 1.0)
    w, h = p.box[2] - p.box[0], p.box[3] - p.box[1]
    return (knee_y - hip_y) < 0.35 * torso and h / max(w, 1.0) < 1.6


@dataclass(frozen=True)
class CrouchLimits:
    """Thresholds of `crouching`, chosen on the MEVA dev split only (docs/metrics.md)."""
    max_height_ratio: float = 0.70    # box height / height at the last upright moment of this track
    max_feet_drift: float = 0.25      # box bottom may move this much from there, in standing heights
    max_hip_over_ankle: float = 1.40  # if ankles are visible: hip height over them, in shin lengths (stand ~2)
    max_knee_angle: float = 130.0     # if ankles are visible: degrees at the knee (straight leg = 180)


def leg_measures(p: Person) -> tuple[float, float, float] | None:
    """(hip over ankle, hip offset, knee angle) from the skeleton, or None if the legs are not all visible.
    Distances are in shin lengths, so they do not depend on how far away the person is."""
    k = p.kps
    if min(k[HIPS, 2].min(), k[KNEES, 2].min(), k[ANKLES, 2].min()) < 0.3:
        return None
    hip, knee, ankle = k[HIPS, :2].mean(0), k[KNEES, :2].mean(0), k[ANKLES, :2].mean(0)
    shin = max(float(np.linalg.norm(knee - ankle)), 1.0)
    up, down = hip - knee, ankle - knee
    cosine = float(up @ down) / (float(np.linalg.norm(up)) * float(np.linalg.norm(down)) + 1e-6)
    angle = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    return float(ankle[1] - hip[1]) / shin, abs(float(hip[0] - ankle[0])) / shin, angle


def upright(p: Person) -> bool:
    """Standing: legs visible and nearly straight, box clearly taller than wide."""
    legs = leg_measures(p)
    return legs is not None and legs[2] > 150 and body_height(p) / max(float(p.box[2] - p.box[0]), 1.0) > 2.0


def body_point(p: Person) -> tuple[float, float]:
    """The hips (mean of both, if seen), else the point 60 % down the box: where a person rests their weight."""
    k = p.kps
    if k[HIPS, 2].min() >= 0.3:
        x, y = k[HIPS, :2].mean(0)
    else:
        x, y = (p.box[0] + p.box[2]) / 2, p.box[1] + 0.6 * (p.box[3] - p.box[1])
    return float(x), float(y)


def on_seat(p: Person, seats: list[np.ndarray], margin: float = 0.1) -> bool:
    """Are the hips (or, if hidden, the point 60 % down the box) over a known chair, bench or couch?
    With seats = beds and couches and margin 0: is this person lying ON furniture (fall rule)?"""
    x, y = body_point(p)
    for x1, y1, x2, y2 in seats:
        mx, my = margin * (x2 - x1), margin * (y2 - y1)
        if x1 - mx <= x <= x2 + mx and y1 - my <= y <= y2 + my:
            return True
    return False


def crouching(p: Person, last_upright: np.ndarray | None, limits: CrouchLimits = CrouchLimits(),
              seats: list[np.ndarray] | None = None) -> bool:
    """A real squat: the head comes down while the feet stay where they were. All must hold:
    - this track was seen upright first (how they got there): someone first seen low was usually already
      seated when the track began. Without that box nothing says they are low, so the answer is no;
    - the box is much shorter than at that upright moment, and its BOTTOM stayed put. Walking behind a bench
      also shortens the box, but from below: the bottom rises and the feet disappear;
    - no seat under the hips. From a high camera a seated person's legs look like a squat, so geometry
      alone is not enough (dev: all 24 longest "low" runs were people sitting);
    - if the ankles are visible, hips low over them and knees bent. In a deep squat seen from above the
      body hides the ankles (the one real crouch on dev: ankle confidence 0.14), so hidden is not a veto."""
    if last_upright is None or (seats and on_seat(p, seats)):
        return False
    height = max(float(last_upright[3] - last_upright[1]), 1.0)
    if body_height(p) / height > limits.max_height_ratio:
        return False
    if abs(float(p.box[3] - last_upright[3])) / height > limits.max_feet_drift:
        return False
    legs = leg_measures(p)
    return legs is None or (legs[0] <= limits.max_hip_over_ankle and legs[2] <= limits.max_knee_angle)


def head_top_y(p: Person) -> float | None:
    """Image y of the top of the head: the highest visible face keypoint (nose, eyes, ears); seen from behind
    only the ears or nothing show, so then the shoulders minus a fifth of the body height stand in."""
    k = p.kps
    face = [k[i, 1] for i in range(5) if k[i, 2] >= 0.3]
    if face:
        return float(min(face))
    if (k[SHOULDERS, 2] >= 0.3).any():
        return float(k[SHOULDERS, 1][k[SHOULDERS, 2] >= 0.3].min()) - 0.2 * body_height(p)
    return None


def hands_above_head(p: Person) -> bool:
    """Both wrists above the head: reaching up (part of the climbing rule). The head is not only the nose:
    someone climbing AWAY from the camera, the usual view of an intruder, shows no nose (semi-synthetic
    recall suite: 9 of 13 missed climbs were people seen from behind)."""
    k = p.kps
    head = head_top_y(p)
    return bool(head is not None and (k[WRISTS, 2] >= 0.3).all() and (k[WRISTS, 1] < head).all())


def speed_heights_per_s(track: list[Person], fps: float = FPS) -> float:
    """How fast the feet move over the track, in body heights per second (running > ~1.5)."""
    if len(track) < 2:
        return 0.0
    feet = np.array([[(p.box[0] + p.box[2]) / 2, p.box[3]] for p in track])
    heights = np.array([body_height(p) for p in track])
    step = np.linalg.norm(np.diff(feet, axis=0), axis=1) / heights[1:]
    return float(np.median(step) * fps)


def fell(track: list[Person], fps: float = FPS, standing_height: float | None = None, min_head_drop: float = 0.45) -> bool:
    """The moment of a fall: the box turned from tall to wide, and the head came down fast. True for only
    ~1 s (until the window holds no tall box any more); ActionMonitor keeps it on while the person stays down.
    standing_height: box height when this person was last seen upright (default: the tallest box here)."""
    if len(track) < fps:
        return False
    ratios = np.array([(p.box[3] - p.box[1]) / max(p.box[2] - p.box[0], 1.0) for p in track])
    n = int(fps)
    if not (ratios[:n].max() > 1.5 and ratios[-n // 2:].max() < 0.9):
        return False
    # Fast: within some one second the head (top of the box) came down at least 45 % of the standing height.
    # Lying down on purpose passes through the same box shapes, but the head comes down slowly (sit first,
    # then lower the back). Designed with the synthetic "lie down slowly" control, so that control is not
    # evidence for it; the real ADL videos of the recall suite are.
    tops = np.array([p.box[1] for p in track])
    height = standing_height or max(body_height(p) for p in track)
    lag = min(n, len(track) - 1)  # one second, or as much as this short track has
    return float((tops[lag:] - tops[:-lag]).max()) >= min_head_drop * height


def still_down(p: Person, getting_up_ratio: float = 1.2) -> bool:
    """After a fall: still lying or sitting on the ground? Between "wide" (0.9) and this ratio the person is
    struggling, which still counts; clearly taller than wide means they got up."""
    return (p.box[3] - p.box[1]) / max(p.box[2] - p.box[0], 1.0) < getting_up_ratio


def hip_y(p: Person) -> float | None:
    """Image y of the hips (mean of the hip keypoints that are visible), or None when neither is."""
    seen = p.kps[list(HIPS), 2] >= 0.3
    return float(p.kps[list(HIPS), 1][seen].mean()) if seen.any() else None


def climbing(track: list[Person], fps: float = FPS, min_hip_rise: float = 0.2) -> bool:
    """Climbing a wall or gate: for at least a second the BODY rises while the hands are above the head, with little
    sideways movement. Walking up stairs keeps the hands low.

    "The body rises" is checked twice, and both must hold within the second:
    - the FEET (bottom of the box) go up by more than 0.3 body heights, exactly as before 2026-11-15;
    - the HIPS (keypoints) go up by more than min_hip_rise of the tallest box of that second.
    Feet alone are not enough: when somebody walks in front of a person, the detector's box loses the legs and its
    bottom jumps up although nobody moved. With raised arms that was a false "climbing" alert (MEVA dev: box bottom
    +0.6 body heights in 0.2 s, hips +0.05). Hips alone are not enough either: standing up from a squat and
    stretching lifts the hips, not the feet.
    Why 0.2 and the tallest box: hip keypoints jitter more than a box edge, so they are asked for less than the feet
    (with 0.3 one real-skeleton climb of 30 was lost, with 0.2 none: dev sources); and a box cut short by an occluder
    must not make a small hip movement look large. No visible hips at the start or the end of the second = no
    evidence = not climbing."""
    n = int(fps)
    if len(track) < n:
        return False
    recent = track[-n:]
    height = body_height(recent[-1])
    feet_rise = (recent[0].box[3] - recent[-1].box[3]) / height
    hips_before, hips_now = hip_y(recent[0]), hip_y(recent[-1])
    tallest = max(body_height(p) for p in recent)
    hips_rise = (hips_before - hips_now) / tallest if hips_before is not None and hips_now is not None else 0.0
    sideways = abs((recent[-1].box[0] + recent[-1].box[2]) - (recent[0].box[0] + recent[0].box[2])) / 2 / height
    hands_up = np.mean([hands_above_head(p) for p in recent])
    return bool(feet_rise > 0.3 and hips_rise > min_hip_rise and hands_up >= 0.5 and sideways < 0.5)


# ---- learned fall model (training/train_fall_gru.py) -------------------------------------------------

FALL_WIN = 20                     # 2 s at 10 fps
FALL_FEATURES = 17 * 3 + 3


def fall_window_features(seq: list) -> np.ndarray:
    """seq: FALL_WIN items of (box, kps) or None (person not seen). -> (FALL_WIN, FALL_FEATURES).
    Keypoints relative to the feet at the window start, divided by the tallest box in the window, so the model sees
    shape and movement, not where or how big the person is; plus box height and width and a "present" flag."""
    present = [s for s in seq if s is not None]
    out = np.zeros((FALL_WIN, FALL_FEATURES), np.float32)
    if not present:
        return out
    b0 = present[0][0]
    foot = np.array([(b0[0] + b0[2]) / 2, b0[3]])
    scale = max(max(b[3] - b[1] for b, _ in present), 1.0)
    for i, s in enumerate(seq):
        if s is None:
            continue
        box, kps = s
        xy = (kps[:, :2] - foot) / scale
        xy = np.where(kps[:, 2:3] >= 0.3, xy, 0.0)
        out[i, :51] = np.concatenate([xy, kps[:, 2:3]], 1).ravel()
        out[i, 51:] = [(box[3] - box[1]) / scale, (box[2] - box[0]) / scale, 1.0]
    return out


def whole_body_at_start(features: np.ndarray, frames: int = 5) -> bool:
    """Were the ankles visible at the start of the window? A fall begins with the whole person in view; a person cut
    off by the frame edge (MEVA dev: someone bending for a bag at the bottom of the view) cannot be judged."""
    ankle_conf = features[:frames, [15 * 3 + 2, 16 * 3 + 2]].max(axis=1)
    present = features[:frames, -1] > 0
    return bool(present.any() and (ankle_conf[present] >= 0.3).mean() >= 0.5)


class FallGRU(nn.Module):
    """Over a 2 s window of one person's skeleton and its frame-to-frame change (a fall is fast). ~12k parameters.
    It sees falls the box rule cannot: along a high camera's view axis the fallen body still looks tall."""

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(FALL_FEATURES * 2)
        self.gru = nn.GRU(FALL_FEATURES * 2, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = torch.diff(x, dim=1, prepend=x[:, :1])
        h, _ = self.gru(self.norm(torch.cat([x, v], 2)))
        return self.head(h[:, -1]).squeeze(1)


# ---- live monitor --------------------------------------------------------------------------------

@dataclass(frozen=True)
class ActionObs:
    """One observation for the rule engine. kind: fight | crouch | climb | fall | run | fast_limb."""
    kind: str
    track_ids: tuple[int, ...]
    score: float
    points: tuple[tuple[float, float], ...] = ()  # pixel points the rule may check against zones (e.g. wrists)
    body: tuple[float, float] | None = None       # fall: the body point (hips), checked against excluded zones
    on_furniture: bool = False                    # fall: that point is over a detected bed or couch


class ActionMonitor:
    """Keeps the last WINDOW frames (sampled at FPS) of people per camera and turns them into ActionObs.

    Fight uses the trained GRU when its weights exist (hard-negative version preferred), otherwise the
    rule score. The other actions are the explainable rules above."""

    def __init__(self, gru_weights: Path | None = None, fight_threshold: float = 0.7,
                 run_speed: float = 1.5, limb_speed: float = 3.0, crouch_mode: str = "posture",
                 crouch_limits: CrouchLimits = CrouchLimits(), fight_max_pair_distance: float | None = 2.0,
                 fall_head_drop: float = 0.45, fall_weights: Path | None = None, fall_threshold: float = 0.9,
                 fall_hold_s: float = 3.0) -> None:
        self.fall_head_drop = fall_head_drop  # share of standing height the head must drop within 1 s
        self.crouch_mode, self.crouch_limits = crouch_mode, crouch_limits
        # Body heights; None = off. 2.0 is the tightest limit that lost no public fight clip (docs/metrics.md).
        self.fight_max_pair_distance = fight_max_pair_distance
        self.last_upright: dict[tuple[str, int], np.ndarray] = {}  # box at each track's last upright moment
        self.seats: dict[str, list[np.ndarray]] = {}  # camera -> chair / bench / couch boxes seen so far
        self.furniture: dict[str, list[np.ndarray]] = {}  # camera -> bed / couch boxes (people lie down there)
        # Tracks that fell and have not got up. Without this the fall rule could never fire: fell() is true for
        # ~1 s, the rule waits 2 s ("lying for 2 s after the fall"). Found by the recall suite: 0 of 10 falls.
        self.fallen: set[tuple[str, int]] = set()
        # Optional learned fall model: OR-ed with the rule. A detection (2 windows in a row over the threshold, 0.5 s
        # apart) holds a fall for fall_hold_s, so the rule's 2 s wait still applies to it.
        self.fall_model, self.fall_threshold, self.fall_hold_s = None, fall_threshold, fall_hold_s
        if fall_weights is not None and Path(fall_weights).is_file():
            self.fall_model = FallGRU()
            self.fall_model.load_state_dict(torch.load(fall_weights, map_location="cpu"))
            self.fall_model.eval()
        self.fall_hist: dict[tuple[str, int], list] = {}       # (time, box, kps) of the last 2 s
        self.fall_score: dict[tuple[str, int], tuple[int, float]] = {}  # (sample count, last window's score)
        self.fall_until: dict[tuple[str, int], float] = {}
        self.fight_threshold = fight_threshold
        self.run_speed = run_speed
        self.limb_speed = limb_speed
        self.model = None
        if gru_weights is not None and Path(gru_weights).is_file():
            self.model = FightGRU()
            self.model.load_state_dict(torch.load(gru_weights, map_location="cpu"))
            self.model.eval()
        self.history: dict[str, list[list[Person]]] = {}
        # The fight features of each sample, computed once when it arrives (not 16 times, once per window).
        self.features: dict[str, list[np.ndarray]] = {}
        self.next_due: dict[str, float] = {}

    def add_seats(self, camera: str, boxes) -> None:
        """Remember seats: the map only grows, because a person sitting on a bench can hide it from the
        detector later. Near-duplicates (same seat found again) are not kept twice."""
        self._remember(self.seats.setdefault(camera, []), boxes)

    def add_furniture(self, camera: str, boxes) -> None:
        """Beds and couches, kept like seats (a person lying on a bed hides much of it from the detector)."""
        self._remember(self.furniture.setdefault(camera, []), boxes)

    @staticmethod
    def _remember(known: list, boxes) -> None:
        for box in np.asarray(boxes, np.float32).reshape(-1, 4):
            centre_of = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)  # noqa: E731
            cx, cy = centre_of(box)
            size = max(box[2] - box[0], box[3] - box[1])
            if len(known) < 200 and not any(np.hypot(cx - centre_of(k)[0], cy - centre_of(k)[1]) < 0.2 * size for k in known):
                known.append(box)

    def _fall_model_fired(self, key: tuple[str, int], t: float, p: Person) -> bool:
        """Every 5th sample of a track (0.5 s), score its last 2 s; True when this AND the previous window scored
        over the threshold (as in training/train_fall_gru.py)."""
        hist = self.fall_hist.setdefault(key, [])
        hist.append((t, np.asarray(p.box, np.float32), np.asarray(p.kps, np.float32)))
        del hist[:-FALL_WIN]
        count, last = self.fall_score.get(key, (0, 0.0))
        count += 1
        if count % 5 or len(hist) < FALL_WIN // 2:
            self.fall_score[key] = (count, last)
            return False
        slots: list = [None] * FALL_WIN  # by time, so a missed sample stays a gap as in training
        for ht, box, kps in hist:
            j = FALL_WIN - 1 - int(round((t - ht) * FPS))
            if 0 <= j < FALL_WIN:
                slots[j] = (box, kps)
        feats = fall_window_features(slots)
        if not whole_body_at_start(feats):
            self.fall_score[key] = (count, 0.0)
            return False
        with torch.no_grad():
            score = float(torch.sigmoid(self.fall_model(torch.from_numpy(feats[None])))[0])
        self.fall_score[key] = (count, score)
        return score >= self.fall_threshold and last >= self.fall_threshold

    def reset_camera(self, camera: str) -> None:
        """Forget this camera's motion history (called while the camera itself is moving, vision/camera_motion.py).
        Everything learned from a moving picture is wrong: skeleton windows, "this track fell", the fall model's
        window. Seats and furniture stay (they are refreshed by their own scan)."""
        self.history.pop(camera, None)
        self.features.pop(camera, None)
        for store in (self.fall_hist, self.fall_score, self.fall_until, self.last_upright):
            for key in [k for k in store if k[0] == camera]:
                del store[key]
        self.fallen = {k for k in self.fallen if k[0] != camera}

    def due(self, camera: str, t: float) -> bool:
        """Will update() use a sample at time t? If not, the pipeline skips the pose model for this
        camera's frame: at 20 fps that is every 2nd frame, at 30 fps 2 of every 3."""
        return t >= self.next_due.get(camera, -np.inf)

    def update(self, camera: str, t: float, people: list[Person]) -> list[ActionObs]:
        due = self.next_due.get(camera, -np.inf)
        if t < due:
            return []  # keep the 10 fps rhythm the models and rules were built for
        step = 1.0 / FPS
        # Stay on the schedule; after a gap (or at the start) restart it from now, never in a burst.
        self.next_due[camera] = due + step if due + step > t else t + step
        seq = self.history.setdefault(camera, [])
        seq.append(people)
        del seq[:-WINDOW]
        feats = self.features.setdefault(camera, [])
        feats.append(pair_features(people) if self.model is not None else None)
        del feats[:-WINDOW]
        out: list[ActionObs] = []
        if len(seq) >= WINDOW // 2 and sum(len(f) >= 2 for f in seq) >= WINDOW // 4:
            if self.model is not None:
                with torch.no_grad():
                    x = torch.from_numpy(windows(np.stack(feats))[-1:])
                    score = float(torch.sigmoid(self.model(x))[0])
            else:
                score = rule_fight_score(seq)
            a, b, dist = closest_pair(people) if len(people) >= 2 else (None, None, 0)
            near = self.fight_max_pair_distance is None or dist <= self.fight_max_pair_distance
            if score >= self.fight_threshold and b is not None and near:
                out.append(ActionObs("fight", tuple(sorted((a.track_id, b.track_id))), score))
        tracks: dict[int, list[Person]] = {}
        for frame in seq:
            for p in frame:
                tracks.setdefault(p.track_id, []).append(p)
        for p in people:
            track = tracks.get(p.track_id, [p])
            foot = ((p.box[0] + p.box[2]) / 2, float(p.box[3]))
            key = (camera, p.track_id)
            if upright(p):
                self.last_upright[key] = np.asarray(p.box, np.float32)
            low = crouching_simple(p) if self.crouch_mode == "simple" else crouching(
                p, self.last_upright.get(key), self.crouch_limits, self.seats.get(camera))
            if low:
                out.append(ActionObs("crouch", (p.track_id,), 1.0, (foot,)))
            if climbing(track):
                out.append(ActionObs("climb", (p.track_id,), 1.0, (foot,)))
            standing = self.last_upright.get(key)
            seats = self.seats.get(camera)
            # Dropping onto a known bench is sitting down, not a fall (dev: the one alert, a bench cut by the frame edge).
            if fell(track, standing_height=None if standing is None else float(standing[3] - standing[1]),
                    min_head_drop=self.fall_head_drop) and not (
                    seats and on_seat(p, seats)):
                self.fallen.add(key)
            elif key in self.fallen and not still_down(p):
                self.fallen.discard(key)
            if self.fall_model is not None and self._fall_model_fired(key, t, p):
                self.fall_until[key] = t + self.fall_hold_s
            if key in self.fallen or t < self.fall_until.get(key, -np.inf):
                # The rule engine decides what to do with "on furniture" (fall rule: furniture auto | off).
                furniture = self.furniture.get(camera)
                out.append(ActionObs("fall", (p.track_id,), 1.0, (foot,), body=body_point(p),
                                     on_furniture=bool(furniture) and on_seat(p, furniture, margin=0.0)))
            speed = speed_heights_per_s(track)
            if speed >= self.run_speed:
                out.append(ActionObs("run", (p.track_id,), speed, (foot,)))
            wrists = tuple((float(p.kps[w, 0]), float(p.kps[w, 1])) for w in WRISTS if p.kps[w, 2] >= 0.3)
            limb = wrist_speed([track[-2:-1], [p]])[-1] if len(track) >= 2 else 0.0  # this person's own wrists
            if wrists and limb >= self.limb_speed:
                out.append(ActionObs("fast_limb", (p.track_id,), float(limb), wrists))
        return out
