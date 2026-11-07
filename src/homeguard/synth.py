"""Synthetic people and bikes for the recall suite and the tests: posed stick figures, played as a video's tracks.

Why synthetic at all: the rules for crouch, climb, fall and bike theft fire on things that almost never happen
in public footage of normal life, and staged home clips do not exist yet. A rule that never fires on normal
footage could be good, or it could be inert. Playing exact, known scenarios through the SAME rule engine and
action monitor the live pipeline uses (homeguard.replay) shows which. It proves the logic and the timing, not
the detector or the pose model: a stick figure has perfect keypoints except for the noise added here.

Geometry: a person is posed by joint angles in a body frame (x forward, y up, z to their left), turned by
`yaw` (0 = side-on), rolled in the image plane by `roll` (a fall to the side), and seen by a camera tilted down
by `tilt`, which squashes heights by cos(tilt). Lengths are for a person 300 px tall, times `scale`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from homeguard.replay import Cache, CachedFrame
from homeguard.vision.actions import Person

TORSO, THIGH, SHIN, HEAD = 110.0, 80.0, 80.0, 30.0
UPPER_ARM, FOREARM = 55.0, 50.0
SHOULDER_W, HIP_W = 22.0, 15.0   # half widths
STAND_HIP = THIGH + SHIN - 0.2


@dataclass(frozen=True)
class Pose:
    hip_height: float = STAND_HIP   # hips above the ankles, body frame
    hip_forward: float = 0.0
    lean_deg: float = 0.0           # torso forward lean
    arm_deg: float = 10.0           # 0 = arms hanging, 180 = straight up
    roll_deg: float = 0.0           # whole body rotated about the ankles in the image plane (falls)
    pitch: float = 1.0              # 1 = upright; <1 = lying along the view axis (foreshortened height)


@dataclass
class View:
    x: float = 640.0                # ankle position in pixels
    foot_y: float = 600.0
    scale: float = 1.0
    yaw_deg: float = 0.0
    tilt_deg: float = 0.0
    ankle_conf: float = 0.9
    noise_px: float = 1.5
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))


def skeleton(pose: Pose, view: View, track_id: int = 1) -> Person:
    """17 COCO keypoints and a detector-like box for one frame."""
    ankle = np.zeros(2)
    hip = np.array([pose.hip_forward, pose.hip_height])
    d = min(float(np.linalg.norm(hip)), THIGH + SHIN - 1e-3)
    mid = hip / 2
    out = np.sqrt(max(SHIN ** 2 - (d / 2) ** 2, 0.0))
    knee = mid + out * np.array([hip[1], -hip[0]]) / max(d, 1e-6)  # knees stick out forward
    lean = np.radians(pose.lean_deg)
    up = np.array([np.sin(lean), np.cos(lean)])
    shoulder = hip + TORSO * up
    nose = shoulder + HEAD * up
    arm = np.radians(pose.arm_deg)
    arm_dir = np.array([np.sin(arm + lean) * 0.3, -np.cos(arm)])  # mostly in the vertical plane
    arm_dir /= np.linalg.norm(arm_dir)
    elbow = shoulder + UPPER_ARM * arm_dir
    wrist = elbow + FOREARM * arm_dir
    # (forward, up, side) per keypoint; side = + is the person's left.
    pts = {0: (*nose, 0), 1: (*nose + [2, 3], 5), 2: (*nose + [2, 3], -5), 3: (*nose + [-3, 2], 9), 4: (*nose + [-3, 2], -9),
           5: (*shoulder, SHOULDER_W), 6: (*shoulder, -SHOULDER_W), 7: (*elbow, SHOULDER_W + 4), 8: (*elbow, -SHOULDER_W - 4),
           9: (*wrist, SHOULDER_W + 4), 10: (*wrist, -SHOULDER_W - 4), 11: (*hip, HIP_W), 12: (*hip, -HIP_W),
           13: (*knee, HIP_W), 14: (*knee, -HIP_W), 15: (*ankle, HIP_W), 16: (*ankle, -HIP_W)}
    yaw, tilt, roll = np.radians(view.yaw_deg), np.radians(view.tilt_deg), np.radians(pose.roll_deg)
    k = np.zeros((17, 3), np.float32)
    for i, (fwd, upv, side) in pts.items():
        u = fwd * np.cos(yaw) + side * np.sin(yaw)          # image-horizontal before roll
        v = upv * pose.pitch                                   # lying toward the camera shortens the body
        u, v = u * np.cos(roll) + v * np.sin(roll), -u * np.sin(roll) + v * np.cos(roll)
        k[i, :2] = [view.x + view.scale * u, view.foot_y - view.scale * v * np.cos(tilt)]
        k[i, 2] = 0.9
    k[15:17, 2] = view.ankle_conf
    k[:, :2] += view.rng.normal(0, view.noise_px * view.scale, (17, 2))
    pad = 12 * view.scale
    box = np.array([k[:, 0].min() - pad, k[:, 1].min() - pad, k[:, 0].max() + pad, k[:, 1].max() + pad / 2], np.float32)
    box += view.rng.normal(0, view.noise_px * view.scale, 4).astype(np.float32)
    return Person(track_id, box, k)


def blend(a: Pose, b: Pose, s: float) -> Pose:
    """Pose a fraction s of the way from a to b (a smooth movement between two postures)."""
    s = float(np.clip(s, 0, 1))
    return Pose(*[x + (y - x) * s for x, y in zip(a.__dict__.values(), b.__dict__.values())])


STAND = Pose()
SQUAT = Pose(hip_height=55, hip_forward=10, lean_deg=30, arm_deg=30)
SIT = Pose(hip_height=85, hip_forward=75, lean_deg=0, arm_deg=20)
BEND = Pose(hip_height=STAND_HIP - 8, hip_forward=-10, lean_deg=85, arm_deg=0)
REACH = Pose(arm_deg=175)
LYING = Pose(roll_deg=88, arm_deg=40)


class Scene:
    """A short 'video' at 10 fps: per frame the tracks (people and objects) and the people's skeletons."""

    def __init__(self, name: str, width: int = 1280, height: int = 720, fps: float = 10.0) -> None:
        self.name, self.width, self.height, self.fps = name, width, height, fps
        self.frames: list[CachedFrame] = []

    def frame(self, people: list[Person], objects: list[tuple[int, str, tuple]] = ()) -> None:
        t = len(self.frames) / self.fps
        tracks = [(p.track_id, "person", tuple(float(v) for v in p.box)) for p in people] + list(objects)
        self.frames.append(CachedFrame(t, tracks, [(p.track_id, p.box, p.kps) for p in people]))

    @property
    def t(self) -> float:
        return len(self.frames) / self.fps

    def cache(self) -> Cache:
        return Cache(self.name, self.width, self.height, self.t, self.frames)


def walk(scene: Scene, view: View, to_x: float, seconds: float, track_id: int = 1, objects=(),
         pose: Pose = STAND, gait: bool = True) -> None:
    """Walk sideways to `to_x`; the arms swing a little so the skeleton is not frozen."""
    n = max(1, round(seconds * scene.fps))
    start = view.x
    for i in range(n):
        view.x = start + (to_x - start) * (i + 1) / n
        swing = 15 * np.sin(i * 1.3) if gait else 0.0
        objs = objects(i) if callable(objects) else objects
        scene.frame([skeleton(replace(pose, arm_deg=pose.arm_deg + swing), view, track_id)], objs)


def hold(scene: Scene, view: View, pose: Pose, seconds: float, track_id: int = 1, objects=()) -> None:
    for i in range(max(1, round(seconds * scene.fps))):
        objs = objects(i) if callable(objects) else objects
        scene.frame([skeleton(pose, view, track_id)], objs)


def move(scene: Scene, view: View, a: Pose, b: Pose, seconds: float, track_id: int = 1, objects=(),
         rise_px: float = 0.0) -> None:
    """Change posture from a to b over `seconds`; the feet rise by rise_px over that time (climbing)."""
    n = max(1, round(seconds * scene.fps))
    foot = view.foot_y
    for i in range(n):
        s = (i + 1) / n
        view.foot_y = foot - rise_px * view.scale * s
        objs = objects(i) if callable(objects) else objects
        scene.frame([skeleton(blend(a, b, s), view, track_id)], objs)
