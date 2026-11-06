"""Stick figures for tests: a person side-on, posed by joint angles, seen from a camera tilted down.

A tilted camera squashes heights by cos(tilt), which is why a seated person seen from above looks low
and tight-kneed like a squat. Lengths are in pixels for a person 300 px tall.
"""

from __future__ import annotations

import numpy as np

from homeguard.vision.actions import Person

TORSO, THIGH, SHIN, HEAD = 110.0, 80.0, 80.0, 30.0


def figure(hip_height: float, hip_forward: float, lean_deg: float, x: float = 500.0, foot_y: float = 800.0,
           tilt_deg: float = 0.0, ankle_conf: float = 0.9, rng: np.random.Generator | None = None) -> Person:
    """hip_height / hip_forward: hips relative to the ankle. The knee is placed so thigh and shin keep their length."""
    squash = np.cos(np.radians(tilt_deg))
    ankle = np.array([0.0, 0.0])
    hip = np.array([hip_forward, hip_height])
    d = float(np.linalg.norm(hip - ankle))
    d = min(d, THIGH + SHIN - 1e-3)
    mid = (hip + ankle) / 2
    out = np.sqrt(max(SHIN ** 2 - (d / 2) ** 2, 0.0))
    normal = np.array([(hip - ankle)[1], -(hip - ankle)[0]]) / max(d, 1e-6)
    knee = mid + out * normal  # the knee sticks out forward
    lean = np.radians(lean_deg)
    shoulder = hip + TORSO * np.array([np.sin(lean), np.cos(lean)])
    nose = shoulder + HEAD * np.array([np.sin(lean), np.cos(lean)])

    def px(p):
        return [x + p[0], foot_y - p[1] * squash]

    k = np.zeros((17, 3), np.float32)
    for idx, p in ((0, nose), (5, shoulder), (6, shoulder), (11, hip), (12, hip), (13, knee), (14, knee), (15, ankle), (16, ankle)):
        k[idx] = [*px(p), 0.9]
    k[15:17, 2] = ankle_conf
    if rng is not None:
        k[:, :2] += rng.normal(0, 1.5, (17, 2))
    xs, ys = k[[0, 5, 11, 13, 15], 0], k[[0, 5, 11, 13, 15], 1]
    box = np.array([xs.min() - 15, ys.min() - 10, xs.max() + 15, ys.max() + 5], np.float32)
    return Person(1, box, k)


def stand(**kw) -> Person:
    return figure(THIGH + SHIN - 0.2, 0, 0, **kw)


def squat(**kw) -> Person:
    return figure(55, 10, 30, **kw)


def sit(**kw) -> Person:
    return figure(85, 75, 0, **kw)


def waist_bend(**kw) -> Person:
    return figure(THIGH + SHIN - 8, -10, 85, **kw)
