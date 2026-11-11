"""Run-time video action detector: fires on two windows in a row, holds the firing, names the people in view."""

from types import SimpleNamespace

import numpy as np

from homeguard.vision.video_actions import STRIDE_S, VideoActionDetector


def person(tid, box):
    return SimpleNamespace(track_id=tid, box=box)


def run(probs, people, seconds=6.0, fps=10):
    """Feed `seconds` of frames; the fake model returns probs[i] for its i-th call."""
    calls = iter(probs + [0.0] * 1000)
    det = VideoActionDetector({"fall": lambda batch: np.array([next(calls)])}, hold_s=3.0)
    frame = np.zeros((72, 128, 3), np.uint8)
    fired = []
    for i in range(int(seconds * fps)):
        t = i / fps
        if det.update("cam", t, frame, people):
            fired.append(t)
    return fired, det


def test_one_high_window_is_not_enough():
    fired, _ = run([0.9], [person(1, (0, 0, 10, 40))])
    assert fired == []


def test_two_windows_in_a_row_fire_and_hold():
    fired, _ = run([0.9, 0.9], [person(1, (0, 0, 10, 40))])
    assert fired, "two consecutive windows >= 0.5 must fire"
    assert fired[-1] - fired[0] >= 3.0 - STRIDE_S  # held for hold_s so the rule's 2 s debounce can pass


def test_fall_names_the_lowest_person_and_needs_people():
    people = [person(1, (0, 0, 10, 30)), person(2, (20, 30, 40, 70))]
    calls = iter([0.9, 0.9] + [0.0] * 100)
    det = VideoActionDetector({"fall": lambda b: np.array([next(calls)])})
    frame = np.zeros((72, 128, 3), np.uint8)
    obs = []
    for i in range(40):
        obs += det.update("cam", i / 10, frame, people)
    assert obs and all(o.track_ids == (2,) and o.kind == "fall" for o in obs)
    assert det.update("cam", 4.1, frame, []) == []  # nobody in view: no observation
