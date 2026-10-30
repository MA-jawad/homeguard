"""Tests for the greedy IoU baseline and the ByteTrack wrapper, on synthetic boxes."""

from __future__ import annotations

import numpy as np
import pytest
import supervision as sv

from homeguard.config import ConfigError
from homeguard.vision.iou_tracker import IouTracker, greedy_match, iou_matrix
from homeguard.vision.track import Tracker, load_tracker_config


def dets(boxes: list[list[float]], conf: list[float] | None = None) -> sv.Detections:
    xyxy = np.array(boxes, dtype=float).reshape(-1, 4)
    confidence = np.array(conf if conf is not None else [0.9] * len(xyxy), dtype=float)
    return sv.Detections(xyxy=xyxy, confidence=confidence, class_id=np.zeros(len(xyxy), int))


def walker(start_x: float, step: float, frames: int, y: float = 100) -> list[list[float]]:
    """A 50x100 box moving right by `step` px per frame."""
    return [[start_x + i * step, y, start_x + i * step + 50, y + 100] for i in range(frames)]


# ---- IoU helpers ----------------------------------------------------------

def test_iou_matrix_values():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0]])


def test_iou_matrix_empty_shapes():
    assert iou_matrix(np.zeros((0, 4)), np.zeros((3, 4))).shape == (0, 3)


def test_greedy_match_takes_best_pair_first():
    iou = np.array([[0.9, 0.8], [0.85, 0.1]])
    # Greedy picks (0,0) first, so row 1 can only get col 1, which is below threshold.
    assert greedy_match(iou, 0.3) == [(0, 0)]


# ---- IoU baseline tracker ------------------------------------------------

def test_iou_tracker_keeps_id_for_slow_walker():
    tracker = IouTracker(iou_threshold=0.3)
    ids = {int(tracker.update(dets([box])).tracker_id[0]) for box in walker(0, 5, 20)}
    assert ids == {1}


def accelerating_walker(frames: int = 20) -> list[list[float]]:
    """Starts slow (5 px/frame) and speeds up by 5 px each frame to 40 px/frame, then keeps 40."""
    x, boxes = 0.0, []
    for i in range(frames):
        boxes.append([x, 100, x + 50, 200])
        x += min(5 * (i + 1), 40)
    return boxes


def test_iou_tracker_loses_fast_walker():
    # Once the step passes 30 px on a 50 px wide box, IoU with the LAST box drops below 0.3,
    # so the baseline starts a new ID every frame. This is the failure a motion model fixes.
    tracker = IouTracker(iou_threshold=0.3)
    ids = [int(tracker.update(dets([box])).tracker_id[0]) for box in accelerating_walker()]
    assert len(set(ids)) > 5


def test_iou_tracker_ignores_low_confidence_and_expires_tracks():
    tracker = IouTracker(activation_threshold=0.5, max_missed=2)
    tracker.update(dets([[0, 0, 50, 100]]))
    assert len(tracker.update(dets([[0, 0, 50, 100]], conf=[0.3]))) == 0  # dropped, track "missed"
    tracker.update(dets([]))
    tracker.update(dets([]))  # missed 3 > max_missed 2: deleted
    out = tracker.update(dets([[0, 0, 50, 100]]))
    assert int(out.tracker_id[0]) == 2


# ---- ByteTrack wrapper ---------------------------------------------------

def make_tracker(**overrides) -> Tracker:
    return Tracker(load_tracker_config(**overrides))


def test_bytetrack_follows_fast_walker_with_one_id():
    # The same walker the IoU baseline loses: the Kalman filter learns the speed while the
    # person is slow, then matches against the PREDICTED box, which is where the person went.
    tracker = make_tracker(minimum_consecutive_frames=1)
    ids = set()
    for box in accelerating_walker():
        out = tracker.update(dets([box]))
        ids.update(int(i) for i in out.tracker_id)
    assert len(ids) == 1


def test_bytetrack_returns_only_confirmed_tracks():
    tracker = make_tracker(minimum_consecutive_frames=3)
    lengths = [len(tracker.update(dets([box]))) for box in walker(0, 2, 4)]
    assert lengths[0] == 0  # brand-new track is not confirmed yet
    assert lengths[-1] == 1


def test_low_conf_stage_keeps_partly_hidden_person():
    """Confidence dips to 0.3 for a few frames (occlusion). With the second stage the ID survives."""
    confs = [0.9] * 5 + [0.3] * 5 + [0.9] * 5
    boxes = walker(0, 3, len(confs))

    def run(use_low: bool) -> tuple[set[int], int]:
        tracker = make_tracker(use_low_conf_stage=use_low, lost_track_buffer=0, minimum_consecutive_frames=1)
        ids, frames_tracked = set(), 0
        for box, c in zip(boxes, confs):
            out = tracker.update(dets([box], conf=[c]))
            ids.update(int(i) for i in out.tracker_id)
            frames_tracked += len(out)
        return ids, frames_tracked

    ids_with, tracked_with = run(True)
    ids_without, tracked_without = run(False)
    assert len(ids_with) == 1
    assert tracked_with > tracked_without  # the dip frames are only covered with the 2nd stage
    assert len(ids_without) == 2           # buffer 0: the track dies and a new ID is born


def test_empty_input_gives_empty_tracker_ids():
    out = make_tracker().update(sv.Detections.empty())
    assert len(out) == 0 and out.tracker_id is not None


def test_iou_mode_uses_baseline():
    tracker = make_tracker(tracker="iou")
    out = tracker.update(dets([[0, 0, 50, 100]]))
    assert list(out.tracker_id) == [1]


def test_config_rejects_bad_values():
    with pytest.raises(ConfigError):
        load_tracker_config(tracker="deepsort")
    with pytest.raises(ConfigError):
        load_tracker_config(low_conf_det_threshold=0.8, high_conf_det_threshold=0.5)
    with pytest.raises(ConfigError):
        load_tracker_config(typo=1)
