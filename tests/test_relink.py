"""Tests for re-linking briefly lost tracks."""

from __future__ import annotations

import numpy as np
import supervision as sv

from homeguard.vision.relink import TrackRelinker


def det(tid: int, x: float, y: float = 100, h: float = 100, cls: int = 0) -> sv.Detections:
    d = sv.Detections(xyxy=np.array([[x, y, x + 40, y + h]], float), confidence=np.array([0.9]),
                      class_id=np.array([cls]))
    d.tracker_id = np.array([tid])
    return d


def ids(d):
    return [int(i) for i in d.tracker_id]


def test_new_id_where_the_lost_person_should_be_is_relinked():
    r = TrackRelinker(max_gap_s=3.0)
    for i in range(10):                      # walking right at 10 px per frame (100 px/s at 10 fps)
        r.update(i / 10, det(1, 100 + 10 * i))
    # hidden for 1 s, reappears where the motion predicts (about 100 px further), with a new tracker id
    assert ids(r.update(2.0, det(7, 290))) == [1] and r.relinks == 1
    assert ids(r.update(2.1, det(7, 300))) == [1]          # the alias sticks


def test_far_away_or_too_late_or_other_class_is_a_new_person():
    r = TrackRelinker(max_gap_s=3.0)
    for i in range(10):
        r.update(i / 10, det(1, 100 + 10 * i))
    assert ids(r.update(1.5, det(8, 900))) == [8]            # far from the prediction
    assert ids(r.update(1.6, det(9, 250, cls=2))) == [9]     # a car, not the lost person
    r2 = TrackRelinker(max_gap_s=3.0)
    r2.update(0.0, det(1, 100))
    assert ids(r2.update(5.0, det(2, 100))) == [2]           # gone longer than max_gap_s


def test_a_lost_track_is_claimed_only_once():
    r = TrackRelinker()
    r.update(0.0, det(1, 100))
    two = sv.Detections.merge([det(5, 102), det(6, 98)])
    two.tracker_id = np.array([5, 6])
    out = ids(r.update(0.5, two))
    assert sorted(out).count(1) == 1


def test_appearance_must_match_when_required():
    looks = {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 1.0])}
    current = {"look": "a"}
    r = TrackRelinker(min_similarity=0.8, embed_fn=lambda img, boxes: np.stack([looks[current["look"]]] * len(boxes)),
                      embed_every=1)
    image = np.zeros((10, 10, 3), np.uint8)
    for i in range(5):
        r.update(i / 10, det(1, 100), image)
    current["look"] = "b"                                     # someone else appears at the same place
    assert ids(r.update(1.0, det(2, 100), image)) == [2]
    current["look"] = "a"                                     # the same person
    assert ids(r.update(1.1, det(3, 100), image)) == [1]


def test_original_id_coming_back_wins_over_an_alias():
    r = TrackRelinker()
    for i in range(5):
        r.update(i / 10, det(1, 100))
    assert ids(r.update(1.0, det(7, 100))) == [1]            # new id 7 aliased to 1
    both = sv.Detections.merge([det(1, 100), det(7, 105)])  # the tracker re-finds track 1 as well
    both.tracker_id = np.array([1, 7])
    out = ids(r.update(1.1, both))
    assert out == [1, 7]                                     # no duplicate ids in one frame
