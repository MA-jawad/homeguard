"""Baseline tracker: link boxes frame to frame by overlap only (greedy IoU, no motion model).

This exists to show what ByteTrack adds. It answers "which box in this frame is the same
object as which box in the last frame?" in the simplest possible way:
  1. compute the IoU between every track's LAST box and every new detection;
  2. repeatedly take the highest-IoU pair that is still free (greedy), if IoU >= threshold;
  3. unmatched detections that are confident enough start new tracks;
  4. a track that is not matched for more than max_missed frames is deleted.

What it lacks (on purpose): no prediction of where a moving object will be next (a fast
walker's box may no longer overlap its old box), no use of low-confidence boxes (a person
partly hidden behind a car drops below the threshold and the track dies), and greedy instead
of optimal assignment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import supervision as sv


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """IoU of every box in a (N, 4) against every box in b (M, 4), xyxy format -> (N, M)."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)))
    a = boxes_a[:, None, :]  # (N, 1, 4) so it broadcasts against (1, M, 4)
    b = boxes_b[None, :, :]
    inter_w = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    inter_h = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = inter_w * inter_h
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def greedy_match(iou: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Pairs (row, col), best IoU first, each row and column used at most once."""
    pairs: list[tuple[int, int]] = []
    if iou.size == 0:
        return pairs
    used_rows: set[int] = set()
    used_cols: set[int] = set()
    # argsort of the flattened matrix, highest first
    for flat in np.argsort(-iou, axis=None):
        row, col = divmod(int(flat), iou.shape[1])
        if iou[row, col] < threshold:
            break  # everything after this is lower
        if row in used_rows or col in used_cols:
            continue
        pairs.append((row, col))
        used_rows.add(row)
        used_cols.add(col)
    return pairs


@dataclass
class _Track:
    tracker_id: int
    box: np.ndarray  # last matched box, xyxy
    missed: int = 0  # frames since last match


class IouTracker:
    """Same interface as our ByteTrack wrapper: update(detections) -> detections with tracker_id."""

    def __init__(self, iou_threshold: float = 0.3, activation_threshold: float = 0.5, max_missed: int = 5) -> None:
        self.iou_threshold = iou_threshold
        self.activation_threshold = activation_threshold
        self.max_missed = max_missed
        self.reset()

    def reset(self) -> None:
        self.tracks: list[_Track] = []
        self._next_id = 1

    def update(self, detections: sv.Detections) -> sv.Detections:
        """Returns only detections that belong to a track, with tracker_id set."""
        # Low-confidence boxes are ignored entirely: that is the naive approach ByteTrack improves on.
        conf = detections.confidence if detections.confidence is not None else np.ones(len(detections))
        detections = detections[conf >= self.activation_threshold]

        track_boxes = np.array([t.box for t in self.tracks]).reshape(-1, 4)
        pairs = greedy_match(iou_matrix(track_boxes, detections.xyxy), self.iou_threshold)

        ids = np.full(len(detections), -1, dtype=int)
        matched_tracks = set()
        for row, col in pairs:
            track = self.tracks[row]
            track.box = detections.xyxy[col]
            track.missed = 0
            ids[col] = track.tracker_id
            matched_tracks.add(row)

        for i, track in enumerate(self.tracks):
            if i not in matched_tracks:
                track.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]

        for col in np.where(ids == -1)[0]:
            track = _Track(tracker_id=self._next_id, box=detections.xyxy[col])
            self._next_id += 1
            self.tracks.append(track)
            ids[col] = track.tracker_id

        detections.tracker_id = ids
        return detections
