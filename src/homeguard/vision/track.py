"""Multi-object tracking: give each detected person/vehicle a stable ID across frames.

Wraps ByteTrack from Roboflow's `trackers` package (the ByteTrack that used to live in
supervision moved there). Input and output are supervision.Detections, so the detector, the
tracker and the rules stay independent.

ByteTrack in one paragraph: each track has a Kalman filter that predicts where its box will
be in the next frame. New detections are matched to predicted boxes by IoU with the
Hungarian (optimal) assignment, first using confident boxes, then using LOW-confidence boxes
for the tracks still unmatched; that second stage keeps people tracked while they are partly
hidden. Tracks without a match are kept for `lost_track_buffer` frames before being dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from homeguard.config import CONFIG_DIR, ConfigError, load_yaml
from homeguard.vision.iou_tracker import IouTracker


@dataclass(frozen=True)
class IouBaselineConfig:
    iou_threshold: float = 0.3
    max_missed: int = 5


@dataclass(frozen=True)
class TrackerConfig:
    tracker: str = "bytetrack"
    frame_rate: float = 30.0
    track_activation_threshold: float = 0.5
    high_conf_det_threshold: float = 0.5
    low_conf_det_threshold: float = 0.1
    use_low_conf_stage: bool = True
    lost_track_buffer: int = 30
    minimum_iou_threshold: float = 0.2
    minimum_consecutive_frames: int = 2
    iou_baseline: IouBaselineConfig = field(default_factory=IouBaselineConfig)


def load_tracker_config(path: Path | None = None, **overrides: object) -> TrackerConfig:
    """Read configs/tracker.yaml. Keyword overrides (not None) win over the file."""
    data = load_yaml(path or CONFIG_DIR / "tracker.yaml")
    data.update({k: v for k, v in overrides.items() if v is not None})
    known = {f.name for f in fields(TrackerConfig)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"unknown tracker settings: {sorted(unknown)}")
    data["iou_baseline"] = IouBaselineConfig(**(data.get("iou_baseline") or {}))
    cfg = TrackerConfig(**data)
    if cfg.tracker not in ("bytetrack", "iou"):
        raise ConfigError(f"tracker must be 'bytetrack' or 'iou', got {cfg.tracker!r}")
    if cfg.low_conf_det_threshold > cfg.high_conf_det_threshold:
        raise ConfigError("low_conf_det_threshold must not be above high_conf_det_threshold")
    return cfg


class Tracker:
    """update(detections) -> the same detections with tracker_id, only for confirmed tracks."""

    def __init__(self, cfg: TrackerConfig) -> None:
        self.cfg = cfg
        if cfg.tracker == "iou":
            self._impl = IouTracker(
                iou_threshold=cfg.iou_baseline.iou_threshold,
                activation_threshold=cfg.track_activation_threshold,
                max_missed=cfg.iou_baseline.max_missed,
            )
        else:
            self._impl = ByteTrackTracker(
                lost_track_buffer=cfg.lost_track_buffer,
                frame_rate=cfg.frame_rate,
                track_activation_threshold=cfg.track_activation_threshold,
                minimum_consecutive_frames=cfg.minimum_consecutive_frames,
                minimum_iou_threshold=cfg.minimum_iou_threshold,
                high_conf_det_threshold=cfg.high_conf_det_threshold,
            )

    def update(self, detections: sv.Detections) -> sv.Detections:
        if len(detections) and detections.confidence is not None:
            # Lowest score we trust at all; and without the second stage, nothing below "high".
            floor = self.cfg.low_conf_det_threshold if self.cfg.use_low_conf_stage else self.cfg.high_conf_det_threshold
            detections = detections[detections.confidence >= floor]
        tracked = self._impl.update(detections)
        if len(tracked) == 0 or tracked.tracker_id is None:
            empty = sv.Detections.empty()
            empty.tracker_id = np.array([], dtype=int)  # callers can always read tracker_id
            return empty
        # ByteTrack also returns boxes it did not assign (tracker_id -1): unconfirmed new
        # tracks and unmatched low-confidence boxes. Downstream code only wants real tracks.
        return tracked[tracked.tracker_id >= 0]

    def reset(self) -> None:
        self._impl.reset()
