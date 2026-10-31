"""Camera health from the image itself: covered (dark or featureless) and moved (view changed).

Covered: a hand, tape or a cloth over the lens gives a frame that is very dark, or has almost no
detail (variance of the Laplacian near 0, the same blur measure as the face gate).

Moved: someone turns the camera away. We keep an EDGE map of the normal view (Canny edges of a
small grey image) and check how many of those edges are still there now, allowing 2 px of slack.
Edges (walls, the gate, the road border) survive lighting changes much better than raw pixels,
so day/night brightness changes do not look like a moved camera, but a new view does.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SMALL = (160, 90)  # analyse a tiny copy: enough for structure, cheap, and ignores noise


@dataclass(frozen=True)
class FrameHealth:
    brightness: float  # mean grey level 0..255
    detail: float      # variance of the Laplacian of the small grey image
    edges: np.ndarray  # bool edge map of the small image


def analyse_frame(frame: np.ndarray) -> FrameHealth:
    grey = cv2.cvtColor(cv2.resize(frame, SMALL, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(grey, (3, 3), 0)
    return FrameHealth(float(grey.mean()), float(cv2.Laplacian(grey, cv2.CV_64F).var()),
                       cv2.Canny(blurred, 50, 150) > 0)


def edge_overlap(reference: np.ndarray, current: np.ndarray, slack_px: int = 2) -> float:
    """How much of the reference view's structure is still there, corrected for chance.

    raw = share of the reference's edge pixels that have an edge within slack_px now.
    A busy image matches many edges by pure chance (its dilated edges cover much of the frame), so
    we subtract that chance level: (raw - chance) / (1 - chance), where chance = share of the frame
    covered by the dilated current edges. About 1 = same view, about 0 = no better than any other
    view. (Measured on a synthetic busy scene: a different view had raw 0.58, the same view at half
    brightness 0.92; only the corrected score separates them cleanly.)"""
    if reference.sum() == 0:
        return 1.0  # nothing to compare (featureless reference): cannot judge
    kernel = np.ones((2 * slack_px + 1, 2 * slack_px + 1), np.uint8)
    near_current = cv2.dilate(current.astype(np.uint8), kernel) > 0
    raw = float((reference & near_current).sum() / reference.sum())
    chance = float(near_current.mean())
    if chance >= 1.0:
        return 0.0
    return max(0.0, (raw - chance) / (1.0 - chance))


@dataclass
class TamperConfig:
    dark_brightness: float = 15.0   # mean grey below this = covered/black
    min_detail: float = 20.0        # Laplacian variance below this = featureless (lens covered)
    moved_overlap: float = 0.35     # edge overlap below this = view changed
    refresh_overlap: float = 0.8    # above this the view is "the same": slowly refresh the reference
    refresh_every_s: float = 600.0  # how often a matching frame may become the new reference


class TamperMonitor:
    """Per-camera state: the reference view, and the latest covered / moved verdicts."""

    def __init__(self, cfg: TamperConfig) -> None:
        self.cfg = cfg
        self.reference: np.ndarray | None = None
        self.reference_t: float | None = None

    def covered(self, h: FrameHealth) -> bool:
        return h.brightness < self.cfg.dark_brightness or h.detail < self.cfg.min_detail

    def check(self, frame: np.ndarray, now: float) -> tuple[bool, bool, float]:
        """-> (covered, moved, overlap). The reference is taken from the first good frame and
        refreshed now and then while the view still matches (slow changes: seasons, a new car)."""
        h = analyse_frame(frame)
        if self.covered(h):
            return True, False, float("nan")  # a covered frame says nothing about the view
        if self.reference is None:
            self.reference, self.reference_t = h.edges, now
            return False, False, 1.0
        overlap = edge_overlap(self.reference, h.edges)
        if overlap >= self.cfg.refresh_overlap and now - self.reference_t >= self.cfg.refresh_every_s:
            self.reference, self.reference_t = h.edges, now
        return False, overlap < self.cfg.moved_overlap, overlap

    def accept_new_view(self, frame: np.ndarray, now: float) -> None:
        """After a person checks a "moved" alert and the new view is intended, make it the reference."""
        self.reference, self.reference_t = analyse_frame(frame).edges, now
