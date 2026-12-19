"""The dashboard's live view WITH what the pipeline sees: boxes, track ids, zones, counting lines and
today's IN / OUT per line.

Why the boxes are drawn on the PROCESSED frame and not on the camera's newest frame: the pipeline
skips frames (profile frame_skip) and needs time per frame, so the newest camera frame is a little
ahead of the newest tracks. Drawing old boxes on a newer picture makes them trail behind people.
Keeping the frame the tracks were computed on, together with the tracks, means a box always sits on
its person; the live view is then at most one processed frame behind the camera.

Only references are stored (one frame per camera); nothing here touches the camera loop's timing,
and the drawing happens in the dashboard thread when a browser asks for a picture.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

# BGR colours per class: people stand out, vehicles are calmer.
CLASS_COLOURS = {"person": (60, 200, 255), "bicycle": (80, 220, 80), "motorcycle": (80, 220, 80),
                 "car": (255, 170, 60)}
OTHER_COLOUR = (200, 200, 200)
ZONE_COLOUR = (0, 140, 255)
LINE_COLOUR = (255, 0, 255)


@dataclass(frozen=True)
class LiveView:
    frame: np.ndarray          # the frame the tracks below were computed on
    boxes: np.ndarray          # (N, 4) xyxy in that frame's pixels
    track_ids: list[int]
    classes: list[str]


class LiveViews:
    """Newest processed frame + its tracks per camera. Written by the camera loop, read by the dashboard."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._views: dict[str, LiveView] = {}

    def update(self, camera: str, frame: np.ndarray, tracked) -> None:
        """tracked: the supervision Detections the pipeline returned for this frame (tracker ids set)."""
        n = len(tracked) if tracked is not None else 0
        if n:
            ids = [int(t) for t in tracked.tracker_id] if tracked.tracker_id is not None else [-1] * n
            names = tracked.data.get("class_name", np.array([""] * n))
            view = LiveView(frame, np.asarray(tracked.xyxy, dtype=float).copy(), ids, [str(c) for c in names])
        else:
            view = LiveView(frame, np.zeros((0, 4)), [], [])
        with self._lock:
            self._views[camera] = view

    def get(self, camera: str) -> LiveView | None:
        with self._lock:
            return self._views.get(camera)


def _label(img: np.ndarray, text: str, x: int, y: int, colour: tuple, scale: float) -> None:
    """Text on a filled box, so it stays readable on any background."""
    thick = max(1, int(round(scale * 2)))
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    y = max(y, h + base + 2)
    cv2.rectangle(img, (x, y - h - base - 4), (x + w + 6, y), colour, -1)
    cv2.putText(img, text, (x + 3, y - base - 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)


def draw_live(view: LiveView, zones: dict[str, list] | None = None, lines: dict[str, dict] | None = None,
              totals: dict[str, dict[str, int]] | None = None) -> np.ndarray:
    """A copy of the view's frame with zones (normalised polygons), counting lines (normalised a, b) with
    their IN / OUT totals, and every track's box and id. The camera's own frame is never modified."""
    img = view.frame.copy()
    h, w = img.shape[:2]
    # Text and lines grow with the picture: the dashboard shows a 1080p camera at ~500 px wide, where
    # 1080p-sized labels would be unreadable.
    scale = max(0.5, w / 1000)
    thick = max(2, int(round(w / 400)))
    if zones:
        shade = img.copy()
        for name, poly in zones.items():
            pts = np.array([[x * w, y * h] for x, y in poly], np.int32)
            cv2.fillPoly(shade, [pts], ZONE_COLOUR)
        img = cv2.addWeighted(shade, 0.18, img, 0.82, 0)  # see-through, so people in the zone stay visible
        for name, poly in zones.items():
            pts = np.array([[x * w, y * h] for x, y in poly], np.int32)
            cv2.polylines(img, [pts], True, ZONE_COLOUR, thick, cv2.LINE_AA)
            _label(img, name, int(pts[:, 0].min()), int(pts[:, 1].min()), ZONE_COLOUR, scale * 0.8)
    for name, ln in (lines or {}).items():
        a = (int(ln["a"][0] * w), int(ln["a"][1] * h))
        b = (int(ln["b"][0] * w), int(ln["b"][1] * h))
        cv2.line(img, a, b, LINE_COLOUR, thick + 1, cv2.LINE_AA)
        t = (totals or {}).get(name, {"in": 0, "out": 0})
        _label(img, f"{name}  IN {t.get('in', 0)}  OUT {t.get('out', 0)}", min(a[0], b[0]),
               min(a[1], b[1]) - thick * 2, LINE_COLOUR, scale)
    for (x1, y1, x2, y2), tid, cls in zip(view.boxes.astype(int), view.track_ids, view.classes):
        colour = CLASS_COLOURS.get(cls, OTHER_COLOUR)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, thick, cv2.LINE_AA)
        _label(img, f"{cls} {tid}", x1, y1, colour, scale * 0.8)
    return img
