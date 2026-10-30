"""Small drawing helpers shared by the demo scripts (text panels on top of video frames)."""

from __future__ import annotations

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_lines(
    frame: np.ndarray,
    lines: list[str],
    origin: tuple[int, int] = (10, 10),
    scale: float = 0.7,
    color: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Draw text lines on a dark semi-transparent box so they stay readable on any scene.

    Draws in place and also returns the frame, so it can be used inline.
    """
    if not lines:
        return frame
    thickness = max(1, int(round(scale * 2)))
    sizes = [cv2.getTextSize(line, FONT, scale, thickness)[0] for line in lines]
    line_h = max(h for _, h in sizes) + int(12 * scale)
    box_w = max(w for w, _ in sizes) + 20
    box_h = line_h * len(lines) + 10
    x, y = origin
    x2, y2 = min(frame.shape[1], x + box_w), min(frame.shape[0], y + box_h)

    # Blend a black box at 55% so the video underneath is still visible.
    roi = frame[y:y2, x:x2]
    roi[:] = (roi * 0.45).astype(frame.dtype)

    for i, line in enumerate(lines):
        baseline_y = y + 5 + line_h * (i + 1) - int(6 * scale)
        cv2.putText(frame, line, (x + 10, baseline_y), FONT, scale, color, thickness, cv2.LINE_AA)
    return frame


def fit_width(frame: np.ndarray, max_width: int) -> np.ndarray:
    """Shrink a frame to max_width (keeping aspect ratio) so a 1080p feed fits on screen."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    return cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
