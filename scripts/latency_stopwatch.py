"""Glass-to-glass latency test: point the camera at this window's clock.

The window shows a large clock (PC time, ms) on the left and the live camera picture on the
right. Aim the phone at the left half: the camera picture then contains an OLDER copy of
the clock. Live clock minus clock-in-the-picture = full latency (sensor, encode, Wi-Fi,
decode, display). Press s to save a screenshot, then read both clocks from the image.

    uv run python scripts/latency_stopwatch.py --camera phone
Keys: s saves a screenshot to ~/hg-data/logs/stopwatch/, q / Esc quits.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime

import cv2
import numpy as np

from homeguard.config import data_dir, get_camera
from homeguard.ingest.reader import CameraReader
from homeguard.logging_setup import setup_logging
from overlay import FONT, draw_lines

log = logging.getLogger("latency_stopwatch")
PANEL_W, PANEL_H = 640, 480


def clock_panel(now: datetime) -> np.ndarray:
    """White panel with black digits: high contrast so the phone camera can read it."""
    panel = np.full((PANEL_H, PANEL_W, 3), 255, np.uint8)
    text = now.strftime("%S.") + f"{now.microsecond // 1000:03d}"
    cv2.putText(panel, text, (40, 290), FONT, 4.0, (0, 0, 0), 10, cv2.LINE_AA)
    cv2.putText(panel, now.strftime("%H:%M"), (40, 120), FONT, 1.5, (0, 0, 0), 3, cv2.LINE_AA)
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="phone")
    args = parser.parse_args()
    setup_logging()

    cam = get_camera(args.camera)
    out_dir = data_dir() / "logs" / "stopwatch"
    window = "HomeGuard latency stopwatch"

    # Full screen: nothing else on the desktop can end up in the camera's view or the screenshot.
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    with CameraReader(cam) as reader:
        if not reader.wait_first_frame(cam.open_timeout_s + 5):
            raise SystemExit(f"no frame from {cam.safe_url}")
        while True:
            item = reader.read_latest()
            cam_view = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
            age_ms = 0.0
            if item is not None:
                frame, _, _ = item
                cam_view = cv2.resize(frame, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
                age_ms = 1000 * (reader.frame_age() or 0)
            draw_lines(cam_view, [f"camera view   reader frame age {age_ms:.0f} ms"], scale=0.6)

            # Draw the clock last, right before imshow, so it is as close to "now" as possible.
            canvas = np.hstack([clock_panel(datetime.now()), cam_view])
            cv2.imshow(window, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                out_dir.mkdir(parents=True, exist_ok=True)
                path = out_dir / f"stopwatch_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
                cv2.imwrite(str(path), canvas)
                log.info("saved %s (frame age at save: %.0f ms)", path, age_ms)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
