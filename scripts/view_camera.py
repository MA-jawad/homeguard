"""Show one camera live with fps, frame age and reconnect count on top.

    uv run python scripts/view_camera.py --camera phone
Keys: q / Esc quits, s saves a snapshot to ~/hg-data/snapshots/.
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime

import cv2

from homeguard.config import data_dir, get_camera
from homeguard.ingest.reader import CameraReader
from homeguard.logging_setup import setup_logging
from overlay import draw_lines, fit_width

log = logging.getLogger("view_camera")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="phone", help="camera id from configs/cameras.yaml")
    parser.add_argument("--max-width", type=int, default=1280, help="shrink the window to this width")
    args = parser.parse_args()
    setup_logging()

    cam = get_camera(args.camera)
    window = f"HomeGuard - {cam.name}"
    snap_dir = data_dir() / "snapshots"

    with CameraReader(cam) as reader:
        if not reader.wait_first_frame(timeout=cam.open_timeout_s + 5):
            log.error("no frame from %s; is the stream up?", cam.safe_url)
            return
        last_id = 0
        while True:
            item = reader.read_latest(newer_than=last_id)
            if item is None:
                # Nothing new yet. waitKey also pumps the GUI so the window stays responsive.
                if cv2.waitKey(5) & 0xFF in (ord("q"), 27):
                    break
                continue
            frame, _, last_id = item
            s = reader.stats()
            view = fit_width(frame.copy(), args.max_width)  # copy: the reader's frame is shared
            draw_lines(view, [
                f"{cam.id}  {s.width}x{s.height}",
                f"fps {s.fps:5.1f}   age {1000 * (s.frame_age_s or 0):4.0f} ms",
                f"frames {s.frames_total}   reconnects {s.reconnects}",
                "STALE" if reader.is_stale() else "live",
            ])
            cv2.imshow(window, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                snap_dir.mkdir(parents=True, exist_ok=True)
                path = snap_dir / f"{cam.id}_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(str(path), frame)
                log.info("saved %s", path)
    cv2.destroyAllWindows()
    time.sleep(0.1)


if __name__ == "__main__":
    main()
