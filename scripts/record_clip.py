"""Record a clip from a camera into ~/hg-data/videos/ (never into the repo: it is home footage).

    uv run python scripts/record_clip.py --camera phone --seconds 75 --name bright
Prints the elapsed time every 5 s so you know where you are in the script of the clip.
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

log = logging.getLogger("record_clip")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="phone")
    parser.add_argument("--seconds", type=float, default=75.0)
    parser.add_argument("--name", required=True, help="short label, e.g. bright / dim / chair_moved")
    args = parser.parse_args()
    setup_logging()

    cam = get_camera(args.camera)
    out_dir = data_dir() / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{cam.id}_{args.name}_{datetime.now():%Y%m%d_%H%M%S}.mp4"

    with CameraReader(cam) as reader:
        if not reader.wait_first_frame(cam.open_timeout_s + 5):
            raise SystemExit(f"no frame from {cam.safe_url}")
        frame, _, last_id = reader.read_latest()
        h, w = frame.shape[:2]
        # mp4v plays everywhere OpenCV does; files are bigger than H.264 but this is test data.
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), cam.expected_fps, (w, h))
        if not writer.isOpened():
            raise SystemExit(f"could not open video writer for {path}")

        written, start, next_print = 0, time.monotonic(), 0.0
        log.info("recording %s for %.0f s -> %s", cam.id, args.seconds, path)
        while (elapsed := time.monotonic() - start) < args.seconds:
            # newer_than: write every new frame exactly once. The loop is far faster than
            # 30 fps, so in practice no frame is skipped; frames_total vs written shows it.
            item = reader.read_latest(newer_than=last_id)
            if item is None:
                time.sleep(0.002)
                continue
            frame, _, frame_id = item
            if frame_id > last_id + 1:
                log.debug("skipped %d frame(s)", frame_id - last_id - 1)
            last_id = frame_id
            writer.write(frame)
            written += 1
            if elapsed >= next_print:
                print(f"  t = {elapsed:4.0f} s", flush=True)
                next_print += 5
        writer.release()
        s = reader.stats()

    duration = time.monotonic() - start
    log.info("wrote %d frames in %.1f s (%.1f fps), reconnects %d -> %s",
             written, duration, written / duration, s.reconnects, path)


if __name__ == "__main__":
    main()
