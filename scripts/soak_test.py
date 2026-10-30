"""Run one CameraReader for a long time and log its health to CSV, to catch slow failures.

Short demos hide problems that only show up over time: memory that keeps growing, a
stream that freezes after 20 minutes, reconnects that never succeed. Every second we
sample the reader; every --interval seconds we write one CSV row with the worst values.

    uv run python scripts/soak_test.py --camera phone --minutes 30 --interval 10
Output: ~/hg-data/logs/soak_<camera>_<timestamp>.csv (+ .log)
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from datetime import datetime

import psutil

from homeguard.config import data_dir, get_camera
from homeguard.ingest.reader import CameraReader
from homeguard.logging_setup import setup_logging

log = logging.getLogger("soak_test")

FIELDS = [
    "wall_time", "elapsed_s", "connected", "fps", "frame_age_ms", "max_frame_age_ms",
    "stale_samples", "frames_total", "frames_in_interval", "reconnects", "failed_attempts",
    "rss_mb", "cpu_percent", "last_error",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="phone")
    parser.add_argument("--minutes", type=float, default=30.0)
    parser.add_argument("--interval", type=float, default=10.0, help="seconds between CSV rows")
    args = parser.parse_args()

    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    log_dir = data_dir() / "logs"
    csv_path = log_dir / f"soak_{args.camera}_{stamp}.csv"
    setup_logging(log_file=csv_path.with_suffix(".log"))

    cam = get_camera(args.camera)
    proc = psutil.Process()
    proc.cpu_percent()  # first call only primes the counter

    with CameraReader(cam) as reader, csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        # Start the clock at the first frame, so the 2 s connection setup isn't counted as "stale".
        if not reader.wait_first_frame(cam.open_timeout_s + 5):
            log.warning("no first frame yet; soak starts anyway and will show stale samples")
        log.info("soak: %s for %.0f min, row every %.0f s -> %s", cam.id, args.minutes, args.interval, csv_path)

        start = time.monotonic()
        end = start + args.minutes * 60
        prev_frames = 0
        while time.monotonic() < end:
            # Sample once per second during the interval, so a 3 s freeze is not missed
            # just because it ended before the row was written.
            max_age, stale = 0.0, 0
            row_due = time.monotonic() + args.interval
            while time.monotonic() < min(row_due, end):
                age = reader.frame_age()
                max_age = max(max_age, age if age is not None else 0.0)
                stale += reader.is_stale()
                time.sleep(1.0)

            s = reader.stats()
            writer.writerow({
                "wall_time": datetime.now().isoformat(timespec="seconds"),
                "elapsed_s": round(time.monotonic() - start, 1),
                "connected": int(s.connected),
                "fps": round(s.fps, 2),
                "frame_age_ms": round(1000 * s.frame_age_s, 1) if s.frame_age_s is not None else "",
                "max_frame_age_ms": round(1000 * max_age, 1),
                "stale_samples": stale,
                "frames_total": s.frames_total,
                "frames_in_interval": s.frames_total - prev_frames,
                "reconnects": s.reconnects,
                "failed_attempts": s.failed_attempts,
                "rss_mb": round(proc.memory_info().rss / 2**20, 1),
                "cpu_percent": round(proc.cpu_percent(), 1),
                "last_error": s.last_error or "",
            })
            f.flush()  # so `tail` shows rows while it runs and a crash loses at most one row
            prev_frames = s.frames_total

        s = reader.stats()
    log.info("soak done: frames %d, reconnects %d, failed attempts %d", s.frames_total, s.reconnects, s.failed_attempts)


if __name__ == "__main__":
    main()
