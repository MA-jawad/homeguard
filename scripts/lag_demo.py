"""Show why the threaded latest-frame reader exists: naive VideoCapture vs CameraReader.

Both loops pretend to be a slow model (100 ms of "work" per frame) for 60 s each.

How lag is measured: every RTSP frame carries a presentation timestamp (PTS), the moment
the camera says it was captured, in stream time. For a frame handed to the consumer:
    lag = (wall time now - PTS)  minus the smallest such value seen in that run.
Subtracting the minimum removes the unknown clock offset between phone and PC, so the
number is "how much older than the freshest frame we ever got", i.e. the lag our loop ADDS.
Absolute glass-to-glass latency is measured separately with latency_stopwatch.py.

    uv run python scripts/lag_demo.py --camera phone --seconds 60 --work-ms 100
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from datetime import datetime

import cv2
import numpy as np

from homeguard.config import CameraConfig, data_dir, get_camera
from homeguard.ingest.reader import CameraReader, open_opencv_capture
from homeguard.logging_setup import setup_logging

log = logging.getLogger("lag_demo")


class PtsRecordingCapture:
    """Wraps a VideoCapture and remembers the PTS (ms) of every frame it returns.

    CameraReader numbers frames 1, 2, 3... per successful read, so frame_id N matches
    pts_ms[N - 1] as long as there is a single connection (true for a 60 s demo).
    """

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self.cap = cap
        self.pts_ms: list[float] = []

    def isOpened(self) -> bool:
        return self.cap.isOpened()

    def read(self) -> tuple[bool, np.ndarray | None]:
        ok, frame = self.cap.read()
        if ok:
            self.pts_ms.append(self.cap.get(cv2.CAP_PROP_POS_MSEC))
        return ok, frame

    def release(self) -> None:
        self.cap.release()


def summarize(name: str, raw_lag_s: list[float], extra: dict[str, float]) -> dict[str, float]:
    lag = np.array(raw_lag_s) - min(raw_lag_s)
    row = {
        "mode": name,
        "frames_processed": len(lag),
        "lag_p50_ms": float(np.percentile(lag, 50) * 1000),
        "lag_p95_ms": float(np.percentile(lag, 95) * 1000),
        "lag_max_ms": float(lag.max() * 1000),
        "lag_last_ms": float(lag[-1] * 1000),
        **extra,
    }
    log.info("%s: %s", name, {k: round(v, 1) if isinstance(v, float) else v for k, v in row.items()})
    return row


def run_naive(cam: CameraConfig, seconds: float, work_s: float) -> dict[str, float]:
    """Read in order, do slow work, repeat. Frames queue up in FFmpeg and socket buffers."""
    cap = open_opencv_capture(cam)
    if not cap.isOpened():
        raise SystemExit(f"could not open {cam.safe_url}")
    raw_lag: list[float] = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        ok, _ = cap.read()
        if not ok:
            log.warning("naive: read failed")
            break
        raw_lag.append(time.monotonic() - cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        time.sleep(work_s)  # stand-in for detection
    cap.release()
    return summarize("naive", raw_lag, {})


def run_reader(cam: CameraConfig, seconds: float, work_s: float) -> dict[str, float]:
    """Same slow work, but frames come from CameraReader, which keeps only the newest."""
    wrappers: list[PtsRecordingCapture] = []

    def factory(c: CameraConfig) -> PtsRecordingCapture:
        w = PtsRecordingCapture(open_opencv_capture(c))
        wrappers.append(w)
        return w

    raw_lag: list[float] = []
    ages: list[float] = []
    with CameraReader(cam, capture_factory=factory) as reader:
        if not reader.wait_first_frame(cam.open_timeout_s + 5):
            raise SystemExit(f"no frame from {cam.safe_url}")
        t0 = time.monotonic()
        last_id = 0
        while time.monotonic() - t0 < seconds:
            item = reader.read_latest(newer_than=last_id)
            if item is None:
                time.sleep(0.002)
                continue
            _, grabbed_at, last_id = item
            now = time.monotonic()
            ages.append(now - grabbed_at)
            if len(wrappers) == 1:  # PTS lookup is only valid without a reconnect
                raw_lag.append(now - wrappers[0].pts_ms[last_id - 1] / 1000)
            time.sleep(work_s)
        frames_received = reader.stats().frames_total
    age = np.array(ages)
    return summarize("reader", raw_lag, {
        "frames_received": frames_received,
        "frame_age_p50_ms": float(np.percentile(age, 50) * 1000),
        "frame_age_p95_ms": float(np.percentile(age, 95) * 1000),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="phone")
    parser.add_argument("--seconds", type=float, default=60.0, help="length of each run")
    parser.add_argument("--work-ms", type=float, default=100.0, help="fake processing time per frame")
    args = parser.parse_args()
    setup_logging()

    cam = get_camera(args.camera)
    results = [
        run_naive(cam, args.seconds, args.work_ms / 1000),
        run_reader(cam, args.seconds, args.work_ms / 1000),
    ]

    out = data_dir() / "logs" / f"lag_demo_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in results for k in r}, key=lambda k: (k != "mode", k))
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nresults written to {out}")
    for r in results:
        print(f"{r['mode']:>7}: lag p50 {r['lag_p50_ms']:7.0f} ms  p95 {r['lag_p95_ms']:7.0f} ms  "
              f"max {r['lag_max_ms']:7.0f} ms  processed {r['frames_processed']}")


if __name__ == "__main__":
    main()
