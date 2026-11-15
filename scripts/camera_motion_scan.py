"""Measure the camera-motion signal (homeguard/vision/camera_motion.py) on video files or MOT17 image folders.

    uv run --no-sync python scripts/camera_motion_scan.py --out scan.json clip1.avi MOT17-05 ...   (or --list files.txt)

For each source it samples frames at about `--fps` (default 10, like the pipeline) and stores per sample: time,
speed (picture-diagonals per second), the phase-correlation response and the support (share of the picture where the shift explains the change). CPU only; several
sources run in parallel. The thresholds in MotionConfig were chosen from these numbers on DEV footage only.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from homeguard.vision.camera_motion import measure, small_grey


def frames_of(source: Path, fps: float):
    """Yield (time in seconds, BGR frame) at about `fps`: a video file, or a MOT17 sequence folder (img1/*.jpg)."""
    if source.is_dir():
        info = dict(line.split("=", 1) for line in (source / "seqinfo.ini").read_text().splitlines() if "=" in line)
        rate = float(info["frameRate"])
        step = max(1, round(rate / fps))
        for i, img in enumerate(sorted((source / "img1").glob("*.jpg"))):
            if i % step == 0:
                yield i / rate, cv2.imread(str(img))
        return
    cap = cv2.VideoCapture(str(source))
    rate = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(rate / fps))
    i = 0
    while True:
        if not cap.grab():      # grab() decodes without converting; retrieve() only for the frames we keep
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                yield i / rate, frame
        i += 1


def scan(args: tuple[str, float]) -> tuple[str, list]:
    source, fps = Path(args[0]), args[1]
    rows, prev = [], None
    for t, frame in frames_of(source, fps):
        cur = small_grey(frame)
        if prev is not None:
            speed, response, support = measure(prev[1], cur, t - prev[0])
            rows.append((round(t, 2), round(speed, 4), round(response, 3), round(support, 3)))
        prev = (t, cur)
    return str(source), rows   # the full path: datasets reuse file names (Subject 1/Fall/01.mp4, Subject 2/...)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="*", type=Path)
    ap.add_argument("--list", type=Path, help="a text file with one source path per line (paths with spaces)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    sources = list(args.sources) + ([Path(ln) for ln in args.list.read_text().splitlines() if ln.strip()] if args.list else [])
    with ProcessPoolExecutor(args.workers) as pool:
        result = dict(pool.map(scan, [(str(s), args.fps) for s in sources]))
    args.out.write_text(json.dumps(result))
    print(f"{len(result)} sources -> {args.out}")


if __name__ == "__main__":
    main()
