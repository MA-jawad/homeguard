"""Build a synthetic test video from COCO val images (public data, nobody from home in it).

We have no recorded home clips on the shared lab PC, so the detector speed benchmark and the
fake RTSP camera use this video instead. Each picked image is letterboxed to 1280x720 and
held for --hold-s seconds, like a slideshow. Accuracy is NOT measured on this video (it has no
labels in video form); that comes from the COCO val mAP in benchmark_detect.py.

    uv run python scripts/make_coco_video.py
Output: ~/hg-data/videos/coco_loop.mp4 (H.264, keyframe every second so RTSP clients join fast)
"""

from __future__ import annotations

import argparse
import logging
import random
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

log = logging.getLogger("make_coco_video")


def letterbox(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """Fit the image inside width x height without stretching; pad the rest with black."""
    h, w = img.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((height, width, 3), np.uint8)
    x, y = (width - new_w) // 2, (height - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--hold-s", type=float, default=1.0, help="how long each image stays on screen")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--seed", type=int, default=0, help="fixed seed so the video is reproducible")
    args = parser.parse_args()
    setup_logging()

    root = data_dir() / "datasets" / "coco_val2017"
    labels_dir = root / "labels" / "val2017"
    images_dir = root / "images" / "val2017"
    # Only images that contain at least one of our 4 classes: an empty street scene tells
    # us little about detector cost, which grows with the number of boxes.
    candidates = sorted(p for p in labels_dir.glob("*.txt") if p.stat().st_size > 0)
    n_images = int(args.seconds / args.hold_s)
    picked = random.Random(args.seed).sample(candidates, n_images)

    out = data_dir() / "videos" / "coco_loop.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Pipe raw BGR frames into ffmpeg so we get H.264 (OpenCV's writer only offers mp4v here),
    # which every RTSP client, MediaMTX and phone/browser player understands.
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{args.width}x{args.height}", "-r", str(args.fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-g", str(args.fps), "-bf", "0",  # 1 s GOP; no B-frames, like most cameras
        str(out),
    ]
    frames_per_image = int(round(args.hold_s * args.fps))
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        for label_path in picked:
            img = cv2.imread(str(images_dir / f"{label_path.stem}.jpg"))
            frame = letterbox(img, args.width, args.height).tobytes()
            for _ in range(frames_per_image):
                proc.stdin.write(frame)
        proc.stdin.close()
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed with code {proc.returncode}")
    log.info("wrote %d images x %d frames -> %s", len(picked), frames_per_image, out)


if __name__ == "__main__":
    main()
