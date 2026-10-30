"""Live detection on a camera: CameraReader -> Detector -> boxes on screen.

    uv run python scripts/run_detect_live.py --camera replay            # needs scripts/fake_camera.py
    uv run python scripts/run_detect_live.py --camera phone --model yolo26n.pt
    uv run python scripts/run_detect_live.py --camera replay --headless --seconds 60
Headless mode shows nothing and prints a summary (processed fps, frame age, latency).
Keys in the window: q / Esc quits.
"""

from __future__ import annotations

import argparse
import logging
import time

import cv2
import numpy as np
import supervision as sv
import torch

from homeguard.config import get_camera
from homeguard.ingest.reader import CameraReader
from homeguard.logging_setup import setup_logging
from homeguard.vision.detect import Detector, load_detector_config
from overlay import draw_lines, fit_width

log = logging.getLogger("run_detect_live")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="replay")
    parser.add_argument("--model", help="override detector.yaml, e.g. yolo26n.pt")
    parser.add_argument("--fp32", action="store_true", help="force FP32 instead of the config's FP16")
    parser.add_argument("--headless", action="store_true", help="no window; print a summary at the end")
    parser.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = until q)")
    parser.add_argument("--max-width", type=int, default=1280)
    args = parser.parse_args()
    setup_logging()

    cam = get_camera(args.camera)
    detector = Detector(load_detector_config(model=args.model, half=False if args.fp32 else None))
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_padding=4)
    window = f"HomeGuard detect - {cam.name}"

    ages_ms: list[float] = []      # how old the frame was when detection finished
    detect_ms: list[float] = []
    with CameraReader(cam) as reader:
        if not reader.wait_first_frame(cam.open_timeout_s + 5):
            raise SystemExit(f"no frame from {cam.safe_url}")
        frame, _, last_id = reader.read_latest()
        detector.warmup(frame)

        start = time.monotonic()
        processed = 0
        while not args.seconds or time.monotonic() - start < args.seconds:
            item = reader.read_latest(newer_than=last_id)
            if item is None:
                time.sleep(0.001)
                if not args.headless and cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue
            frame, grabbed_at, last_id = item
            detections, times = detector.detect_timed(frame)
            ages_ms.append((time.monotonic() - grabbed_at) * 1000)
            detect_ms.append(times.total)
            processed += 1

            if args.headless:
                continue
            labels = [f"{name} {conf:.2f}" for name, conf in zip(detections.data["class_name"], detections.confidence)]
            view = box_annotator.annotate(frame.copy(), detections)  # copy: the reader's frame is shared
            view = label_annotator.annotate(view, detections, labels)
            s = reader.stats()
            proc_fps = processed / max(time.monotonic() - start, 1e-6)
            draw_lines(view, [
                f"{cam.id}  camera {s.fps:4.1f} fps   processed {proc_fps:4.1f} fps",
                f"detect {times.total:5.1f} ms (infer {times.inference:4.1f})  {detector.cfg.model}",
                f"frame age at result {ages_ms[-1]:4.0f} ms   objects {len(detections)}",
            ], scale=0.6)
            cv2.imshow(window, fit_width(view, args.max_width))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        elapsed = time.monotonic() - start
        stats = reader.stats()
    cv2.destroyAllWindows()

    if processed:
        a, d = np.array(ages_ms), np.array(detect_ms)
        print(f"{cam.id} / {detector.cfg.model} {'FP16' if detector.half else 'FP32'}: "
              f"processed {processed} frames in {elapsed:.1f} s ({processed / elapsed:.1f} fps), "
              f"camera delivered {stats.frames_total}, reconnects {stats.reconnects}")
        print(f"detect ms p50 {np.percentile(d, 50):.1f} p95 {np.percentile(d, 95):.1f}; "
              f"frame age at result ms p50 {np.percentile(a, 50):.1f} p95 {np.percentile(a, 95):.1f}")
        if torch.cuda.is_available():
            # PyTorch's own view only; nvidia-smi also counts the CUDA context and cached blocks.
            print(f"torch peak allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MB, "
                  f"peak reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
