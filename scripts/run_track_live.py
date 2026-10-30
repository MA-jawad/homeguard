"""Live tracking: CameraReader -> Detector -> ByteTrack, with IDs and short trails on screen.

    uv run python scripts/run_track_live.py --camera replay           # needs scripts/fake_camera.py
    uv run python scripts/run_track_live.py --camera replay --stride 2
    uv run python scripts/run_track_live.py --camera replay --headless --seconds 60
Keys in the window: q / Esc quits.

The detector runs with conf = the tracker's low_conf_det_threshold (not detector.yaml's 0.35),
because ByteTrack's second stage needs the low-score boxes. Only confirmed tracks are drawn.
"""

from __future__ import annotations

import argparse
import logging
import time

import cv2
import numpy as np
import supervision as sv

from homeguard.config import get_camera
from homeguard.ingest.reader import CameraReader
from homeguard.logging_setup import setup_logging
from homeguard.vision.detect import Detector, load_detector_config
from homeguard.vision.track import Tracker, load_tracker_config
from overlay import draw_lines, fit_width

log = logging.getLogger("run_track_live")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="replay")
    parser.add_argument("--model", help="override detector.yaml, e.g. yolo26n.pt")
    parser.add_argument("--tracker", choices=["bytetrack", "iou"], help="override tracker.yaml")
    parser.add_argument("--stride", type=int, default=1, help="process every Nth camera frame")
    parser.add_argument("--headless", action="store_true", help="no window; print a summary at the end")
    parser.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = until q)")
    parser.add_argument("--max-width", type=int, default=1280)
    args = parser.parse_args()
    setup_logging()

    cam = get_camera(args.camera)
    # The tracker sees one frame per `stride` camera frames, so its clock runs that much slower.
    track_cfg = load_tracker_config(tracker=args.tracker, frame_rate=cam.expected_fps / args.stride)
    detector = Detector(load_detector_config(model=args.model, conf=track_cfg.low_conf_det_threshold))
    tracker = Tracker(track_cfg)

    box_annotator = sv.BoxAnnotator(thickness=2, color_lookup=sv.ColorLookup.TRACK)
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_padding=4, color_lookup=sv.ColorLookup.TRACK)
    trace_annotator = sv.TraceAnnotator(trace_length=30, thickness=2, color_lookup=sv.ColorLookup.TRACK)
    window = f"HomeGuard track - {cam.name}"

    detect_ms: list[float] = []
    track_ms: list[float] = []
    seen_ids: set[int] = set()
    with CameraReader(cam) as reader:
        if not reader.wait_first_frame(cam.open_timeout_s + 5):
            raise SystemExit(f"no frame from {cam.safe_url}")
        frame, _, last_id = reader.read_latest()
        detector.warmup(frame)

        start = time.monotonic()
        processed = 0
        while not args.seconds or time.monotonic() - start < args.seconds:
            # Wait until `stride` new camera frames have arrived, then take the newest.
            item = reader.read_latest(newer_than=last_id + args.stride - 1)
            if item is None:
                time.sleep(0.001)
                if not args.headless and cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue
            frame, _, last_id = item
            detections, times = detector.detect_timed(frame)
            t0 = time.perf_counter()
            tracked = tracker.update(detections)
            track_ms.append((time.perf_counter() - t0) * 1000)
            detect_ms.append(times.total)
            seen_ids.update(int(i) for i in tracked.tracker_id)
            processed += 1

            if args.headless:
                continue
            labels = [f"#{tid} {name} {conf:.2f}" for tid, name, conf in
                      zip(tracked.tracker_id, tracked.data.get("class_name", []), tracked.confidence)]
            view = frame.copy()  # the reader's frame is shared: never draw on it
            view = trace_annotator.annotate(view, tracked)
            view = box_annotator.annotate(view, tracked)
            view = label_annotator.annotate(view, tracked, labels)
            proc_fps = processed / max(time.monotonic() - start, 1e-6)
            draw_lines(view, [
                f"{cam.id}  processed {proc_fps:4.1f} fps (stride {args.stride})   {track_cfg.tracker}",
                f"detect {times.total:5.1f} ms   track {track_ms[-1]:4.2f} ms",
                f"tracks now {len(tracked)}   IDs so far {len(seen_ids)}",
            ], scale=0.6)
            cv2.imshow(window, fit_width(view, args.max_width))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        elapsed = time.monotonic() - start
        stats = reader.stats()
    cv2.destroyAllWindows()

    if processed:
        d, t = np.array(detect_ms), np.array(track_ms)
        print(f"{cam.id} / {detector.cfg.model} + {track_cfg.tracker} (stride {args.stride}): processed {processed} "
              f"frames in {elapsed:.1f} s ({processed / elapsed:.1f} fps), reconnects {stats.reconnects}")
        print(f"detect ms p50 {np.percentile(d, 50):.1f} p95 {np.percentile(d, 95):.1f}; "
              f"track ms p50 {np.percentile(t, 50):.2f} p95 {np.percentile(t, 95):.2f}; unique IDs {len(seen_ids)}")


if __name__ == "__main__":
    main()
