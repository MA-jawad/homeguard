"""Line-counting accuracy on PUBLIC MOT17 static sequences: pipeline counts vs ground-truth counts.

    uv run python scripts/eval_counting_mot17.py

Lines: the `count:` lines in configs/eval/mot17_zones.yaml (MOT17-04 street, MOT17-09 walkway,
MOT17-02 middle; MOT17-02 is the held-out sequence of the event replay test).
Ground truth: the same LineCounter fed MOT17's annotated pedestrian tracks (consider flag, visibility
>= 0.25, like eval_events_mot17.py). Pipeline: YOLO26m -> ByteTrack -> LineCounter.

Two views: TOTALS per line and direction (what a daily count shows; errors in opposite directions can
cancel), and individual CROSSINGS matched by direction, time (<= 1 s) and position (<= 0.1), which
shows misses and extra counts separately.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import cv2
import numpy as np

from eval_events_mot17 import SEQUENCES, T0, ZONES, gt_tracks, seq_info
from homeguard import eval_models
from homeguard.config import data_dir
from homeguard.events.counting import LineCounter, load_count_lines
from homeguard.events.geometry import anchor
from homeguard.logging_setup import setup_logging
from homeguard.pipeline import Pipeline, load_pipeline_config


def count(cam: str, seq: str, frames_tracks) -> list:
    folder, fps, n, w, h = seq_info(seq)
    counter = LineCounter([ln for ln in load_count_lines(ZONES) if ln.camera == cam])
    crossings = []
    for f in range(1, n + 1):
        tracks = frames_tracks(f)
        for c in counter.update(cam, T0 + timedelta(seconds=(f - 1) / fps), w, h, tracks):
            box = next(b for tid, _, b in tracks if tid == c.track_id)
            crossings.append((c.line, c.direction, (f - 1) / fps, anchor(box, w, h)))
    return crossings


def match(gt: list, pred: list) -> tuple[int, int, int]:
    pairs = sorted((abs(g[2] - p[2]), i, j) for i, g in enumerate(gt) for j, p in enumerate(pred)
                   if g[0] == p[0] and g[1] == p[1] and abs(g[2] - p[2]) <= 1.0
                   and np.hypot(g[3][0] - p[3][0], g[3][1] - p[3][1]) <= 0.1)
    used_g, used_p = set(), set()
    for _, i, j in pairs:
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
    return len(used_g), len(gt) - len(used_g), len(pred) - len(used_p)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--relink", default="position", choices=["off", "position", "reid"])
    args = parser.parse_args()
    setup_logging(level="WARNING")
    cfg = load_pipeline_config(cameras=list(SEQUENCES), snapshots=False, event_dir=str(data_dir() / "tmp" / "eval_events"),
                               relink=args.relink)
    result = {"date": datetime.now().isoformat(timespec="seconds"), "relink": args.relink, "sequences": {}}
    for cam, seq in SEQUENCES.items():
        folder, fps, n, w, h = seq_info(seq)
        gt = gt_tracks(folder)
        gt_cross = count(cam, seq, lambda f: [(o.track_id, "person", o.box) for o in gt.get(f, [])])

        pipe = Pipeline(cfg, with_face=False, with_reid=False,
                        **eval_models.pipeline_kwargs())
        pipe.camera(cam, fps=fps)

        def pipeline_tracks(f):
            frame = cv2.imread(str(folder / "img1" / f"{f:06d}.jpg"))
            _, _, tracked = pipe.process(cam, frame, T0 + timedelta(seconds=(f - 1) / fps))
            names = tracked.data.get("class_name", [])
            return [(int(t), str(c), tuple(b)) for t, c, b in zip(tracked.tracker_id, names, tracked.xyxy)]

        pred_cross = count(cam, seq, pipeline_tracks)
        per_line = {}
        for line in sorted({c[0] for c in gt_cross + pred_cross}):
            for d in ("in", "out"):
                g = [c for c in gt_cross if c[0] == line and c[1] == d]
                p = [c for c in pred_cross if c[0] == line and c[1] == d]
                correct, missed, extra = match(g, p)
                per_line[f"{line}_{d}"] = {"gt_total": len(g), "pipeline_total": len(p), "correct": correct,
                                           "missed": missed, "extra": extra}
        result["sequences"][seq] = per_line
        print(seq, json.dumps(per_line))
    out = data_dir() / "logs" / f"eval_counting_mot17_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
