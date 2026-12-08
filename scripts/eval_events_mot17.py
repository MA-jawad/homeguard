"""Event replay test on PUBLIC MOT17 static sequences: expected events vs the pipeline's events.

    uv run python scripts/eval_events_mot17.py          # MOT17-04 and MOT17-09, ~1 min on the GPU

Zones and lines: configs/eval/mot17_zones.yaml; rules: configs/eval/mot17_rules.yaml (line
crossings in each direction, a shop-front zone entry, a 10 s loitering zone).

EXPECTED events come from the ground truth: the same RuleEngine is fed MOT17's annotated
tracks (pedestrians marked "consider", visibility >= 0.25, since nobody can detect a person who is
90 % hidden). So the rule definitions are identical and only the input differs.
PIPELINE events come from the real per-frame pipeline (YOLO26m -> ByteTrack -> rules) on the
same frames, at the sequence's frame rate.

Matching, per rule: an expected and a pipeline event match if they are within the time tolerance
and their anchors (bottom centre of the box) are within 0.1 of the frame width. Greedy, closest in
time first. Unmatched expected = MISSED, unmatched pipeline = FALSE.
"""

from __future__ import annotations

import argparse
import configparser
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from homeguard import eval_models
from homeguard.config import REPO_ROOT, data_dir
from homeguard.events.geometry import anchor
from homeguard.events.rules import RuleEngine, TrackObs
from homeguard.events.trigger import Edge
from homeguard.logging_setup import setup_logging
from homeguard.pipeline import Pipeline, load_pipeline_config

log = logging.getLogger("eval_events_mot17")

SEQUENCES = {"mot04": "MOT17-04", "mot09": "MOT17-09", "mot02": "MOT17-02"}  # mot02 = held-out check
RULES = REPO_ROOT / "configs" / "eval" / "mot17_rules.yaml"
ZONES = REPO_ROOT / "configs" / "eval" / "mot17_zones.yaml"
T0 = datetime(2026, 11, 1, 12, 0, 0)  # daytime; the rules here do not depend on the hour
TOLERANCE_S = {"line_crossing": 1.0, "zone_intrusion": 1.5, "loitering": 3.0}
MAX_DIST = 0.1
MIN_VISIBILITY = 0.25


@dataclass
class Ev:
    rule_id: str
    type: str
    t: float      # seconds from the sequence start
    pos: tuple[float, float]
    track_id: int


def seq_info(seq: str) -> tuple[Path, float, int, int, int]:
    folder = data_dir() / "datasets" / "MOT17" / "train" / seq
    info = configparser.ConfigParser()
    info.read(folder / "seqinfo.ini")
    s = info["Sequence"]
    return folder, float(s["frameRate"]), int(s["seqLength"]), int(s["imWidth"]), int(s["imHeight"])


def gt_tracks(folder: Path, min_visibility: float = MIN_VISIBILITY) -> dict[int, list[TrackObs]]:
    """frame -> TrackObs list from gt.txt (frame, id, x, y, w, h, consider, class, visibility)."""
    gt = np.loadtxt(folder / "gt" / "gt.txt", delimiter=",")
    keep = (gt[:, 6] == 1) & (gt[:, 7] == 1) & (gt[:, 8] >= min_visibility)
    frames: dict[int, list[TrackObs]] = {}
    for f, tid, x, y, w, h, *_ in gt[keep]:
        frames.setdefault(int(f), []).append(TrackObs(int(tid), "person", (x, y, x + w, y + h)))
    return frames


def collect(events, frame_tracks: list[TrackObs], t: float, w: int, h: int, out: list[Ev]) -> None:
    boxes = {o.track_id: o.box for o in frame_tracks}
    for ev in events:
        if ev.edge == Edge.FIRED and not ev.type.startswith("camera_") and ev.track_id in boxes:
            out.append(Ev(ev.rule_id, ev.type, t, anchor(boxes[ev.track_id], w, h), ev.track_id))


def expected_events(cam: str, seq: str, min_visibility: float = MIN_VISIBILITY) -> list[Ev]:
    folder, fps, n, w, h = seq_info(seq)
    engine = RuleEngine.from_config(RULES, ZONES)
    tracks = gt_tracks(folder, min_visibility)
    out: list[Ev] = []
    for f in range(1, n + 1):
        obs = tracks.get(f, [])
        t = (f - 1) / fps
        collect(engine.on_tracks(cam, T0 + timedelta(seconds=t), w, h, obs), obs, t, w, h, out)
    return out


def pipeline_events(pipe: Pipeline, cam: str, seq: str) -> tuple[list[Ev], float]:
    folder, fps, n, w, h = seq_info(seq)
    pipe.camera(cam, fps=fps)
    out: list[Ev] = []
    ms = []
    for f in range(1, n + 1):
        frame = cv2.imread(str(folder / "img1" / f"{f:06d}.jpg"))
        t = (f - 1) / fps
        records, timing, tracked = pipe.process(cam, frame, T0 + timedelta(seconds=t))
        ms.append(timing.total)
        obs = [TrackObs(int(tid), "person", tuple(box)) for tid, box in zip(tracked.tracker_id, tracked.xyxy)]
        for r in records:
            if r.edge == "fired" and not r.type.startswith("camera_"):
                box = next((o.box for o in obs if o.track_id == r.track_id), None)
                if box is not None:
                    out.append(Ev(r.rule_id, r.type, t, anchor(box, w, h), r.track_id))
    return out, float(np.median(ms))


def match(expected: list[Ev], predicted: list[Ev]) -> dict:
    pairs = []
    for i, e in enumerate(expected):
        for j, p in enumerate(predicted):
            if e.rule_id != p.rule_id:
                continue
            dt = abs(e.t - p.t)
            if dt <= TOLERANCE_S[e.type] and np.hypot(e.pos[0] - p.pos[0], e.pos[1] - p.pos[1]) <= MAX_DIST:
                pairs.append((dt, i, j))
    used_e, used_p = set(), set()
    for dt, i, j in sorted(pairs):
        if i not in used_e and j not in used_p:
            used_e.add(i)
            used_p.add(j)
    per_rule = {}
    for rule in sorted({e.rule_id for e in expected} | {p.rule_id for p in predicted}):
        e_idx = [i for i, e in enumerate(expected) if e.rule_id == rule]
        p_idx = [j for j, p in enumerate(predicted) if p.rule_id == rule]
        tp = sum(i in used_e for i in e_idx)
        per_rule[rule] = {"expected": len(e_idx), "pipeline": len(p_idx), "correct": tp,
                          "missed": len(e_idx) - tp, "false": len(p_idx) - sum(j in used_p for j in p_idx)}
    return per_rule


def zones_figure(out: Path) -> None:
    """The zones and lines drawn on the first frame of each sequence."""
    engine = RuleEngine.from_config(RULES, ZONES)
    panels = []
    for cam, seq in SEQUENCES.items():
        folder, _, _, w, h = seq_info(seq)
        img = cv2.imread(str(folder / "img1" / "000001.jpg"))
        geo = engine.geometry[cam]
        for name, poly in geo.zones.items():
            pts = np.array([(x * w, y * h) for x, y in poly], np.int32)
            overlay = img.copy()
            cv2.fillPoly(overlay, [pts], (40, 170, 240))
            img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)
            cv2.polylines(img, [pts], True, (40, 170, 240), 4)
            cv2.putText(img, f"zone: {name}", tuple(pts[0] + [10, 40]), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (40, 170, 240), 4)
        for name, line in geo.lines.items():
            a = (int(line.a[0] * w), int(line.a[1] * h))
            b = (int(line.b[0] * w), int(line.b[1] * h))
            cv2.line(img, a, b, (60, 60, 230), 5)
            cv2.putText(img, f"line: {name}", (min(b[0] + 20, w - 420), b[1] - 25),  # at the b end, clear of zone labels
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (60, 60, 230), 4)
        cv2.putText(img, seq, (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 5)
        panels.append(cv2.resize(img, (960, 540)))
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.hstack(panels))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Default outside the repo: the figure shows MOT17 frames (CC BY-NC-SA), so it must not be committed.
    parser.add_argument("--figure", type=Path, default=data_dir() / "tmp" / "phase6_mot17_zones.png")
    parser.add_argument("--relink", default="position", choices=["off", "position", "reid"],
                        help="re-link briefly lost tracks (pipeline.yaml relink)")
    parser.add_argument("--min-visibility", type=float, default=MIN_VISIBILITY,
                        help="ground-truth people less visible than this are left out of the expected events")
    args = parser.parse_args()
    setup_logging(level="WARNING")

    cfg = load_pipeline_config(cameras=list(SEQUENCES), face_cameras=[], snapshots=False,
                               event_dir=str(data_dir() / "tmp" / "eval_events"), relink=args.relink)
    result = {"date": datetime.now().isoformat(timespec="seconds"), "min_visibility": args.min_visibility,
              "relink": args.relink,
              "sequences": {}}
    for cam, seq in SEQUENCES.items():
        # A fresh pipeline per sequence: trackers and rule state start empty.
        pipe = Pipeline(cfg, engine=RuleEngine.from_config(RULES, ZONES), with_face=False, with_reid=False,
                        **eval_models.pipeline_kwargs())
        expected = expected_events(cam, seq, args.min_visibility)
        predicted, ms = pipeline_events(pipe, cam, seq)
        result["sequences"][seq] = {"per_rule": match(expected, predicted), "pipeline_ms_p50": ms}
        print(seq, json.dumps(result["sequences"][seq], indent=1))
    if str(args.figure) != "-":  # "-" = no figure (re-runs with other models must not overwrite the docs image)
        zones_figure(args.figure)
    out = data_dir() / "logs" / f"eval_events_mot17_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
