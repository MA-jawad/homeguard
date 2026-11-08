"""What degrades HomeGuard's results? The same public footage, clean and with one problem added at a time.

    uv run python scripts/robustness_sweep.py                  # all conditions, ~15 min on the lab GPU
    uv run python scripts/robustness_sweep.py --only clean low_light

Footage: MOT17-02, -04, -09 (static cameras, public, full ground truth), the sequences already used for line
counting and the event replay test (configs/eval/mot17_rules.yaml / mot17_zones.yaml). Nothing is tuned here: every
condition runs the shipped detector, tracker and rules unchanged.

Conditions (each frame changed the same way a camera problem would change it; random parts seeded per frame):
- clean:       the original frames;
- rain_noise:  ~500 semi-transparent rain streaks per frame + sensor noise (sigma 12 grey levels);
- low_light:   brightness x 0.25 + sensor noise (sigma 4), like an unlit scene without IR;
- occlusion:   a fixed pillar (12 % of the width) and a fixed bush (bottom-right, 25 % x 20 %) painted over the view;
- rotated_5deg: the camera knocked 5 degrees; the zones and lines stay where they were drawn (as at home);
- low_res:     the stream is 640 px wide instead of 1920 (or 1920 -> 640 for every sequence).

Measured per condition, all sequences together:
- detection: recall and precision of person boxes at the pipeline's confidence (IoU >= 0.5, ground truth with
  visibility >= 0.25; for rotated frames the ground-truth box is the box around its rotated corners);
- tracking: HOTA, IDF1, ID switches (TrackEval);
- line counting: daily totals vs ground truth, and crossings found (matched within 1 s and 0.1 of the frame);
- alerts: pipeline events per hour, and how many of the events the ground truth implies were found / were false.
Counting and events are always compared with what REALLY happened (clean ground truth), so a rotated camera's
misplaced lines show up as errors, as they would at home.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

sys.path.insert(0, str(Path(__file__).parent))
from eval_counting_mot17 import count, match as match_crossings  # noqa: E402
from eval_events_mot17 import (MIN_VISIBILITY, RULES, SEQUENCES, T0, ZONES, Ev, expected_events,  # noqa: E402
                               match as match_events, seq_info)
from eval_tracking import trackeval_scores  # noqa: E402

from homeguard.config import data_dir  # noqa: E402
from homeguard.evaluation import machine_line  # noqa: E402
from homeguard.events.counting import LineCounter, load_count_lines  # noqa: E402
from homeguard.events.geometry import anchor  # noqa: E402
from homeguard.events.rules import RuleEngine  # noqa: E402
from homeguard.logging_setup import setup_logging  # noqa: E402
from homeguard.pipeline import Pipeline, load_pipeline_config  # noqa: E402

CONDITIONS = ["clean", "rain_noise", "low_light", "occlusion", "rotated_5deg", "low_res"]
ANGLE = 5.0
LOW_RES_WIDTH = 640


def perturb(cond: str, img: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    if cond == "clean":
        return img
    if cond == "rain_noise":
        rain = np.zeros_like(img)
        for _ in range(500):
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            length = int(rng.integers(15, 35))
            cv2.line(rain, (x, y), (x + length // 6, y + length), (210, 210, 210), 1)
        out = cv2.addWeighted(img, 1.0, cv2.blur(rain, (2, 2)), 0.5, 0)
        return np.clip(out + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)
    if cond == "low_light":
        return np.clip(img * 0.25 + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    if cond == "occlusion":
        out = img.copy()
        out[:, int(0.35 * w):int(0.47 * w)] = (60, 60, 60)
        out[int(0.80 * h):, int(0.75 * w):] = (40, 90, 40)
        return out
    if cond == "rotated_5deg":
        return cv2.warpAffine(img, rotation(w, h), (w, h), borderMode=cv2.BORDER_CONSTANT)
    if cond == "low_res":
        return cv2.resize(img, (LOW_RES_WIDTH, round(h * LOW_RES_WIDTH / w)), interpolation=cv2.INTER_AREA)
    raise ValueError(cond)


def rotation(w: int, h: int) -> np.ndarray:
    return cv2.getRotationMatrix2D((w / 2, h / 2), ANGLE, 1.0)


def gt_boxes_for(cond: str, boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    """Ground-truth boxes (N, 4) in the changed frame's pixels."""
    if cond == "low_res":
        return boxes * (LOW_RES_WIDTH / w)
    if cond == "rotated_5deg" and len(boxes):
        m = rotation(w, h)
        corners = np.stack([boxes[:, [0, 1]], boxes[:, [2, 1]], boxes[:, [0, 3]], boxes[:, [2, 3]]], 1)  # (N,4,2)
        rot = corners @ m[:, :2].T + m[:, 2]
        return np.concatenate([rot.min(1), rot.max(1)], 1)
    return boxes


IGNORE_CLASSES = {2, 7, 8, 12}  # MOT17: person on vehicle, static person, distractor, reflection


def load_gt(folder: Path) -> tuple[dict, dict]:
    """(pedestrians, everything): frame -> [(id, xyxy, visibility)] of 'consider' pedestrians, and frame -> all
    ground-truth rows (id, xyxy, consider, class, visibility). Detections on the ignore classes (a person on a
    bike, a reflection in a shop window) or on non-considered pedestrians count neither as hits nor as mistakes."""
    gt = np.loadtxt(folder / "gt" / "gt.txt", delimiter=",")
    peds: dict[int, list] = {}
    rows: dict[int, list] = {}
    for f, tid, x, y, bw, bh, consider, cls, vis in gt[:, :9]:
        box = np.array([x, y, x + bw, y + bh])
        rows.setdefault(int(f), []).append((int(tid), box, int(consider), int(cls), float(vis)))
        if consider == 1 and cls == 1:
            peds.setdefault(int(f), []).append((int(tid), box, float(vis)))
    return peds, rows


def det_match(pred: np.ndarray, gt: np.ndarray, ignore: np.ndarray) -> tuple[int, int, int]:
    """(true positives, false positives, missed) at IoU 0.5, greedy by IoU. A prediction on a barely visible
    person (visibility < 0.25, `ignore`) is neither a hit nor a false positive."""
    targets = np.concatenate([gt, ignore]).reshape(-1, 4)
    if len(pred) == 0:
        return 0, 0, len(gt)
    if len(targets) == 0:
        return 0, len(pred), 0
    iou = sv.box_iou_batch(pred, targets)
    pairs = sorted(((iou[i, k], i, k) for i in range(len(pred)) for k in range(len(targets)) if iou[i, k] >= 0.5),
                   reverse=True)
    used_p, used_t = set(), set()
    for _, i, k in pairs:
        if i not in used_p and k not in used_t:
            used_p.add(i)
            used_t.add(k)
    tp = sum(k < len(gt) for k in used_t)
    return tp, len(pred) - len(used_p), len(gt) - tp


def run_condition(cond: str, cfg, gt_root: Path, trk_root: Path) -> dict:
    det = {"tp": 0, "fp": 0, "missed": 0}
    crossings = {"gt": 0, "pipeline": 0, "correct": 0}
    totals_err, events_all, seconds = [], {"expected": 0, "pipeline": 0, "correct": 0, "false": 0}, 0.0
    for cam, seq in SEQUENCES.items():
        folder, fps, n, w, h = seq_info(seq)
        seconds += n / fps
        gt, all_rows = load_gt(folder)
        pipe = Pipeline(cfg, engine=RuleEngine.from_config(RULES, ZONES), with_face=False, with_reid=False)
        pipe.camera(cam, fps=fps)
        counter = LineCounter([ln for ln in load_count_lines(ZONES) if ln.camera == cam])
        pred_cross, predicted, mot_rows = [], [], []
        gt_lines = []
        for f in range(1, n + 1):
            img = perturb(cond, cv2.imread(str(folder / "img1" / f"{f:06d}.jpg")), seed=f)
            fh, fw = img.shape[:2]
            t = (f - 1) / fps
            dets = pipe.detector.detect(img)
            people = dets[dets.class_id == 0] if dets.class_id is not None else dets
            rows = gt.get(f, [])
            vis_boxes = gt_boxes_for(cond, np.array([b for _, b, v in rows if v >= MIN_VISIBILITY]).reshape(-1, 4), w, h)
            ignore = [b for _, b, v in rows if v < MIN_VISIBILITY] + [
                b for _, b, c, k, _ in all_rows.get(f, []) if k in IGNORE_CLASSES or (k == 1 and c == 0)]
            low_boxes = gt_boxes_for(cond, np.array(ignore).reshape(-1, 4), w, h)
            tp, fp, missed = det_match(people.xyxy, vis_boxes, low_boxes)
            det["tp"] += tp
            det["fp"] += fp
            det["missed"] += missed
            for tid, b, c, k, v in all_rows.get(f, []):  # all classes: TrackEval removes distractor matches itself
                gb = gt_boxes_for(cond, b[None], w, h)[0]
                gt_lines.append(f"{f},{tid},{gb[0]:.2f},{gb[1]:.2f},{gb[2] - gb[0]:.2f},{gb[3] - gb[1]:.2f},{c},{k},{v}")
            records, _, tracked = pipe.process(cam, img, T0 + timedelta(seconds=t), detections=dets)
            names = tracked.data.get("class_name", [])
            tracks = [(int(i), str(c), tuple(b)) for i, c, b in zip(tracked.tracker_id, names, tracked.xyxy)]
            for c in counter.update(cam, T0 + timedelta(seconds=t), fw, fh, tracks):
                box = next(b for i, _, b in tracks if i == c.track_id)
                pred_cross.append((c.line, c.direction, t, anchor(box, fw, fh)))
            boxes = {i: b for i, _, b in tracks}
            for r in records:
                if r.edge == "fired" and not r.type.startswith("camera_") and r.track_id in boxes:
                    predicted.append(Ev(r.rule_id, r.type, t, anchor(boxes[r.track_id], fw, fh), r.track_id))
            for (x1, y1, x2, y2), tid, name in zip(tracked.xyxy, tracked.tracker_id, names):
                if name == "person":
                    mot_rows.append(f"{f},{tid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},1,-1,-1,-1")
        # Tracking files for TrackEval (ground truth moved like the frames).
        (gt_root / seq / "gt").mkdir(parents=True, exist_ok=True)
        (gt_root / seq / "gt" / "gt.txt").write_text("\n".join(gt_lines) + "\n")
        (gt_root / seq / "seqinfo.ini").write_text(
            f"[Sequence]\nname={seq}\nimDir=img1\nframeRate={fps}\nseqLength={n}\nimWidth={fw}\nimHeight={fh}\nimExt=.jpg\n")
        (trk_root / cond / "data").mkdir(parents=True, exist_ok=True)
        (trk_root / cond / "data" / f"{seq}.txt").write_text("\n".join(mot_rows) + "\n")
        # Line counting and events against what really happened.
        gt_tracks_fn = {f: [(tid, "person", tuple(b)) for tid, b, v in rows if v >= MIN_VISIBILITY]
                        for f, rows in gt.items()}
        gt_cross = count(cam, seq, lambda f: gt_tracks_fn.get(f, []))
        for line in sorted({c[0] for c in gt_cross + pred_cross}):
            for d in ("in", "out"):
                g = [c for c in gt_cross if c[0] == line and c[1] == d]
                p = [c for c in pred_cross if c[0] == line and c[1] == d]
                correct, _, _ = match_crossings(g, p)
                crossings["gt"] += len(g)
                crossings["pipeline"] += len(p)
                crossings["correct"] += correct
                totals_err.append(abs(len(p) - len(g)))
        for rule in match_events(expected_events(cam, seq), predicted).values():
            for k in events_all:
                events_all[k] += rule[k]
    tracking = trackeval_scores(gt_root, trk_root, cond, list(SEQUENCES.values()))
    return {
        "detection": {"recall": round(det["tp"] / max(det["tp"] + det["missed"], 1), 3),
                      "precision": round(det["tp"] / max(det["tp"] + det["fp"], 1), 3), **det},
        "tracking": {k: round(v, 1) if isinstance(v, float) else v for k, v in tracking.items()
                     if k in ("HOTA", "IDF1", "IDSW", "MOTA")},
        "counting": {**crossings, "total_vs_truth": f"{crossings['pipeline']} vs {crossings['gt']}",
                     "found_share": round(crossings["correct"] / max(crossings["gt"], 1), 3),
                     "sum_abs_total_error": int(sum(totals_err))},
        "events": {**events_all, "per_hour": round(events_all["pipeline"] / seconds * 3600, 1)},
        "seconds": round(seconds, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=CONDITIONS)
    args = parser.parse_args()
    setup_logging(level="WARNING")
    cfg = load_pipeline_config(cameras=list(SEQUENCES), face_cameras=[], snapshots=False,
                               event_dir=str(data_dir() / "tmp" / "robustness"))
    result = {"date": datetime.now().isoformat(timespec="seconds"), "machine": machine_line(), "conditions": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for cond in args.only or CONDITIONS:
            gt_root, trk_root = Path(tmp) / cond / "gt", Path(tmp) / "trackers"
            result["conditions"][cond] = run_condition(cond, cfg, gt_root, trk_root)
            print(cond, json.dumps(result["conditions"][cond]), flush=True)
    out = data_dir() / "logs" / f"robustness_sweep_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(result, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
