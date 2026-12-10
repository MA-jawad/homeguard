"""Evaluate trackers on MOT17 train with TrackEval (HOTA, IDF1, MOTA, ID switches).

Pipeline:
  1. Detections: run OUR YOLO26 detector (person class, conf >= 0.05) on every frame of each
     sequence once and cache them in ~/hg-data/tracking/dets/<model>/<seq>.npz. Tracker
     experiments then replay the cache, so trying a setting takes seconds, not a YOLO rerun.
  2. Tracking: feed the cached detections to a tracker (every frame, or every Nth frame),
     at the sequence's own frame rate from seqinfo.ini (divided by the stride), and write
     results in MOTChallenge format.
  3. Scoring: TrackEval's MotChallenge2DBox, reported separately for static-camera sequences
     (02, 04, 09: closest to CCTV) and moving-camera ones (05, 10, 11, 13).

For a stride of N, the ground truth is subsampled to the same frames (renumbered 1, 2, 3...),
so the score says how well the tracker links people when it only sees every Nth frame.

    uv run python scripts/eval_tracking.py                    # all experiments
    uv run python scripts/eval_tracking.py --experiments bytetrack iou_baseline
"""

from __future__ import annotations

import argparse
import configparser
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
from homeguard.vision.track import Tracker, load_tracker_config

log = logging.getLogger("eval_tracking")

STATIC = ["MOT17-02", "MOT17-04", "MOT17-09"]
MOVING = ["MOT17-05", "MOT17-10", "MOT17-11", "MOT17-13"]
DET_CONF = 0.05  # cache everything a tracker could possibly use; trackers apply their own floors


@dataclass(frozen=True)
class Experiment:
    name: str
    description: str
    det_model: str = "yolo26m"
    det_imgsz: int = 640
    stride: int = 1

    @property
    def det_key(self) -> str:
        """Folder name of the detection cache: one per model + input size."""
        return f"{self.det_model}_{self.det_imgsz}"
    tracker: dict = field(default_factory=dict)  # overrides for configs/tracker.yaml
    relink: dict | None = None  # vision/relink.py TrackRelinker settings; None = off


EXPERIMENTS = [
    Experiment("iou_baseline", "greedy IoU, no motion model", tracker={"tracker": "iou"}),
    Experiment("bytetrack", "ByteTrack, configs/tracker.yaml defaults"),
    Experiment("bytetrack_no_low", "ByteTrack without the low-confidence 2nd stage",
               tracker={"use_low_conf_stage": False}),
    Experiment("bytetrack_buffer10", "lost-track buffer 10 frames (0.33 s at 30 fps)",
               tracker={"lost_track_buffer": 10}),
    Experiment("bytetrack_buffer90", "lost-track buffer 90 frames (3 s at 30 fps)",
               tracker={"lost_track_buffer": 90}),
    Experiment("bytetrack_yolo26n", "ByteTrack on yolo26n detections", det_model="yolo26n"),
    Experiment("bytetrack_yolo26m_1280", "ByteTrack on yolo26m detections at imgsz 1280 (small people)",
               det_imgsz=1280),
    Experiment("bytetrack_stride2", "ByteTrack, every 2nd frame", stride=2),
    Experiment("iou_baseline_stride2", "greedy IoU, every 2nd frame", stride=2, tracker={"tracker": "iou"}),
    Experiment("bytetrack_relink_pos", "ByteTrack + re-link lost tracks by position/size (<= 3 s)",
               relink={"max_gap_s": 3.0}),
    # Accuracy batch (2026-11-10): stock yolo26x at 960 and the accuracy-profile detector (training/decide_day.py).
    Experiment("bytetrack_yolo26x_960", "ByteTrack + re-link by position on stock yolo26x@960", det_model="yolo26x",
               det_imgsz=960, relink={"max_gap_s": 3.0}),
    Experiment("bytetrack_accuracy_960", "ByteTrack + re-link by position on the accuracy detector (accuracy_day.pt@960)",
               det_model="accuracy_day", det_imgsz=960, relink={"max_gap_s": 3.0}),
    Experiment("bytetrack_relink_reid", "ByteTrack + re-link by position/size AND OSNet appearance (cos >= 0.75)",
               relink={"max_gap_s": 3.0, "min_similarity": 0.75}),
]


def read_seqinfo(seq_dir: Path) -> dict[str, int | float]:
    ini = configparser.ConfigParser()
    ini.read(seq_dir / "seqinfo.ini")
    s = ini["Sequence"]
    return {"frame_rate": float(s["frameRate"]), "length": int(s["seqLength"]),
            "width": int(s["imWidth"]), "height": int(s["imHeight"])}


# ---- 1. detections ---------------------------------------------------------

def cache_detections(model: str, imgsz: int, seq_dir: Path, cache: Path) -> None:
    """Run the detector on every frame and save boxes + scores + per-frame time.
    The cache is keyed by model NAME, and accuracy_day.pt is replaced in place when a fine-tune ships
    (training/decide_day.py), so a cache older than the weight file is stale and is rebuilt."""
    from homeguard.vision.detect import Detector, load_detector_config

    weights = load_detector_config(model=f"{model}.pt").weights_path
    if cache.exists() and not (weights.exists() and weights.stat().st_mtime > cache.stat().st_mtime):
        return

    detector = Detector(load_detector_config(model=f"{model}.pt", imgsz=imgsz, conf=DET_CONF,
                                                   classes={"person": 0}))
    images = sorted((seq_dir / "img1").glob("*.jpg"))
    detector.warmup(cv2.imread(str(images[0])))
    frames, boxes, scores, times = [], [], [], []
    for frame_no, path in enumerate(images, start=1):
        detections, t = detector.detect_timed(cv2.imread(str(path)))
        frames.append(np.full(len(detections), frame_no))
        boxes.append(detections.xyxy)
        scores.append(detections.confidence)
        times.append(t.total)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache, frame=np.concatenate(frames), xyxy=np.concatenate(boxes).reshape(-1, 4),
        conf=np.concatenate(scores), detect_ms=np.array(times),
    )
    log.info("cached %s@%d %s: %d frames, detect p50 %.1f ms", model, imgsz, seq_dir.name, len(images), np.median(times))


# ---- 2. ground truth for a stride ---------------------------------------------

def frame_kept(frame: int, stride: int) -> bool:
    return (frame - 1) % stride == 0


def renumber(frame: int, stride: int) -> int:
    return (frame - 1) // stride + 1


def build_gt(mot_train: Path, seqs: list[str], stride: int, out_root: Path) -> Path:
    """Copy (stride 1) or subsample (stride N) gt.txt + seqinfo.ini into out_root/stride{N}/."""
    root = out_root / f"stride{stride}"
    for seq in seqs:
        info = read_seqinfo(mot_train / seq)
        target = root / seq
        (target / "gt").mkdir(parents=True, exist_ok=True)
        lines = []
        for line in (mot_train / seq / "gt" / "gt.txt").read_text().splitlines():
            parts = line.split(",")
            frame = int(parts[0])
            if frame_kept(frame, stride):
                lines.append(",".join([str(renumber(frame, stride)), *parts[1:]]))
        (target / "gt" / "gt.txt").write_text("\n".join(lines) + "\n")
        length = renumber(info["length"], stride)  # = number of kept frames (frames 1, 1+N, 1+2N, ...)
        (target / "seqinfo.ini").write_text(
            f"[Sequence]\nname={seq}\nimDir=img1\nframeRate={info['frame_rate'] / stride}\n"
            f"seqLength={length}\nimWidth={info['width']}\nimHeight={info['height']}\nimExt=.jpg\n"
        )
    return root


# ---- 3. tracking ------------------------------------------------------------------

def run_tracker(exp: Experiment, seq: str, mot_train: Path, dets_root: Path, out_file: Path) -> tuple[int, float]:
    """Track one sequence, write MOT results. Returns (frames processed, seconds in tracker.update)."""
    info = read_seqinfo(mot_train / seq)
    data = np.load(dets_root / exp.det_key / f"{seq}.npz")
    tracker = Tracker(load_tracker_config(frame_rate=info["frame_rate"] / exp.stride, **exp.tracker))
    relinker = None
    if exp.relink is not None:
        from homeguard.vision.relink import TrackRelinker
        embed_fn = None
        if exp.relink.get("min_similarity") is not None:
            from homeguard.vision.reid import ReidEncoder, load_reid_config
            embed_fn = ReidEncoder(load_reid_config()).embed_boxes
        relinker = TrackRelinker(embed_fn=embed_fn, **exp.relink)

    rows: list[str] = []
    processed, busy = 0, 0.0
    for frame in range(1, info["length"] + 1):
        if not frame_kept(frame, exp.stride):
            continue
        mask = data["frame"] == frame
        detections = sv.Detections(xyxy=data["xyxy"][mask], confidence=data["conf"][mask],
                                   class_id=np.zeros(int(mask.sum()), dtype=int))
        start = time.perf_counter()
        tracked = tracker.update(detections)
        if relinker is not None:
            image = None
            if relinker.embed_fn is not None:
                import cv2
                image = cv2.imread(str(mot_train / seq / "img1" / f"{frame:06d}.jpg"))
            tracked = relinker.update(frame / info["frame_rate"], tracked, image)
        busy += time.perf_counter() - start
        processed += 1
        out_frame = renumber(frame, exp.stride)
        for (x1, y1, x2, y2), tid, conf in zip(tracked.xyxy, tracked.tracker_id, tracked.confidence):
            # MOTChallenge: frame, id, left, top, width, height, conf, -1, -1, -1 (1-based frames)
            rows.append(f"{out_frame},{tid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{conf:.4f},-1,-1,-1")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(rows) + ("\n" if rows else ""))
    return processed, busy


# ---- 4. scoring -------------------------------------------------------------------

def trackeval_scores(gt_root: Path, trackers_root: Path, tracker_name: str, seqs: list[str]) -> dict[str, float]:
    import trackeval

    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg.update({
        "PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False, "OUTPUT_SUMMARY": False,
        "OUTPUT_DETAILED": False, "PLOT_CURVES": False, "DISPLAY_LESS_PROGRESS": True,
        "LOG_ON_ERROR": str(data_dir() / "logs" / "trackeval_error.log"),
    })
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update({
        "GT_FOLDER": str(gt_root), "TRACKERS_FOLDER": str(trackers_root), "TRACKERS_TO_EVAL": [tracker_name],
        "BENCHMARK": "MOT17", "SPLIT_TO_EVAL": "train", "SKIP_SPLIT_FOL": True, "PRINT_CONFIG": False,
        "SEQ_INFO": {seq: None for seq in seqs},  # None: read seqLength from each seqinfo.ini
    })
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    results, _ = trackeval.Evaluator(eval_cfg).evaluate([trackeval.datasets.MotChallenge2DBox(ds_cfg)], metrics)
    res = results["MotChallenge2DBox"][tracker_name]["COMBINED_SEQ"]["pedestrian"]
    return {
        # HOTA is computed at 19 localisation thresholds; the headline number is their mean.
        "HOTA": float(np.mean(res["HOTA"]["HOTA"])) * 100,
        "DetA": float(np.mean(res["HOTA"]["DetA"])) * 100,
        "AssA": float(np.mean(res["HOTA"]["AssA"])) * 100,
        "IDF1": float(res["Identity"]["IDF1"]) * 100,
        "MOTA": float(res["CLEAR"]["MOTA"]) * 100,
        "IDSW": int(res["CLEAR"]["IDSW"]),
        "FP": int(res["CLEAR"]["CLR_FP"]),
        "FN": int(res["CLEAR"]["CLR_FN"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mot-root", type=Path, default=data_dir() / "datasets" / "MOT17")
    parser.add_argument("--experiments", nargs="+", help="names to run (default: all)")
    args = parser.parse_args()
    setup_logging()

    mot_train = args.mot_root / "train"
    seqs = STATIC + MOVING
    missing = [s for s in seqs if not (mot_train / s / "gt" / "gt.txt").is_file()]
    if missing:
        log.error("MOT17 sequences missing: %s (run training/download_mot17.py)", missing)
        return 1

    work = data_dir() / "tracking"
    experiments = [e for e in EXPERIMENTS if not args.experiments or e.name in args.experiments]

    # 1. detections, once per model
    detect_ms: dict[str, list[float]] = {}
    for exp in {e.det_key: e for e in experiments}.values():
        for seq in seqs:
            cache_detections(exp.det_model, exp.det_imgsz, mot_train / seq, work / "dets" / exp.det_key / f"{seq}.npz")
        detect_ms[exp.det_key] = np.concatenate(
            [np.load(work / "dets" / exp.det_key / f"{seq}.npz")["detect_ms"] for seq in seqs]).tolist()

    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    results = []
    for exp in experiments:
        gt_root = build_gt(mot_train, seqs, exp.stride, work / "gt")
        trackers_root = work / "results" / stamp
        frames, busy = 0, 0.0
        for seq in seqs:
            n, t = run_tracker(exp, seq, mot_train, work / "dets", trackers_root / exp.name / "data" / f"{seq}.txt")
            frames, busy = frames + n, busy + t
        row = {"experiment": exp.name, "description": exp.description, "det_model": exp.det_model, "det_imgsz": exp.det_imgsz,
               "stride": exp.stride, "tracker_overrides": exp.tracker,
               "frames": frames, "tracker_fps": frames / busy if busy else float("inf"),
               "tracker_ms_per_frame": 1000 * busy / frames}
        for group, group_seqs in (("static", STATIC), ("moving", MOVING)):
            row[group] = trackeval_scores(gt_root, trackers_root, exp.name, group_seqs)
        log.info("%s: static %s | moving %s | tracker %.0f fps", exp.name,
                 {k: round(v, 1) for k, v in row["static"].items() },
                 {k: round(v, 1) for k, v in row["moving"].items() }, row["tracker_fps"])
        results.append(row)

    report = data_dir() / "logs" / f"eval_tracking_{stamp}.json"
    report.write_text(json.dumps({
        "date": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(["uv run python scripts/eval_tracking.py", *sys.argv[1:]]),
        "tracker_config": vars(load_tracker_config()) | {"iou_baseline": vars(load_tracker_config().iou_baseline)},
        "detector_conf_for_cache": DET_CONF,
        "detect_ms_p50": {m: float(np.median(v)) for m, v in detect_ms.items()},
        "results": results,
    }, indent=2, default=str), encoding="utf-8")

    header = ("| Experiment | Det | Stride | Group | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Tracker FPS |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    print("\n" + header)
    for r in results:
        for group in ("static", "moving"):
            s = r[group]
            print(f"| {r['experiment']} | {r['det_model']}@{r['det_imgsz']} | {r['stride']} | {group} | {s['HOTA']:.1f} | {s['DetA']:.1f} "
                  f"| {s['AssA']:.1f} | {s['IDF1']:.1f} | {s['MOTA']:.1f} | {s['IDSW']} | {s['FP']} | {s['FN']} "
                  f"| {r['tracker_fps']:.0f} |")
    print(f"\ndetector p50 ms per frame: {json.dumps({m: round(float(np.median(v)), 1) for m, v in detect_ms.items()})}")
    print(f"full results: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
