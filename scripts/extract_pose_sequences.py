"""Run YOLO26-pose + ByteTrack over video clips and save per-frame people (box + 17 keypoints).

    uv run python scripts/extract_pose_sequences.py surv_fight      # Surveillance Camera Fight (public, MIT)
    uv run python scripts/extract_pose_sequences.py mot17           # MOT17 train sequences (normal footage)

Every clip is resampled to actions.FPS (10 fps) so clips filmed at 10-30 fps look alike. Output:
~/hg-data/actions/pose/<dataset>/<clip>.npz with arrays frame, track_id, box (N, 4), kps (N, 17, 3)
and the clip label. Public data only; the cache is derived data and stays outside the repo.
"""

from __future__ import annotations

import argparse
import configparser
import logging
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
from homeguard.vision.actions import FPS
from homeguard.vision.track import Tracker, load_tracker_config

log = logging.getLogger("extract_pose")

POSE_MODEL = "yolo26s-pose.pt"


def clips(dataset: str) -> list[tuple[str, str, int, list[Path] | Path, float]]:
    """(dataset, name, label, video path or frame list, source fps). label: 1 fight, 0 not fight."""
    if dataset == "surv_fight":
        root = data_dir() / "datasets" / "surv_fight" / "fight-detection-surv-dataset-master"
        out = []
        for folder, label in (("fight", 1), ("noFight", 0)):
            for p in sorted((root / folder).glob("*.mp4")):
                cap = cv2.VideoCapture(str(p))
                out.append((dataset, p.stem, label, p, cap.get(cv2.CAP_PROP_FPS) or 25.0))
                cap.release()
        return out
    if dataset == "mot17":
        out = []
        for seq in sorted((data_dir() / "datasets" / "MOT17" / "train").iterdir()):
            info = configparser.ConfigParser()
            info.read(seq / "seqinfo.ini")
            out.append((dataset, seq.name, 0, sorted((seq / "img1").glob("*.jpg")), float(info["Sequence"]["frameRate"])))
        return out
    raise SystemExit(f"unknown dataset {dataset}")


def frames_of(source, fps: float):
    """Yield frames resampled to FPS: keep a frame whenever its time reaches the next 1/FPS step."""
    step, due, t = 1.0 / FPS, 0.0, 0.0
    if isinstance(source, Path):
        cap = cv2.VideoCapture(str(source))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if t + 1e-9 >= due:
                due += step
                yield frame
            t += 1.0 / fps
        cap.release()
    else:
        for path in source:
            if t + 1e-9 >= due:
                due += step
                yield cv2.imread(str(path))
            t += 1.0 / fps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["surv_fight", "mot17"])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    setup_logging()
    model = YOLO(str(data_dir() / "weights" / POSE_MODEL))
    out_dir = data_dir() / "actions" / "pose" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    items = clips(args.dataset)
    for i, (_, name, label, source, fps) in enumerate(items):
        out = out_dir / f"{name}.npz"
        if out.exists():
            continue
        tracker = Tracker(load_tracker_config(frame_rate=FPS, minimum_consecutive_frames=1))
        rows = {"frame": [], "track_id": [], "box": [], "kps": []}
        for f, frame in enumerate(frames_of(source, fps)):
            r = model.predict(frame, imgsz=640, conf=0.1, device=args.device, verbose=False)[0]
            det = sv.Detections.from_ultralytics(r)
            if len(det) == 0 or r.keypoints is None:
                tracker.update(det)
                continue
            det.data["kps"] = r.keypoints.data.cpu().numpy()  # (n, 17, 3); travels with the boxes through the tracker
            tracked = tracker.update(det)
            for tid, box, kps in zip(tracked.tracker_id, tracked.xyxy, tracked.data.get("kps", [])):
                rows["frame"].append(f)
                rows["track_id"].append(int(tid))
                rows["box"].append(box)
                rows["kps"].append(kps)
        np.savez_compressed(out, label=label, fps=FPS, frame=np.array(rows["frame"], int),
                            track_id=np.array(rows["track_id"], int),
                            box=np.array(rows["box"], np.float32).reshape(-1, 4),
                            kps=np.array(rows["kps"], np.float32).reshape(-1, 17, 3),
                            n_frames=f + 1 if "f" in locals() else 0)
        if (i + 1) % 25 == 0:
            log.info("%d / %d clips", i + 1, len(items))
    log.info("done: %s", out_dir)


if __name__ == "__main__":
    main()
