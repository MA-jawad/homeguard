"""The routed night setup against its pre-registered rule (configs/eval/real_video_splits.yaml, night_routed).

    uv run --no-sync python training/night_routed_eval.py

Day frames go to the shipped day model (stock yolo26x@960), night frames to runs/train/night_x960 best.pt; the router is
homeguard.runtime.night_router.DayNightRouter (grey < 89 for 10 s -> night, > 94 for 10 s -> day), run per camera /
sequence in time order, as it would run live. Criteria, all needed to ship:
  a  NightOwls test half (person mAP50-95, already seen): routed >= day model + 0.05
  b1 MEVA, every clip on disk (daytime, never used for the router): >= 99.5 % of camera-seconds routed to day
  b2 MOT17 detection frames (day video, never used for the router): routed person mAP50-95 >= day model - 0.005
  c  NightOwls test half (already seen): >= 90 % of frames routed to night
Result: ~/hg-data/runs/train/night_routed_eval.json and printed. Nothing here changes a threshold.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
from homeguard.runtime.night_router import DayNightRouter, thumb_grey

sys.path.insert(0, str(Path(__file__).resolve().parent))
from night_eval import Evaluator  # noqa: E402  (checked against Ultralytics' val: 0.5519 = 0.5519)

DAY_MODEL = data_dir() / "weights" / "accuracy_day.pt"
NIGHT_MODEL = data_dir() / "runs" / "train" / "night_x960" / "weights" / "best.pt"
IMGSZ = 960
OUT = data_dir() / "runs" / "train" / "night_routed_eval.json"


def meva_clip_seconds(path: str) -> tuple[str, int, int]:
    """(clip, seconds read, seconds routed to night) for one MEVA clip, one reading per second of video."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    router, i, seconds, night = DayNightRouter(), 0, 0, 0
    while cap.grab():
        if i % round(fps) == 0:
            ok, frame = cap.retrieve()
            if ok:
                seconds += 1
                night += router.update("cam", i / fps, frame)
        i += 1
    return Path(path).name, seconds, night


def predict(model_path: Path, images: list[Path]) -> dict[str, object]:
    from ultralytics import YOLO

    model, out = YOLO(str(model_path)), {}
    for img in images:
        r = model.predict(str(img), imgsz=IMGSZ, conf=0.001, half=True, device=0, max_det=300, classes=[0], verbose=False)[0]
        out[str(img)] = SimpleNamespace(orig_shape=r.orig_shape, boxes=SimpleNamespace(
            xyxy=r.boxes.xyxy.cpu(), conf=r.boxes.conf.cpu(), cls=r.boxes.cls.cpu()))
    return out


def person_map(images: list[Path], preds: dict) -> float:
    """Person mAP50-95 with night_eval's evaluator (labels: the image path with /images/ -> /labels/, .txt)."""
    ev = Evaluator([0])
    for img in images:
        ev.add(img, preds[str(img)])
    return ev.map50_95()


def routed_states(sequences: dict[str, list[tuple[float, Path]]]) -> dict[str, bool]:
    """image -> routed to night? Each sequence through its own router, in time order."""
    states = {}
    for seq, frames in sequences.items():
        router = DayNightRouter()
        for t, img in sorted(frames):
            states[str(img)] = router.update_reading(seq, t, thumb_grey(cv2.imread(str(img))))
    return states


def main() -> None:
    setup_logging()
    res: dict = {"date": datetime.now().isoformat(timespec="seconds"), "day_model": str(DAY_MODEL), "night_model": str(NIGHT_MODEL)}

    # b1: MEVA daytime CCTV, every clip on disk, one reading per second.
    clips = sorted(str(p) for p in (data_dir() / "datasets" / "meva").glob("2018-*.avi"))
    with ProcessPoolExecutor(12) as pool:
        meva = list(pool.map(meva_clip_seconds, clips))
    sec, night = sum(m[1] for m in meva), sum(m[2] for m in meva)
    res["b1_meva"] = {"clips": len(meva), "camera_seconds": sec, "routed_night_seconds": night,
                      "day_share": round(1 - night / max(sec, 1), 5),
                      "clips_with_any_night": [m[0] for m in meva if m[2]]}
    print("b1", res["b1_meva"], flush=True)

    # b2: MOT17 detection frames (every 10th frame of the 7 train sequences), routed per sequence at 30 fps.
    mot = [Path(x) for x in (data_dir() / "datasets" / "mot17_det" / "all.txt").read_text().split()]
    seqs: dict[str, list] = defaultdict(list)
    for img in mot:
        m = re.match(r"(MOT17-\d+)_(\d+)\.jpg", img.name)
        seqs[m[1]].append((int(m[2]) / 30.0, img))
    mot_night = routed_states(seqs)
    day_p, night_p = predict(DAY_MODEL, mot), predict(NIGHT_MODEL, mot)
    routed = {k: (night_p if mot_night[k] else day_p)[k] for k in day_p}
    res["b2_mot17"] = {"frames": len(mot), "routed_to_night": int(sum(mot_night.values())),
                       "day_model": person_map(mot, day_p), "routed": person_map(mot, routed)}
    print("b2", res["b2_mot17"], flush=True)

    # a and c: NightOwls test half, sequences = runs of frames with time gaps <= 10 s (timestamps in microseconds).
    meta = json.loads((data_dir() / "datasets" / "nightowls" / "downloads" / "nightowls_validation.json").read_text())
    ts = {im["file_name"]: im["timestamp"] for im in meta["images"]}
    test = [Path(x) for x in (data_dir() / "datasets" / "accuracy_det" / "test_night_nightowls.txt").read_text().split()]
    order = sorted(test, key=lambda p: ts[p.name])
    seqs, seq, prev = defaultdict(list), 0, None
    for img in order:
        if prev is not None and ts[img.name] - prev > 10_000_000:
            seq += 1
        seqs[f"seq{seq}"].append((ts[img.name] / 1e6, img))
        prev = ts[img.name]
    no_night = routed_states(seqs)
    day_p, night_p = predict(DAY_MODEL, test), predict(NIGHT_MODEL, test)
    routed = {k: (night_p if no_night[k] else day_p)[k] for k in day_p}
    res["a_c_nightowls"] = {"frames": len(test), "sequences": len(seqs),
                            "routed_to_night_share": round(sum(no_night.values()) / len(test), 4),
                            "day_model": person_map(test, day_p), "night_model": person_map(test, night_p),
                            "routed": person_map(test, routed)}
    print("a/c", res["a_c_nightowls"], flush=True)

    n, m, b2 = res["a_c_nightowls"], res["b1_meva"], res["b2_mot17"]
    res["criteria"] = {"a_night_better": n["routed"] >= n["day_model"] + 0.05,
                       "b1_day_router": m["day_share"] >= 0.995,
                       "b2_day_map": b2["routed"] >= b2["day_model"] - 0.005,
                       "c_router_night": n["routed_to_night_share"] >= 0.90}
    res["ships"] = all(res["criteria"].values())
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps({"criteria": res["criteria"], "ships": res["ships"]}, indent=2))


if __name__ == "__main__":
    main()
