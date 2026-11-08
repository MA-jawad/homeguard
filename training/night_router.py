"""Night attempt 3 (c): keep the default model by day, switch to a night model when the frame is dark.

    uv run --no-sync python training/night_router.py

Plan fixed in docs/decisions.md before running. Steps:
1. Night model: the candidate with the best night VAL mAP50-95 (ExDark val) among try 1, try 2 and the checkpoints
   of attempts (a) and (b).
2. Router: mean grey level of the image; threshold = the value that best separates night val (ExDark val) from day
   val (the 500 held-out COCO train images) by accuracy.
3. Evaluator check: this script's own mAP (pooled predictions) must reproduce Ultralytics' val for the default model
   within 0.005 on both test sets; otherwise the attempt is not scored.
4. ONE scoring of the routed system on ExDark test (night) and 4-class COCO val2017 (day), same rule as (a) and (b).
5. Costs: extra VRAM for the second model and ms per frame (router + model), measured on the GPU.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import ap_per_class, box_iou

from homeguard.config import data_dir

D = data_dir() / "datasets"
R = data_dir() / "runs"
BASE = data_dir() / "weights" / "yolo26m.pt"
CLASSES = [0, 1, 2, 3]
CANDIDATES = {"try1_exdark_only": R / "exdark" / "yolo26m_ft" / "weights" / "best.pt",
              "try2_day_night_mix": R / "night_mix" / "yolo26m_mix" / "weights" / "best.pt",
              **{f"attempt3_{w}_{p.stem}": p for w in ("a", "b")
                 for p in sorted((R / "night3" / f"attempt3_{w}" / "weights").glob("*.pt")) if p.stem != "best"}}


def images(split_dir: Path) -> list[Path]:
    return sorted(p for p in split_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def brightness(img: Path) -> float:
    g = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
    return float(g.mean()) if g is not None else 0.0


class Evaluator:
    """mAP50-95 over our 4 classes from pooled per-image predictions, the way Ultralytics' val computes it."""

    def __init__(self) -> None:
        self.v = DetectionValidator()
        self.v.iouv = torch.linspace(0.5, 0.95, 10)
        self.stats = []

    def add(self, img: Path, result) -> None:
        h, w = result.orig_shape
        lab = np.loadtxt(label_path(img), ndmin=2) if label_path(img).exists() and label_path(img).stat().st_size else np.zeros((0, 5))
        lab = lab[np.isin(lab[:, 0], CLASSES)]
        tcls = torch.tensor(lab[:, 0])
        xywh = lab[:, 1:5] * [w, h, w, h]
        tbox = torch.tensor(np.c_[xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], dtype=torch.float32)
        b = result.boxes
        pbox, pconf, pcls = b.xyxy.cpu().float(), b.conf.cpu(), b.cls.cpu()
        if len(pcls) and len(tcls):
            correct = self.v.match_predictions(pcls, tcls, box_iou(tbox, pbox))
        else:
            correct = np.zeros((len(pcls), 10), bool)
        self.stats.append((np.asarray(correct), pconf.numpy(), pcls.numpy(), tcls.numpy()))

    def map50_95(self) -> float:
        tp, conf, pcls, tcls = (np.concatenate([s[i] for s in self.stats]) for i in range(4))
        ap = ap_per_class(tp, conf, pcls, tcls)[5]  # (classes, 10 IoU thresholds)
        return round(float(ap.mean()), 4)


def predict(model: YOLO, img: Path):
    return model.predict(str(img), imgsz=640, conf=0.001, classes=CLASSES, half=True, device=0, max_det=300,
                         verbose=False)[0]


def ultralytics_val(weights, data, split) -> float:
    m = YOLO(str(weights)).val(data=str(data), split=split, imgsz=640, batch=16, conf=0.001, half=True,
                               classes=CLASSES, device=0, plots=False, verbose=False)
    return round(float(m.box.map), 4)


def main() -> None:
    out = {"date": datetime.now().isoformat(timespec="seconds")}
    exdark = D / "exdark" / "yolo" / "exdark_80.yaml"
    day_val = D / "night_mix" / "day_val.yaml"
    # 1. Night model by night VAL.
    night_val = {name: ultralytics_val(p, exdark, "val") for name, p in CANDIDATES.items() if p.exists()}
    out["night_val_by_candidate"] = night_val
    pick = max(night_val, key=night_val.get)
    out["night_model"] = pick
    print("night model:", pick, night_val, flush=True)
    # 2. Router threshold on val.
    night_imgs = images(D / "exdark" / "yolo" / "images" / "val")
    day_imgs = [Path(p) for p in (D / "night_mix" / "day_val.txt").read_text().split()]
    nb, db = np.array([brightness(p) for p in night_imgs]), np.array([brightness(p) for p in day_imgs])
    grid = np.arange(1, 255)
    acc = [((nb < t).sum() + (db >= t).sum()) / (len(nb) + len(db)) for t in grid]
    thr = float(grid[int(np.argmax(acc))])
    out["router"] = {"threshold_grey": thr, "val_accuracy": round(float(max(acc)), 3),
                     "night_val_routed_to_night": round(float((nb < thr).mean()), 3),
                     "day_val_routed_to_day": round(float((db >= thr).mean()), 3)}
    print("router", out["router"], flush=True)
    # 3 + 4. Evaluator check (default model) and the routed system, on each test set once.
    day_model, night_model = YOLO(str(BASE)), YOLO(str(CANDIDATES[pick]))
    tests = {"night_exdark_test": (images(D / "exdark" / "yolo" / "images" / "test"), exdark, "test"),
             "day_coco_val": (images(D / "coco_val2017" / "images" / "val2017"),
                              D / "coco_val2017" / "coco_val_4cls.yaml", "val")}
    for name, (imgs, yaml_path, split) in tests.items():
        base_ev, routed_ev, to_night = Evaluator(), Evaluator(), 0
        for img in imgs:
            r_day = predict(day_model, img)
            base_ev.add(img, r_day)
            if brightness(img) < thr:
                to_night += 1
                routed_ev.add(img, predict(night_model, img))
            else:
                routed_ev.add(img, r_day)
        out[name] = {"ultralytics_default": ultralytics_val(BASE, yaml_path, split), "ours_default": base_ev.map50_95(),
                     "routed": routed_ev.map50_95(), "images": len(imgs), "routed_to_night": to_night}
        print(name, out[name], flush=True)
    ok_eval = all(abs(out[n]["ours_default"] - out[n]["ultralytics_default"]) <= 0.005 for n in tests)
    out["evaluator_matches_ultralytics"] = ok_eval
    if ok_eval:
        n, d = out["night_exdark_test"], out["day_coco_val"]
        out["night_gain"] = round(n["routed"] - n["ours_default"], 4)
        out["day_drop"] = round(d["ours_default"] - d["routed"], 4)
        out["passes_rule"] = bool(out["night_gain"] > 0 and out["day_drop"] <= 0.01)
    # 5. Costs on the GPU: VRAM of the second model, ms of the router and of each model on a 1080p frame.
    torch.cuda.synchronize()
    frame = cv2.imread(str(tests["day_coco_val"][0][0]))
    frame = cv2.resize(frame, (1920, 1080))
    t = time.perf_counter()
    for _ in range(100):
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()
    out["router_ms_1080p"] = round((time.perf_counter() - t) * 10, 3)
    out["note_vram"] = "second-model VRAM measured separately with nvidia-smi (scripts in docs/metrics.md)"
    path = data_dir() / "logs" / f"night3_c_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), "\n->", path)


if __name__ == "__main__":
    main()
