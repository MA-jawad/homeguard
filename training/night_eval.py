"""Task 2: choose between the day model, the night model, the mixed model and the routed day/night pair, then report.

    uv run --no-sync python training/night_eval.py val     # selection on VAL (pre-registered rule), writes the choice
    uv run --no-sync python training/night_eval.py test    # ONCE, after `val`: every candidate on the test sets

Pre-registered: configs/eval/accuracy_splits.yaml (detector_night + amendments 2026-11-10 14:00 and 14:45).
- Night score = mean(ExDark val 4-class mAP50-95, NightOwls val person mAP50-95); day score = COCO part of day val.
- Router: mean grey of a 64x36 thumbnail below a threshold chosen on val (balanced accuracy), then frozen.
- Ship: the highest night score among candidates whose day score is within 0.01 of the day model, and only if it beats
  the day model at night by >= 0.02; otherwise nothing new ships.
mAP comes from one evaluator for every candidate (pooled per-image predictions), checked against Ultralytics' val.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
import progress_log

log = logging.getLogger("night_eval")
OUT = data_dir() / "datasets" / "accuracy_det"
RUNS = data_dir() / "runs" / "train"
IMGSZ = 960
CANDIDATES = {"day": data_dir() / "weights" / "accuracy_day.pt",
              "night": RUNS / "night_x960" / "weights" / "best.pt",
              "mixed": RUNS / "mixed_x960" / "weights" / "best.pt"}
CHOICE = RUNS / "night_choice.json"


def read_list(name: str) -> list[Path]:
    return [Path(x) for x in (OUT / f"{name}.txt").read_text().split()]


def label_path(img: Path) -> Path:
    head, tail = str(img).rsplit("/images/", 1)
    return Path(head) / "labels" / Path(tail).with_suffix(".txt")


def thumb_grey(img: Path) -> float:
    """The router's input: mean grey level of a 64x36 thumbnail (cheap enough for every frame)."""
    im = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
    return float(cv2.resize(im, (64, 36), interpolation=cv2.INTER_AREA).mean()) if im is not None else 0.0


class Evaluator:
    """mAP50-95 over chosen classes from pooled per-image predictions, the way Ultralytics' val computes it."""

    def __init__(self, classes: list[int]) -> None:
        from ultralytics.models.yolo.detect import DetectionValidator

        self.classes = classes
        self.v = DetectionValidator()
        self.v.iouv = torch.linspace(0.5, 0.95, 10)
        self.stats = []

    def add(self, img: Path, result) -> None:
        from ultralytics.utils.metrics import box_iou

        h, w = result.orig_shape
        lp = label_path(img)
        lab = np.loadtxt(lp, ndmin=2) if lp.exists() and lp.stat().st_size else np.zeros((0, 5))
        lab = lab[np.isin(lab[:, 0], self.classes)] if len(lab) else np.zeros((0, 5))
        tcls = torch.tensor(lab[:, 0])
        xywh = lab[:, 1:5] * [w, h, w, h]
        tbox = torch.tensor(np.c_[xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], dtype=torch.float32)
        b = result.boxes
        keep = np.isin(b.cls.cpu().numpy(), self.classes)
        pbox, pconf, pcls = b.xyxy.cpu().float()[keep], b.conf.cpu()[keep], b.cls.cpu()[keep]
        if len(pcls) and len(tcls):
            correct = self.v.match_predictions(pcls, tcls, box_iou(tbox, pbox))
        else:
            correct = np.zeros((len(pcls), 10), bool)
        self.stats.append((np.asarray(correct), pconf.numpy(), pcls.numpy(), tcls.numpy()))

    def map50_95(self) -> float:
        from ultralytics.utils.metrics import ap_per_class

        tp, conf, pcls, tcls = (np.concatenate([s[i] for s in self.stats]) for i in range(4))
        ap = ap_per_class(tp, conf, pcls, tcls)[5]
        return round(float(ap.mean()), 4)


class Predictions:
    """Each model's predictions per image, computed once and reused by every candidate (routed included)."""

    def __init__(self) -> None:
        from ultralytics import YOLO

        self.models = {k: YOLO(str(v)) for k, v in CANDIDATES.items()}
        self.cache: dict[tuple[str, str], object] = {}

    def get(self, model: str, img: Path):
        key = (model, str(img))
        if key not in self.cache:
            r = self.models[model].predict(str(img), imgsz=IMGSZ, conf=0.001, half=True, device=0, max_det=300,
                                           verbose=False)[0]
            # Keep boxes only: a full Results object holds the image too (~24k images would not fit in RAM).
            boxes = SimpleNamespace(xyxy=r.boxes.xyxy.cpu(), conf=r.boxes.conf.cpu(), cls=r.boxes.cls.cpu())
            self.cache[key] = SimpleNamespace(orig_shape=r.orig_shape, boxes=boxes)
        return self.cache[key]


def score(preds: Predictions, imgs: list[Path], classes: list[int], pick) -> float:
    ev = Evaluator(classes)
    for img in imgs:
        ev.add(img, preds.get(pick(img), img))
    return ev.map50_95()


def best_threshold(day: list[float], night: list[float]) -> tuple[float, float]:
    """Grey threshold with the best balanced accuracy (night = below)."""
    day, night = np.array(day), np.array(night)
    best = (0.0, 0.0)
    for thr in np.arange(1, 255, 0.5):
        bal = 0.5 * ((day >= thr).mean() + (night < thr).mean())
        if bal > best[1]:
            best = (float(thr), float(bal))
    return best


def evaluate(sets: dict[str, tuple[list[Path], list[int]]], thr: float) -> dict:
    preds = Predictions()
    greys: dict[str, float] = {}

    def routed(img: Path) -> str:
        if str(img) not in greys:
            greys[str(img)] = thumb_grey(img)
        return "night" if greys[str(img)] < thr else "day"

    out = {}
    for set_name, (imgs, classes) in sets.items():
        out[set_name] = {c: score(preds, imgs, classes, lambda _i, c=c: c) for c in CANDIDATES}
        out[set_name]["routed"] = score(preds, imgs, classes, routed)
        out[set_name]["routed_to_night_share"] = round(float(np.mean([routed(i) == "night" for i in imgs])), 3)
        log.info("%s: %s", set_name, out[set_name])
    return out


def cmd_val() -> None:
    t0 = time.time()
    day_val, night_val = read_list("val"), read_list("night_val")
    thr, bal = best_threshold([thumb_grey(i) for i in day_val], [thumb_grey(i) for i in night_val])
    log.info("router threshold %.1f (balanced accuracy %.3f on val)", thr, bal)
    res = evaluate({"val_night_exdark": (read_list("val_night_exdark"), [0, 1, 2, 3]),
                    "val_night_nightowls": (read_list("val_night_nightowls"), [0]),
                    "val_coco": (read_list("val_coco"), [0, 1, 2, 3])}, thr)
    # Evaluator check (as in attempt 3): our pooled mAP must match Ultralytics' own val for the day model.
    from ultralytics import YOLO
    ref = float(YOLO(str(CANDIDATES["day"])).val(data=str(OUT / "val_coco.yaml"), imgsz=IMGSZ, batch=8, conf=0.001,
                                                  classes=[0, 1, 2, 3], half=True, device=0, plots=False,
                                                  verbose=False).box.map)
    if abs(ref - res["val_coco"]["day"]) > 0.005:
        raise SystemExit(f"evaluator mismatch: ours {res['val_coco']['day']} vs Ultralytics {ref:.4f}; not scored")
    cands = ["day", "night", "mixed", "routed"]
    night = {c: round((res["val_night_exdark"][c] + res["val_night_nightowls"][c]) / 2, 4) for c in cands}
    day = {c: res["val_coco"][c] for c in cands}
    ok = [c for c in cands if day[c] >= day["day"] - 0.01]
    best = max(ok, key=lambda c: night[c])
    ships = best if best != "day" and night[best] >= night["day"] + 0.02 else "day"
    choice = {"date": datetime.now().isoformat(timespec="seconds"), "router_threshold": thr,
              "router_balanced_accuracy_val": round(bal, 4), "night_score_val": night, "day_score_val": day,
              "per_set_val": res, "evaluator_check_ultralytics_val_coco_day": round(ref, 4), "ships": ships, "minutes": round((time.time() - t0) / 60, 1)}
    CHOICE.write_text(json.dumps(choice, indent=2))
    progress_log.update("night_choice", "done", latest=f"ships {ships}", best=json.dumps({"night": night, "day": day}),
                        notes=f"router grey<{thr:.1f}, bal. acc {bal:.3f} (val)")
    print(json.dumps(choice, indent=2))


def cmd_test() -> None:
    choice = json.loads(CHOICE.read_text())
    if "test" in choice:
        raise SystemExit("the test sets were already scored once; see night_choice.json")
    thr = choice["router_threshold"]
    day_imgs = read_list("test_crowdhuman") + sorted((data_dir() / "datasets" / "coco_val2017" / "images" / "val2017").glob("*.jpg"))
    night_imgs = read_list("test_night_nightowls") + read_list("test_night_exdark_seen")
    router = {"day_as_day": round(float(np.mean([thumb_grey(i) >= thr for i in day_imgs])), 4),
              "night_as_night": round(float(np.mean([thumb_grey(i) < thr for i in night_imgs])), 4)}
    coco = sorted((data_dir() / "datasets" / "coco_val2017" / "images" / "val2017").glob("*.jpg"))
    res = evaluate({"test_night_nightowls (clean)": (read_list("test_night_nightowls"), [0]),
                    "test_night_exdark (already seen)": (read_list("test_night_exdark_seen"), [0, 1, 2, 3]),
                    "test_coco_val2017": (coco, [0, 1, 2, 3])}, thr)
    choice["test"] = {"router_accuracy": router, "per_set": res, "date": datetime.now().isoformat(timespec="seconds")}
    CHOICE.write_text(json.dumps(choice, indent=2))
    progress_log.update("night_test", "done", latest=json.dumps(router), notes="test scored once")
    print(json.dumps(choice["test"], indent=2))


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["val", "test"])
    args = ap.parse_args()
    cmd_val() if args.cmd == "val" else cmd_test()


if __name__ == "__main__":
    main()
