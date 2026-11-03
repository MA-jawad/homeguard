"""Fine-tune the default detector (YOLO26m) on ExDark for night scenes; keep it only if day holds up.

    uv run python training/prepare_exdark.py
    uv run python training/finetune_exdark.py

Rule fixed BEFORE the run (2026-11-03): the new weights replace the default only if
  (1) mAP50-95 for our 4 classes on the ExDark TEST split (night) improves, AND
  (2) mAP50-95 on 4-class COCO val2017 (day, all 5,000 images) drops by no more than 0.01.
Otherwise they are kept only as an optional night model (or discarded).

Training: the original 80-class head is kept (dataset yaml with all 80 COCO names; only our 4 classes
are labelled), backbone frozen (first 10 layers), low learning rate, 30 epochs, seed 0. Evaluation:
conf 0.001, our 4 classes, imgsz 640, FP16, both models on the same images. Results ->
~/hg-data/logs/finetune_exdark_<stamp>.json; weights -> ~/hg-data/runs/exdark/.
NOTE: weights trained on ExDark inherit its NON-COMMERCIAL research terms (docs/licenses.md).
"""

from __future__ import annotations

import json
from datetime import datetime

from ultralytics import YOLO

from homeguard.config import data_dir

EXDARK = data_dir() / "datasets" / "exdark" / "yolo" / "exdark_80.yaml"
COCO = data_dir() / "datasets" / "coco_val2017" / "coco_val_4cls.yaml"
BASE = data_dir() / "weights" / "yolo26m.pt"
CLASSES = [0, 1, 2, 3]
MAX_DAY_DROP = 0.01


def evaluate(weights, data, split: str) -> dict:
    m = YOLO(str(weights)).val(data=str(data), split=split, imgsz=640, batch=16, conf=0.001, half=True,
                               classes=CLASSES, device=0, plots=False, verbose=False)
    return {"map50_95": round(float(m.box.map), 4), "map50": round(float(m.box.map50), 4),
            "per_class_map50_95": {m.names[c]: round(float(v), 4) for c, v in zip(m.box.ap_class_index, m.box.maps[m.box.ap_class_index])}}


def main() -> None:
    result = {"date": datetime.now().isoformat(timespec="seconds"), "rule": {"night": "improve", "max_day_drop": MAX_DAY_DROP}}
    result["before"] = {"night_exdark_test": evaluate(BASE, EXDARK, "test"), "day_coco_val": evaluate(BASE, COCO, "val")}
    print("before", json.dumps(result["before"]))
    run = YOLO(str(BASE)).train(data=str(EXDARK), epochs=30, imgsz=640, batch=16, freeze=10, lr0=0.001, lrf=0.1,
                                optimizer="AdamW", warmup_epochs=1, seed=0, deterministic=True, device=0, workers=8,
                                project=str(data_dir() / "runs" / "exdark"), name="yolo26m_ft", exist_ok=True,
                                plots=False, verbose=False)
    best = data_dir() / "runs" / "exdark" / "yolo26m_ft" / "weights" / "best.pt"
    result["weights"] = str(best)
    result["after"] = {"night_exdark_test": evaluate(best, EXDARK, "test"), "day_coco_val": evaluate(best, COCO, "val")}
    print("after", json.dumps(result["after"]))
    night_gain = result["after"]["night_exdark_test"]["map50_95"] - result["before"]["night_exdark_test"]["map50_95"]
    day_drop = result["before"]["day_coco_val"]["map50_95"] - result["after"]["day_coco_val"]["map50_95"]
    result["night_gain"], result["day_drop"] = round(night_gain, 4), round(day_drop, 4)
    result["keep_as_default"] = bool(night_gain > 0 and day_drop <= MAX_DAY_DROP)
    print(json.dumps({k: result[k] for k in ("night_gain", "day_drop", "keep_as_default")}))
    out = data_dir() / "logs" / f"finetune_exdark_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
