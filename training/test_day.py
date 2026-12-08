"""The day detector's TEST numbers (configs/eval/accuracy_splits.yaml, detector_day: "reported once per model,
never used for a choice"). Run after training/decide_day.py has made the choice on val.

    uv run --no-sync python training/test_day.py

Models: the stock yolo26x at 960, the fine-tuned best.pt at 960, and today's light-profile yolo26m at 640 for
reference. Test sets: COCO val2017 (our 4 classes, all 5,000 images), the CrowdHuman test half (person) and the
MOT17 detection frames (person). Also the two VAL parts for yolo26m@640, which decide_day.py does not score.
The result is written once to <run>/test_report.json; a second run refuses, so the test is not looked at again.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

# The run is named on the command line (default day_x960); batch 2026-12 continued it as day_x960_full.
RUN = data_dir() / "runs" / "train" / (sys.argv[1] if len(sys.argv) > 1 else "day_x960")
ACC = data_dir() / "datasets" / "accuracy_det"
SETS = {  # name -> (dataset yaml, classes scored)
    "test_coco_val2017_4cls": (data_dir() / "datasets" / "coco_val2017" / "coco_val_4cls.yaml", [0, 1, 2, 3]),
    "test_crowdhuman_person": (ACC / "test_crowdhuman.yaml", [0]),
    "test_mot17_person": (data_dir() / "datasets" / "mot17_det" / "mot17_det_all.yaml", [0]),
}
VAL_SETS = {"val_coco_4cls": (ACC / "val_coco.yaml", [0, 1, 2, 3]), "val_person": (ACC / "val_person.yaml", [0])}


def score(weights, data, classes, imgsz: int) -> dict:
    from ultralytics import YOLO

    m = YOLO(str(weights)).val(data=str(data), imgsz=imgsz, batch=8, conf=0.001, classes=classes, half=True, device=0,
                               plots=False, verbose=False, project=str(data_dir() / "runs" / "val"),
                               name="test_day", exist_ok=True)
    return {"map50_95": round(float(m.box.map), 4), "map50": round(float(m.box.map50), 4),
            "recall": round(float(m.box.mr), 4)}


def main() -> None:
    setup_logging()
    out = RUN / "test_report.json"
    if out.exists():
        raise SystemExit(f"the test sets were already scored once: {out}")
    if not (RUN / "decision.json").exists():
        raise SystemExit("run training/decide_day.py first: the choice is made on val, before any test number")
    weights = data_dir() / "weights"
    models = {"stock_x960": (weights / "yolo26x.pt", 960), "finetuned_x960": (RUN / "weights" / "best.pt", 960),
              "light_m640": (weights / "yolo26m.pt", 640)}
    report = {"date": datetime.now().isoformat(timespec="seconds"), "test": {}, "val_light_m640": {}}
    for name, (w, imgsz) in models.items():
        report["test"][name] = {s: score(w, data, classes, imgsz) for s, (data, classes) in SETS.items()}
        print(name, json.dumps(report["test"][name]), flush=True)
    report["val_light_m640"] = {s: score(weights / "yolo26m.pt", data, classes, 640) for s, (data, classes) in VAL_SETS.items()}
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
