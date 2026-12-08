"""Apply the pre-registered ship rule for the day detector (configs/eval/accuracy_splits.yaml, detector_day) on VAL.

    uv run --no-sync python training/decide_day.py            # after training/train_detector.py day_x960 finished

Compares the stock yolo26x and the fine-tuned best.pt at imgsz 960 on the val parts only:
  (a) 4-class mAP50-95 on the COCO part (held-out 4 % of COCO train)   -> must be >= stock - 0.005
  (b) person mAP50-95 on CrowdHuman val half + MOT20-02               -> must be >= stock + 0.02
The winner is copied to <data>/weights/accuracy_day.pt (the night jobs start from it) and the decision, with both
models' numbers, is written to <run>/decision.json and docs/training_log.md. No test set is touched here.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
from datetime import datetime

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
import progress_log

log = logging.getLogger("decide_day")
# The run is named on the command line (default day_x960); batch 2026-12 continued it as day_x960_full.
RUN = data_dir() / "runs" / "train" / (sys.argv[1] if len(sys.argv) > 1 else "day_x960")
DS = data_dir() / "datasets" / "accuracy_det"


def score(weights, data, classes) -> float:
    from ultralytics import YOLO

    m = YOLO(str(weights)).val(data=str(data), imgsz=960, batch=8, conf=0.001, classes=classes, half=True, device=0,
                               plots=False, verbose=False, project=str(data_dir() / "runs" / "val"),
                               name="decide_day", exist_ok=True)
    return float(m.box.map)


def main() -> None:
    setup_logging()
    if not (RUN / "DONE").exists():  # written by train_detector.py only when training ended (all epochs or early stop)
        raise SystemExit(f"{RUN.name} has not finished training (no DONE file): no decision on a half-trained model")
    stock, tuned = data_dir() / "weights" / "yolo26x.pt", RUN / "weights" / "best.pt"
    res = {}
    for name, w in (("stock", stock), ("finetuned", tuned)):
        res[name] = {"val_coco_4cls_map50_95": score(w, DS / "val_coco.yaml", [0, 1, 2, 3]),
                     "val_person_map50_95": score(w, DS / "val_person.yaml", [0])}
        log.info("%s: %s", name, res[name])
    a = res["finetuned"]["val_coco_4cls_map50_95"] >= res["stock"]["val_coco_4cls_map50_95"] - 0.005
    b = res["finetuned"]["val_person_map50_95"] >= res["stock"]["val_person_map50_95"] + 0.02
    winner = "finetuned" if (a and b) else "stock"
    decision = {"date": datetime.now().isoformat(timespec="seconds"), "rule_a_coco_ok": a, "rule_b_person_ok": b,
                "ships": winner, "numbers_val_imgsz960": res}
    (RUN / "decision.json").write_text(json.dumps(decision, indent=2))
    shutil.copy(tuned if winner == "finetuned" else stock, data_dir() / "weights" / "accuracy_day.pt")
    progress_log.update("decide_day", "done", latest=f"ships {winner} (rule a {a}, b {b})",
                        best=json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in res.items()}))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
