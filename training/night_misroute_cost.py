"""What a camera pays when it is wrongly routed to night: the shipped night model scored on DAY images (information only).

    uv run --no-sync python training/night_misroute_cost.py      # queued after the task 2 pipeline runs

The night rule (configs/eval/batch_2026_12.yaml, night_clock_router) never runs the night model by day: the clock
router keeps day cameras on the day model, so its rule (b) holds by construction. This measures the cost of the
router's mistakes (a wrong location or schedule, a twilight frame): person mAP50-95 of the day and the night model on
the MOT17 detection frames (not in either model's training data) and on the accuracy VAL COCO images (4 classes,
already used to choose the day model). Nothing is decided from it. Writes <data>/runs/train/night_llvip/misroute_cost.json.
"""

from __future__ import annotations

import json
from datetime import datetime

from homeguard.config import data_dir

W = data_dir() / "weights"
SETS = {"mot17_person": (data_dir() / "datasets" / "mot17_det" / "mot17_det_all.yaml", [0]),
        "val_coco_4cls": (data_dir() / "datasets" / "accuracy_det" / "val_coco.yaml", [0, 1, 2, 3])}


def score(weights, data, classes) -> float:
    from ultralytics import YOLO

    m = YOLO(str(weights)).val(data=str(data), imgsz=960, batch=8, conf=0.001, classes=classes, half=True, device=0,
                               plots=False, verbose=False, project=str(data_dir() / "runs" / "val"),
                               name="night_misroute", exist_ok=True)
    return float(m.box.map)


def main() -> None:
    res = {name: {model: round(score(W / f"accuracy_{model}.pt", data, cls), 4) for model in ("day", "night")}
           for name, (data, cls) in SETS.items()}
    out = {"date": datetime.now().isoformat(timespec="seconds"), "note": "information only, decides nothing", **res}
    (data_dir() / "runs" / "train" / "night_llvip" / "misroute_cost.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
