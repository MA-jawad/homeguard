"""Night detection, attempt 3 (plan and rule fixed in docs/decisions.md before training).

    uv run python training/night_attempt3.py a        # head only
    uv run python training/night_attempt3.py b        # 5 epochs, early stop on night val + day val
    (attempt c: training/night_router.py)

Each attempt: train on night_mix (seed 0) with a checkpoint every epoch, then score every epoch on the two
VALIDATION sets (ExDark val = night, 500 held-out COCO train images = day), pick the epoch by the pre-set rule,
and only then run the two TEST sets once (ExDark test, 4-class COCO val2017). Results: ~/hg-data/logs/night3_<a|b>_*.json
NOTE: weights trained on ExDark inherit its NON-COMMERCIAL research terms (docs/licenses.md).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

from homeguard.config import data_dir

D = data_dir() / "datasets"
MIX = D / "night_mix" / "night_mix.yaml"
EXDARK = D / "exdark" / "yolo" / "exdark_80.yaml"
COCO = D / "coco_val2017" / "coco_val_4cls.yaml"
BASE = data_dir() / "weights" / "yolo26m.pt"
CLASSES = [0, 1, 2, 3]
MAX_DAY_DROP = 0.01          # the keep rule, on the tests
VAL_DAY_SLACK = 0.005        # selection, on day val
VAL_DAY_STOP = 0.01          # early stop, on day val

ATTEMPTS = {
    "a": {"freeze": 23, "lr0": 0.0001, "epochs": 10},   # only the Detect head (layer 23) trains
    "b": {"freeze": 10, "lr0": 0.0002, "epochs": 5},    # as try 2, half the epochs, selection per epoch
}


def day_val_yaml() -> Path:
    """The 500 held-out COCO train images of night_mix val, as their own dataset (labels sit next to them)."""
    root = D / "night_mix"
    lst = root / "day_val.txt"
    lst.write_text("".join(f"{p}\n" for p in sorted((root / "images" / "val").glob("coco_*.jpg"))))
    y = root / "day_val.yaml"
    names = (MIX.read_text().split("names:", 1)[1])
    y.write_text(f"path: {root}\ntrain: {lst}\nval: {lst}\nnames:{names}")
    return y


def evaluate(weights, data, split: str) -> float:
    m = YOLO(str(weights)).val(data=str(data), split=split, imgsz=640, batch=16, conf=0.001, half=True,
                               classes=CLASSES, device=0, plots=False, verbose=False)
    return round(float(m.box.map), 4)


def main() -> None:
    which = sys.argv[1]
    cfg = ATTEMPTS[which]
    name = f"attempt3_{which}"
    run_dir = data_dir() / "runs" / "night3" / name
    result = {"date": datetime.now().isoformat(timespec="seconds"), "attempt": which, "train": cfg}
    day_val = day_val_yaml()
    base_val = {"night_val": evaluate(BASE, EXDARK, "val"), "day_val": evaluate(BASE, day_val, "val")}
    result["base_val"] = base_val
    print("base val", base_val, flush=True)
    if not (run_dir / "weights" / f"epoch{cfg['epochs'] - 1}.pt").exists() and not (run_dir / "weights" / "last.pt").exists():
        YOLO(str(BASE)).train(data=str(MIX), epochs=cfg["epochs"], imgsz=640, batch=16, freeze=cfg["freeze"],
                              lr0=cfg["lr0"], lrf=0.1, optimizer="AdamW", warmup_epochs=1, seed=0, deterministic=True,
                              device=0, workers=8, save_period=1, project=str(run_dir.parent), name=name,
                              exist_ok=True, plots=False, verbose=False)
    # Ultralytics saves epoch{N}.pt for N = 0 .. epochs-2 with save_period=1, and last.pt for the final epoch.
    ckpts = [run_dir / "weights" / f"epoch{i}.pt" for i in range(cfg["epochs"] - 1)] + [run_dir / "weights" / "last.pt"]
    per_epoch, chosen = [], None
    for i, ck in enumerate(ckpts, 1):
        if not ck.exists():
            continue
        row = {"epoch": i, "night_val": evaluate(ck, EXDARK, "val"), "day_val": evaluate(ck, day_val, "val")}
        per_epoch.append(row)
        print(row, flush=True)
        if base_val["day_val"] - row["day_val"] > VAL_DAY_STOP:
            row["stop"] = True
            break
        if base_val["day_val"] - row["day_val"] <= VAL_DAY_SLACK and (chosen is None or row["night_val"] > chosen[1]["night_val"]):
            chosen = (ck, row)
    result["per_epoch"] = per_epoch
    if chosen is None:
        result["chosen"] = None
        result["keep_as_default"] = False
        result["why"] = "no epoch kept day val within 0.005 of base: failed without a test run"
    else:
        ck, row = chosen
        result["chosen"] = {"weights": str(ck), **row}
        before = {"night_test": evaluate(BASE, EXDARK, "test"), "day_test": evaluate(BASE, COCO, "val")}
        after = {"night_test": evaluate(ck, EXDARK, "test"), "day_test": evaluate(ck, COCO, "val")}
        result["before"], result["after"] = before, after
        result["night_gain"] = round(after["night_test"] - before["night_test"], 4)
        result["day_drop"] = round(before["day_test"] - after["day_test"], 4)
        result["keep_as_default"] = bool(result["night_gain"] > 0 and result["day_drop"] <= MAX_DAY_DROP)
    out = data_dir() / "logs" / f"night3_{which}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result.get(k) for k in ("chosen", "before", "after", "night_gain", "day_drop", "keep_as_default")},
                     indent=1), "\n->", out)


if __name__ == "__main__":
    main()
