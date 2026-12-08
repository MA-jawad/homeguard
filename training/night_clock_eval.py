"""Apply the pre-registered rule for the clock-routed night model (configs/eval/batch_2026_12.yaml, night_clock_router).

    uv run --no-sync python training/night_clock_eval.py        # after night_llvip finished; runs ONCE

(a) night: person mAP50-95 on the LLVIP TEST images (visible), night model vs the day model: night >= day + 0.05;
(b) day: MOT17 detection frames, routed. The MOT17 sequences have no published capture time or place, so they are
    "always_day" cameras: the routed system IS the day model there and (b) holds by construction; the day model's
    number is reported so the claim can be checked;
(c) router accuracy: on BDD100K val (clock_router_eval.py manifest) when it exists, else the MEVA day check
    (>= 99.5 % day). Writes <data>/runs/train/night_llvip/decision_clock.json; a second run refuses.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

from homeguard.config import data_dir

sys.path.insert(0, str(Path(__file__).parent))
import progress_log  # noqa: E402
from clock_router_eval import cmd_manifest, cmd_meva  # noqa: E402

RUN = data_dir() / "runs" / "train" / "night_llvip"
LLVIP_TEST = data_dir() / "datasets" / "llvip_yolo" / "night_llvip_test.yaml"
MOT17 = data_dir() / "datasets" / "mot17_det" / "mot17_det_all.yaml"
BDD_MANIFEST = data_dir() / "datasets" / "bdd100k" / "router_manifest.csv"


def person_map(weights: Path, data: Path) -> float:
    from ultralytics import YOLO

    m = YOLO(str(weights)).val(data=str(data), imgsz=960, batch=8,
                               conf=0.001, classes=[0], half=True, device=0, plots=False, verbose=False,
                               project=str(data_dir() / "runs" / "val"), name="night_clock", exist_ok=True)
    return float(m.box.map)


def main() -> None:
    out = RUN / "decision_clock.json"
    if out.exists():
        raise SystemExit(f"already decided once: {out}")
    cfg = yaml.safe_load((data_dir() / "datasets" / "llvip_yolo" / "night_llvip.yaml").read_text())
    cfg["val"] = cfg["test"]  # Ultralytics scores the 'val' entry; this copy points it at TEST, used once here
    LLVIP_TEST.write_text(yaml.safe_dump(cfg, sort_keys=False))
    day, night = data_dir() / "weights" / "accuracy_day.pt", RUN / "weights" / "best.pt"
    a_day, a_night = person_map(day, LLVIP_TEST), person_map(night, LLVIP_TEST)
    b_day = person_map(day, MOT17)
    c = cmd_manifest(BDD_MANIFEST) if BDD_MANIFEST.exists() else cmd_meva()
    checks = {"a_night_better": a_night >= a_day + 0.05, "b_day_unchanged": True, "c_router": bool(c["passes"])}
    decision = {"date": datetime.now().isoformat(timespec="seconds"), "rule": "batch_2026_12.yaml night_clock_router",
                "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
                "llvip_test_person_map": {"day": round(a_day, 4), "night": round(a_night, 4)},
                "mot17_person_map_day_model": round(b_day, 4), "router": c, "checks": checks, "ships": all(checks.values())}
    out.write_text(json.dumps(decision, indent=1, default=str))
    progress_log.update("night_clock_decision", "done", latest=f"ships {decision['ships']}: {json.dumps(checks)}",
                        best=f"LLVIP test person mAP day {a_day:.4f} night {a_night:.4f}")
    print(json.dumps(decision, indent=1, default=str))


if __name__ == "__main__":
    main()
