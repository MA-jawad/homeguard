"""False fight alarms under the review policy, on normal PUBLIC footage (nobody fights).

    uv run python scripts/eval_fight_policy.py

The real pipeline (YOLO26m -> ByteTrack -> re-link -> YOLO26s-pose -> ActionMonitor with the fight GRU ->
rules), offline at each source's own frame rate, with ONE rule: the fight rule from configs/rules.yaml
(review first; HIGH only after escalate_after_s with someone in an escalation zone).
- MOT17 train, all 7 sequences. Escalation zones: the eval zones on MOT17-02/04/09 (plaza, bike_area,
  shopfront); the moving-camera sequences have none. MOT17-02/04/05/09 were the GRU's hard negatives,
  so they are reported apart from the unseen MOT17-10/11/13.
- The COCO loop video (60 s, still photos, many with people close together), as camera `replay` with
  its driveway / porch zones.
Counts review events and HIGH alerts per hour of footage.
"""

from __future__ import annotations

import configparser
import json
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import yaml

from homeguard.config import CONFIG_DIR, REPO_ROOT, data_dir, load_yaml
from homeguard.events.rules import RuleEngine
from homeguard.logging_setup import setup_logging
from homeguard.pipeline import Pipeline, load_pipeline_config

MOT = data_dir() / "datasets" / "MOT17" / "train"
SEEN = ("MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09")  # used as hard negatives in training
CAM = {"MOT17-02": "mot02", "MOT17-04": "mot04", "MOT17-09": "mot09"}
T0 = datetime(2026, 11, 3, 23, 0)  # night: the policy is the same at any hour


def rules_and_zones(tmp: Path) -> tuple[Path, Path]:
    fight = next(r for r in load_yaml(CONFIG_DIR / "rules.yaml")["rules"] if r["id"] == "fight")
    fight["escalate_zones"] = ["plaza", "bike_area", "shopfront", "driveway", "porch"]
    zones = load_yaml(REPO_ROOT / "configs" / "eval" / "mot17_zones.yaml")
    zones["cameras"].update(load_yaml(CONFIG_DIR / "zones.yaml")["cameras"])
    (tmp / "rules.yaml").write_text(yaml.safe_dump({"rules": [fight]}))
    (tmp / "zones.yaml").write_text(yaml.safe_dump(zones))
    return tmp / "rules.yaml", tmp / "zones.yaml"


def frames(source):
    if isinstance(source, Path) and source.suffix == ".mp4":
        cap = cv2.VideoCapture(str(source))
        fps = cap.get(cv2.CAP_PROP_FPS)
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield i / fps, frame
            i += 1
        cap.release()
    else:
        info = configparser.ConfigParser()
        info.read(source / "seqinfo.ini")
        fps = float(info["Sequence"]["frameRate"])
        for i, p in enumerate(sorted((source / "img1").glob("*.jpg"))):
            yield i / fps, cv2.imread(str(p))


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pose-scope", choices=["rules", "all"], help="override pipeline.yaml pose_scope")
    parser.add_argument("--pose-fp32", action="store_true", help="run the pose model in FP32 (diagnosis)")
    parser.add_argument("--only", nargs="*", help="only these sources, e.g. MOT17-04 coco_loop")
    args = parser.parse_args()
    setup_logging(level="WARNING")
    with tempfile.TemporaryDirectory() as tmp:
        rules, zones = rules_and_zones(Path(tmp))
        sources = [(seq, CAM.get(seq, seq.lower()), MOT / seq) for seq in sorted(p.name for p in MOT.iterdir())]
        sources.append(("coco_loop", "replay", data_dir() / "videos" / "coco_loop.mp4"))
        if args.only:
            sources = [s for s in sources if s[0] in args.only]
        result = {"date": datetime.now().isoformat(timespec="seconds"), "pose_scope": args.pose_scope or "config",
                  "pose_fp32": args.pose_fp32, "sources": {}}
        for name, cam, source in sources:
            cfg = load_pipeline_config(cameras=[cam], snapshots=False, event_dir=str(Path(tmp) / "events"),
                                       pose_scope=args.pose_scope)
            pipe = Pipeline(cfg, engine=RuleEngine.from_config(rules, zones), with_face=False, with_reid=False,
                            with_actions=True, zones_path=zones)
            if args.pose_fp32:
                pipe.pose.half = False
            counts = {"review": 0, "high": 0}
            seconds = 0.0
            for t, frame in frames(source):
                records, _, _ = pipe.process(cam, frame, T0 + timedelta(seconds=t))
                for r in records:
                    if r.rule_id == "fight":
                        counts[r.severity] = counts.get(r.severity, 0) + 1
                seconds = t
            group = "coco" if name == "coco_loop" else ("mot17_seen_in_training" if name in SEEN else "mot17_unseen")
            result["sources"][name] = {"group": group, "seconds": round(seconds, 1), **counts}
            print(name, result["sources"][name])
        totals = {}
        for v in result["sources"].values():
            g = totals.setdefault(v["group"], {"seconds": 0.0, "review": 0, "high": 0})
            for k in ("seconds", "review", "high"):
                g[k] += v[k]
        for g in totals.values():
            g["review_per_hour"] = round(g["review"] / g["seconds"] * 3600, 1)
            g["high_per_hour"] = round(g["high"] / g["seconds"] * 3600, 1)
        result["totals"] = totals
        print(json.dumps(totals, indent=1))
        out = data_dir() / "logs" / f"eval_fight_policy_{datetime.now():%Y%m%d_%H%M%S}.json"
        out.write_text(json.dumps(result, indent=1))
        print(f"results -> {out}")


if __name__ == "__main__":
    main()
