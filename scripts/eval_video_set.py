"""Run the complete pipeline of a hardware profile over a labelled set of PUBLIC video files, and score it.

    uv run --no-sync python scripts/eval_video_set.py hmdb_climb --part dev        # build the list, run, score
    uv run --no-sync python scripts/eval_video_set.py ucf_crime --part test
    uv run --no-sync python scripts/eval_video_set.py hmdb_climb --part dev --no-motion-veto   # diagnostic variant
    uv run --no-sync python scripts/eval_video_set.py ucf_crime --part test --tag b202612      # re-run, new result files

The sets and their dev / test parts are pre-registered in configs/eval/real_video_splits.yaml; each `build_*` function
below turns one of them into items {path, group, label, positive, window}. One Pipeline with the profile's models (as
`homeguard run` loads them) plays every clip as its OWN camera (camera id = clip number), so tracks, skeleton
histories, video-model windows, motion state and rule timers start empty for each clip, exactly as with a fresh
pipeline, without reloading four models per clip. The MEVA rule set applies camera-wide, no zones unless the set has
its own zones file, and each clip starts at noon so the night-only rules stay off. Restartable: finished clips are kept in
~/hg-data/logs/eval_<set>_<part>[_noveto][_<tag>].partial.json. The result file records the git commit.

Scoring, per item: `fired` = every event (rule, severity, time). A positive item is FOUND when an event of one of its
`rules` fires inside its `window` (seconds; None = anywhere in the clip). A negative item is a FALSE ALARM when any
instant alert (severity high) or review item fires anywhere in it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from homeguard.config import CONFIG_DIR, REPO_ROOT, data_dir, load_yaml
from homeguard.evaluation import DAY_START, Fired, machine_line, run_video
from homeguard.storage import atomic

SETS = load_yaml(CONFIG_DIR / "eval" / "real_video_splits.yaml")


# ---- the sets ------------------------------------------------------------------------------------------------------

def build_hmdb_climb(part: str) -> list[dict]:
    """HMDB-51 official split 1: label 1 = dev, 2 = test (configs/eval/real_video_splits.yaml, climbing_hmdb51)."""
    root = data_dir() / "datasets" / "hmdb51" / "raw"
    cfg = SETS["climbing_hmdb51"]
    want = {"dev": "1", "test": "2"}[part]
    items = []
    for cls in [cfg["events"]] + list(cfg["look_alikes"]):
        for line in (root / "testTrainMulti_7030_splits" / f"{cls}_test_split1.txt").read_text().split("\n"):
            parts = line.split()
            if len(parts) == 2 and parts[1] == want:
                items.append({"path": str(root / cls / parts[0]), "group": cls, "positive": cls == cfg["events"],
                              "rules": ["climbing"], "window": None})
    return items


UCF_CATEGORY_RULES = {  # which HomeGuard rule could stand for each category (stated before running)
    "Vandalism": ["vandalism"], "Stealing": ["bike_moved"], "Burglary": ["bike_moved"],
    "Robbery": ["fight", "vandalism"], "Fighting": ["fight"]}


def build_ucf_crime(part: str) -> list[dict]:
    """UCF-Crime TEST: the official test videos of the five categories + every Normal test video, with the official
    frame-level windows (Temporal_Anomaly_Annotation_for_Testing_Videos.txt: name, class, s1, e1, s2, e2 in frames)."""
    if part != "test":
        raise SystemExit("ucf_crime: only the pre-registered TEST part is built (dev is reserved for a rule change)")
    import cv2

    root = data_dir() / "datasets" / "ucf_crime"
    videos = {p.name: p for p in (root / "videos").rglob("*.mp4")}
    items = []
    for line in (root / "downloads" / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt").read_text().split("\n"):
        f = line.split()
        if len(f) < 6:
            continue
        name, cls = f[0], f[1]
        if cls not in UCF_CATEGORY_RULES and cls != "Normal":
            continue
        if name not in videos:
            raise SystemExit(f"{name} not found under {root / 'videos'}: download / extraction incomplete")
        fps = cv2.VideoCapture(str(videos[name])).get(cv2.CAP_PROP_FPS) or 30.0
        windows = [(int(a) / fps - 2.0, int(b) / fps + 5.0) for a, b in ((f[2], f[3]), (f[4], f[5])) if int(a) >= 0]
        items.append({"path": str(videos[name]), "group": cls, "positive": cls != "Normal",
                      "rules": UCF_CATEGORY_RULES.get(cls, []), "window": windows or None})
    return items


def build_street_scene(part: str) -> list[dict]:
    """Street Scene TRAIN sequences (normal by definition): the false-alarm part only (amendment 2026-11-17)."""
    if part != "dev":
        raise SystemExit("street_scene: only the 46 normal TRAIN sequences are run (use --part dev); see the amendment")
    root = data_dir() / "datasets" / "street_scene" / "StreetScene" / "Train"
    return [{"path": str(d), "group": "train_normal", "positive": False, "rules": [], "window": None}
            for d in sorted(root.glob("Train*")) if d.is_dir()]


BUILDERS = {"hmdb_climb": build_hmdb_climb, "ucf_crime": build_ucf_crime, "street_scene": build_street_scene}


def run_frames(pipe, camera: str, folder: Path, start, fps: float, folder_fps: float = 15.0):
    """Like homeguard.evaluation.run_video, for a folder of JPEG frames (Street Scene): every step-th frame, the time
    from the frame's own number, so frames removed from the start of a sequence keep their place in time."""
    import cv2
    from datetime import timedelta

    from homeguard.evaluation import rule_kinds

    kinds = rule_kinds(pipe.engine)
    frames = sorted(folder.glob("*.jpg"))
    step = max(1, round(folder_fps / fps)) if fps else 1
    pipe.camera(camera, fps=folder_fps / step)
    fired, first = [], int(frames[0].stem) if frames else 1
    for i, f in enumerate(frames):
        if i % step:
            continue
        t = (int(f.stem) - first) / folder_fps
        for r in pipe.process(camera, cv2.imread(str(f)), start + timedelta(seconds=t))[0]:
            if r.edge == "fired":
                fired.append(Fired(folder.name, r.rule_id, kinds.get(r.rule_id), r.severity, t))
    return fired, (int(frames[-1].stem) - first + 1) / folder_fps if frames else 0.0


# ---- running ---------------------------------------------------------------------------------------------------------

def code_version() -> dict:
    def git(*a: str) -> str:
        return subprocess.run(["git", "-C", str(REPO_ROOT), *a], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"),
            "uncommitted_changes_in_src_or_configs": bool(git("status", "--porcelain", "--", "src", "configs"))}


def run(items: list[dict], partial: Path, profile_name: str, motion_veto: bool, zones: Path | None, fps: float) -> dict:
    from homeguard.events.rules import RuleEngine
    from homeguard.pipeline import Pipeline, load_pipeline_config
    from homeguard.runtime.profiles import load_profiles, resolve_models

    rules = REPO_ROOT / "configs" / "eval" / "meva_rules.yaml"
    if zones is not None:
        # The set's zones file names ONE camera; every clip plays as its own camera id, so give each id those zones.
        import tempfile

        import yaml
        cams = yaml.safe_load(zones.read_text())["cameras"]
        geometry = next(iter(cams.values()))
        tmp = Path(tempfile.mkdtemp()) / "zones.yaml"
        tmp.write_text(yaml.safe_dump({"cameras": {f"clip{k}": geometry for k in range(len(items))}}))
        zones = tmp
    zones = zones or REPO_ROOT / "configs" / "eval" / "no_zones.yaml"
    profile = next(p for p in load_profiles() if p.name == profile_name)
    det, models, _ = resolve_models(profile, data_dir() / "weights")
    done: dict[str, dict] = json.loads(partial.read_text()) if partial.exists() else {}
    cfg = load_pipeline_config(cameras=["clip"], snapshots=False, motion_veto=motion_veto,
                               event_dir=str(data_dir() / "tmp" / "eval_video_set"))
    pipe = Pipeline(cfg, engine=RuleEngine.from_config(rules, zones), with_face=False, with_reid=False,
                    with_actions=True, zones_path=zones, detector_overrides=det, model_overrides=models)
    for k, it in enumerate(items):
        if it["path"] in done:
            continue
        t0 = time.monotonic()
        path = Path(it["path"])
        play = run_frames if path.is_dir() else run_video
        fired, seconds = play(pipe, f"clip{k}", path, DAY_START, fps)  # its own camera: fresh state
        done[it["path"]] = {"seconds": round(seconds, 2), "wall_s": round(time.monotonic() - t0, 1),
                            "fired": [f.__dict__ for f in fired]}
        atomic.write_text(partial, json.dumps(done))
        print(f"{k + 1}/{len(items)} {it['group']} {path.name[:60]} {sorted({f.rule_id for f in fired})}", flush=True)
    return done


def score(items: list[dict], done: dict) -> dict:
    per_group: dict[str, dict] = defaultdict(lambda: {"n": 0, "found": 0, "false_alarm": 0, "seconds": 0.0})
    rows = []
    for it in items:
        rec = done[it["path"]]
        fired = [Fired(**f) for f in rec["fired"]]
        g = per_group[it["group"]]
        g["n"] += 1
        g["seconds"] += rec["seconds"]
        alerts = [f for f in fired if f.severity in ("high", "review")]
        if it["positive"]:
            hit = [f for f in fired if f.rule_id in it["rules"] and (
                it["window"] is None or any(a <= f.t <= b for a, b in it["window"]))]
            g["found"] += bool(hit)
        else:
            g["false_alarm"] += bool(alerts)
        rows.append({"clip": Path(it["path"]).name, "group": it["group"], "positive": it["positive"],
                     "alerts": [(f.rule_id, f.severity, round(f.t, 1)) for f in alerts]})
    return {"per_group": dict(per_group), "per_clip": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", choices=sorted(BUILDERS))
    ap.add_argument("--part", required=True, choices=["dev", "test"])
    ap.add_argument("--profile", default="accuracy_cuda")
    ap.add_argument("--no-motion-veto", action="store_true", help="diagnostic: the shipped setting is ON")
    ap.add_argument("--zones", type=Path, help="a zones file for the set's camera (Street Scene)")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--tag", default="", help="suffix for the result files, so a re-run with new models keeps the old ones")
    args = ap.parse_args()
    from homeguard.logging_setup import setup_logging
    setup_logging(level="WARNING")
    items = BUILDERS[args.set](args.part)
    variant = ("_noveto" if args.no_motion_veto else "") + (f"_{args.tag}" if args.tag else "")
    logs = data_dir() / "logs"
    partial = logs / f"eval_{args.set}_{args.part}{variant}.partial.json"
    version = code_version()
    print(f"{args.set} {args.part}: {len(items)} clips, profile {args.profile}, veto {'off' if args.no_motion_veto else 'on'}, code {version}")
    done = run(items, partial, args.profile, not args.no_motion_veto, args.zones, args.fps)
    result = {"date": datetime.now().isoformat(timespec="seconds"), "machine": machine_line(), "code": version,
              "command": "uv run --no-sync python scripts/eval_video_set.py " + " ".join(sys.argv[1:]),
              "set": args.set, "part": args.part, "profile": args.profile, "motion_veto": not args.no_motion_veto,
              "clips": len(items), "hours": round(sum(done[i["path"]]["seconds"] for i in items) / 3600, 3),
              **score(items, done)}
    out = logs / f"eval_{args.set}_{args.part}{variant}.json"
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result["per_group"], indent=1))
    print("result ->", out)


if __name__ == "__main__":
    main()
