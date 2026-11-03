"""Precision and recall per event type on your own labelled recordings (scripts/label_events.py).

    uv run python scripts/eval_events.py ~/hg-data/staged/                 # uses <folder>/labels.csv
    uv run python scripts/eval_events.py ~/hg-data/staged/ --camera gate --rules configs/rules.yaml

Every clip in labels.csv goes through the real pipeline offline (detector -> tracker -> pose actions ->
rules), at the clip's own frame rate, as camera `--camera` (its zones and rules apply). Recognition is
off: staged actors would otherwise need enrolling.

Matching, per event type: a pipeline event of type T counts as CORRECT if its time falls inside a
labelled T interval of the same clip (with --tolerance seconds of slack at both ends); each labelled
interval is found at most once. Unmatched labels are MISSED, unmatched events are FALSE.
Clips labelled "normal" (look-alikes: tying shoes, hugging, walking a bike) contribute only false
alarms, reported per hour of normal footage. Results are split by light (day / night).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

# Which rule TYPE (configs/rules.yaml) produces which labelled event type.
RULE_TO_EVENT = {("action", "fight"): "fight", ("action", "climb"): "climb", ("action", "crouch"): "crouch",
                 ("action", "fall"): "fall", ("action", "run"): "run", ("vandalism", None): "vandalism",
                 ("object_moved", None): "bike_theft"}


@dataclass
class Label:
    clip: str
    event_type: str
    start: float
    end: float
    light: str


def read_labels(path: Path) -> list[Label]:
    with path.open(newline="", encoding="utf-8") as f:
        return [Label(r["clip"], r["event_type"], float(r["start_s"]), float(r["end_s"]), r.get("light") or "day")
                for r in csv.DictReader(f)]


def match(labels: list[Label], events: list[tuple[str, str, float]], tolerance: float) -> dict:
    """labels of ONE clip; events (clip, type, t). Returns per-type counts."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "missed": 0, "false": 0})
    used: set[int] = set()
    for _, kind, t in sorted(events, key=lambda e: e[2]):
        hit = next((i for i, lab in enumerate(labels) if i not in used and lab.event_type == kind
                    and lab.start - tolerance <= t <= lab.end + tolerance), None)
        if hit is None:
            # An event inside an already-found interval of the same type is a repeat, not a new false alarm.
            repeat = any(lab.event_type == kind and lab.start - tolerance <= t <= lab.end + tolerance for lab in labels)
            if not repeat:
                out[kind]["false"] += 1
        else:
            used.add(hit)
            out[kind]["correct"] += 1
    for i, lab in enumerate(labels):
        if lab.event_type != "normal" and i not in used:
            out[lab.event_type]["missed"] += 1
    return out


def run_clip(pipe, camera: str, path: Path) -> tuple[list[tuple[str, str, float]], float]:
    import cv2

    rule_kind = {r.id: RULE_TO_EVENT.get((r.type, r.action)) for r in pipe.engine.rules}
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    t0 = datetime(2026, 1, 1, 12, 0)
    events, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        for r in pipe.process(camera, frame, t0 + timedelta(seconds=t))[0]:
            kind = rule_kind.get(r.rule_id)
            if kind and r.edge == "fired":
                events.append((path.name, kind, t))
        i += 1
    cap.release()
    return events, i / fps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--camera", default="replay", help="camera id whose zones/rules apply")
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--zones", type=Path)
    parser.add_argument("--tolerance", type=float, default=2.0)
    args = parser.parse_args()

    from homeguard.config import data_dir
    from homeguard.events.rules import RuleEngine
    from homeguard.logging_setup import setup_logging
    from homeguard.pipeline import Pipeline, load_pipeline_config
    setup_logging(level="WARNING")

    labels = read_labels(args.csv or args.folder / "labels.csv")
    by_clip: dict[str, list[Label]] = defaultdict(list)
    for lab in labels:
        by_clip[lab.clip].append(lab)
    totals: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: {"correct": 0, "missed": 0, "false": 0})
    normal_seconds: dict[str, float] = defaultdict(float)
    cfg = load_pipeline_config(cameras=[args.camera], snapshots=False, event_dir=str(data_dir() / "tmp" / "eval_events"))
    for clip, clip_labels in sorted(by_clip.items()):
        # A fresh pipeline per clip: no tracks or timers carried over from the previous clip.
        pipe = Pipeline(cfg, engine=RuleEngine.from_config(args.rules, args.zones), with_face=False, with_reid=False,
                        with_actions=True, zones_path=args.zones)
        events, seconds = run_clip(pipe, args.camera, args.folder / clip)
        light = clip_labels[0].light
        if all(lab.event_type == "normal" for lab in clip_labels):
            normal_seconds[light] += seconds
        for kind, c in match(clip_labels, events, args.tolerance).items():
            for k, v in c.items():
                totals[(kind, light)][k] += v
        print(clip, light, [f"{k}@{t:.1f}s" for _, k, t in events])
    rows = []
    for (kind, light), c in sorted(totals.items()):
        p = c["correct"] / max(c["correct"] + c["false"], 1)
        r = c["correct"] / max(c["correct"] + c["missed"], 1)
        rows.append({"event_type": kind, "light": light, **c, "precision": round(p, 3), "recall": round(r, 3)})
    false_normal = {light: sum(c["false"] for (k, lt), c in totals.items() if lt == light) for light in normal_seconds}
    result = {"date": datetime.now().isoformat(timespec="seconds"), "per_type": rows,
              "normal_footage_seconds": dict(normal_seconds),
              "false_alarms_per_hour_on_normal": {lt: round(false_normal[lt] / s * 3600, 1)
                                                  for lt, s in normal_seconds.items() if s}}
    print(json.dumps(result, indent=1))
    out = data_dir() / "logs" / f"eval_events_staged_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
