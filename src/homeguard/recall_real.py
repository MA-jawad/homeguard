"""Real evidence for the recall suite: public videos where the event really happens, through the full pipeline.

Datasets (CC BY 4.0, docs/licenses.md), downloaded by hand into ~/hg-data/datasets/ (see scripts/recall_suite.py):
- GMDCSA-24 (Alam et al. 2024, Zenodo 10.5281/zenodo.13354453): 4 actors, 79 falls + 81 daily activities
  (sleeping on a bed, sitting, picking things up) in a room, with per-clip intervals.
- CAUCAFall (Eraso et al. 2022, Mendeley 10.17632/7w7fccy7ky.4): 10 actors, 5 fall types + 5 daily
  activities including KNEELING and PICKING UP AN OBJECT, home-like room, day and night (IR).

Each clip runs ONCE through detector -> tracker -> pose (cached in ~/hg-data/cache/recall), then the shipped
rules are replayed over it. Two results per clip, because these clips are short (4-12 s) and often end less
than 2 s after the fall, before the fall rule's 2 s wait is over:
- state: the action monitor reported the event (what the rule waits on);
- alert: the rule fired.
None of these clips was used to design a rule; they are held out by construction.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

from homeguard import eval_models
from homeguard.config import data_dir
from homeguard.evaluation import DAY_START
from homeguard.events.rules import RuleEngine
from homeguard.recall_scenarios import RULES, ZONES
from homeguard.replay import build_cache, load_cache, replay

FALLING = re.compile(r"Falling[^\[]*\[\s*([\d.]+)\s*to\s*([\d.]+)\s*\]")
KIND_OF_RULE = {"fall": "fall", "crouching_at_door": "crouch", "climbing": "climb"}


@dataclass
class RealClip:
    dataset: str
    path: Path
    rule: str
    positive: bool
    window: tuple[float, float] | None   # seconds in which the event happens (positives)
    activity: str                        # what the actor does, from the dataset's labels


def gmdcsa_clips() -> list[RealClip]:
    roots = list((data_dir() / "datasets" / "gmdcsa24" / "raw").glob("*GMDCSA24*"))
    if not roots:
        return []
    out = []
    for subject in sorted(roots[0].glob("Subject *")):
        for kind in ("Fall", "ADL"):
            with (subject / f"{kind}.csv").open(newline="", encoding="utf-8-sig") as f:
                for row in csv.reader(f):
                    if not row or not row[0].strip().endswith(".mp4"):
                        continue
                    labels, description = ",".join(row[5:]), row[4].strip()
                    m = FALLING.search(labels)
                    if kind == "Fall" and not m:
                        continue  # a fall clip without a fall interval: cannot be scored
                    window = (float(m.group(1)), float(m.group(2))) if kind == "Fall" else None
                    out.append(RealClip("GMDCSA-24", subject / kind / row[0].strip(), "fall", kind == "Fall",
                                        window, description))
    return out


def caucafall_clips() -> list[RealClip]:
    """CAUCAFall: one folder per subject and activity, e.g. Subject.1/Fall backwards, Subject.1/Kneel."""
    root = data_dir() / "datasets" / "caucafall" / "raw"
    out = []
    for video in sorted(root.rglob("*.avi")) + sorted(root.rglob("*.mp4")):
        activity = video.parent.name
        low = activity.lower()
        if low.startswith("fall"):
            out.append(RealClip("CAUCAFall", video, "fall", True, None, activity))
            continue
        out.append(RealClip("CAUCAFall", video, "fall", False, None, activity))
        # Kneeling and picking something up are the nearest real things to crouching at a lock in this set:
        # a PROXY (nobody stays low at a door for 5 s), so they are reported per activity, not as recall.
        out.append(RealClip("CAUCAFall", video, "crouching_at_door", "kneel" in low or "pick" in low, None, activity))
    return out


def cache_clip(clip: RealClip, pipe_factory) -> tuple[Path, Path]:
    """Detector + tracker + pose once per clip, plus one seat scan of the first frame (the room's chairs and bed)."""
    import cv2

    stem = f"{clip.dataset}_{clip.path.parent.parent.name}_{clip.path.parent.name}_{clip.path.stem}".replace(" ", "_")
    out = eval_models.cache_dir("recall") / f"{stem}.pkl.gz"
    seats = out.with_suffix("").with_suffix(".seats.json")
    if not out.exists():
        build_cache(pipe_factory(), "replay", clip.path, out)
    furniture = out.with_suffix("").with_suffix(".furniture.json")  # beds and couches (fall rule), same scan
    if not seats.exists() or not furniture.exists():
        cap = cv2.VideoCapture(str(clip.path))
        ok, frame = cap.read()
        cap.release()
        found = _seat_detector().scan_room(frame) if ok else ([], [])
        if not seats.exists():  # kept as it was: the seat map the frozen numbers used
            seats.write_text(json.dumps([[0.0, *map(float, b)] for b in found[0]]))
        furniture.write_text(json.dumps([[0.0, *map(float, b)] for b in found[1]]))
    return out, seats


_detector = None


def _seat_detector():
    """One detector for all seat scans (the same scan the live pipeline runs every 30 s)."""
    global _detector
    if _detector is None:
        from homeguard.vision.detect import Detector, load_detector_config
        _detector = Detector(load_detector_config(**eval_models.detector_overrides()))
    return _detector


def score_clip(clip: RealClip, cache_path: Path, seats_path: Path, monitor_args: dict | None = None,
               rules_path: Path | None = None) -> dict:
    from homeguard.vision.actions import ActionMonitor

    cache = load_cache(cache_path)
    monitor = ActionMonitor(None, **(monitor_args or {}))
    states: list[float] = []
    original = monitor.update

    def spy(camera, t, people):
        obs = original(camera, t, people)
        if any(a.kind == KIND_OF_RULE[clip.rule] for a in obs):
            states.append(t - DAY_START.timestamp())
        return obs

    monitor.update = spy
    furniture_path = seats_path.with_name(seats_path.name.replace(".seats.json", ".furniture.json"))
    furniture = json.loads(furniture_path.read_text()) if furniture_path.exists() else None
    fired = [f for f in replay(cache, "replay", RuleEngine.from_config(rules_path or RULES, ZONES), monitor, DAY_START,
                               json.loads(seats_path.read_text()), furniture) if f.rule_id == clip.rule]
    lo, hi = (clip.window[0] - 1.0, clip.window[1] + 3.0) if clip.window else (0.0, cache.seconds + 1)
    return {"dataset": clip.dataset, "clip": str(clip.path.relative_to(data_dir() / "datasets"))
            if clip.path.is_relative_to(data_dir() / "datasets") else str(clip.path),  # stills live in the cache "rule": clip.rule,
            "positive": clip.positive, "activity": clip.activity, "seconds": round(cache.seconds, 1),
            "state": any(lo <= t <= hi for t in states), "alert": any(lo <= f.t <= hi for f in fired),
            "any_alert": bool(fired)}


def pipe_factory():
    from homeguard.pipeline import Pipeline, load_pipeline_config
    # motion_veto off: a cache stores what the models saw; these clips are fixed cameras (0 moving moments in all 260).
    cfg = load_pipeline_config(cameras=["replay"], snapshots=False, pose_scope="all", motion_veto=False,
                               event_dir=str(data_dir() / "tmp" / "recall_cache"), pose_model=eval_models.pose_model())
    return Pipeline(cfg, with_face=False, with_reid=False, with_actions=True, detector_overrides=eval_models.detector_overrides() or {"backend": "torch"})


def real_videos() -> list[dict]:
    """Per dataset, rule and kind: clips where the state / the alert appeared."""
    clips = gmdcsa_clips() + caucafall_clips()
    per_clip = [score_clip(c, *cache_clip(c, pipe_factory)) for c in clips]
    (data_dir() / "logs" / "recall_real_clips.json").write_text(json.dumps(per_clip, indent=1))
    rows: dict[tuple, dict] = {}
    for r in per_clip:
        group = r["activity"] if r["rule"] == "crouching_at_door" else ("falls" if r["positive"] else "daily activities")
        key = (r["rule"], r["dataset"], r["positive"], group)
        row = rows.setdefault(key, {"rule": r["rule"], "scenario": f"{r['dataset']} {group}",
                                    "kind": "event" if r["positive"] else "look-alike", "evidence": "real",
                                    "n": 0, "state": 0, "alert": 0, "note": ""})
        row["n"] += 1
        row["state"] += r["state"] if r["positive"] else r["any_alert"] or r["state"]
        row["alert"] += r["alert"] if r["positive"] else r["any_alert"]
    for row in rows.values():
        n = row["n"]
        if row["kind"] == "event":
            row["rate"] = f"alert {row['alert']}/{n}, state {row['state']}/{n}"
            row["reads_as"] = f"recall {row['alert'] / n:.2f} (state {row['state'] / n:.2f})"
        else:
            row["rate"] = f"alert {row['alert']}/{n}, state {row['state']}/{n}"
            row["reads_as"] = f"false alarms on {row['alert']} of {n} clips"
    return sorted(rows.values(), key=lambda r: (r["rule"], r["scenario"]))
