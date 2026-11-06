"""Offline evaluation helpers shared by scripts/eval_events.py (your labelled clips) and
scripts/eval_long_footage.py (hours of public footage): run videos through the REAL pipeline, count
what each rule produced, match against labels, and write a results section into docs/metrics.md.

Vocabulary used in every report:
- alert:  a fired event that would reach your phone (severity high or low);
- review: a fired event that only goes to the review list (the fight rule, docs/decisions.md);
- correct / missed / false: matching against labelled intervals (see `match`).
"""

from __future__ import annotations

import csv
import platform
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

# Which rule (type, action) detects which labelled event type (scripts/label_events.py keys).
RULE_TO_EVENT = {("action", "fight"): "fight", ("action", "climb"): "climb", ("action", "crouch"): "crouch",
                 ("action", "fall"): "fall", ("action", "run"): "run", ("vandalism", None): "vandalism",
                 ("object_moved", None): "bike_theft"}
EVENT_TYPES = set(RULE_TO_EVENT.values()) | {"normal"}
DAY_START = datetime(2026, 1, 1, 12, 0)    # clips labelled "day" are replayed as if they started at noon,
NIGHT_START = datetime(2026, 1, 1, 23, 0)  # "night" ones at 23:00, so night-only rules apply to them


@dataclass
class Label:
    clip: str
    event_type: str
    start: float
    end: float
    light: str


@dataclass(frozen=True)
class Fired:
    """One fired event from the pipeline: which rule, which labelled type it stands for, when (s)."""
    clip: str
    rule_id: str
    kind: str | None      # labelled event type this rule detects, None for rules outside the kit (zones, lines)
    severity: str         # high | low | review
    t: float


def read_labels(path: Path) -> list[Label]:
    with path.open(newline="", encoding="utf-8") as f:
        return [Label(r["clip"], r["event_type"].strip(), float(r["start_s"]), float(r["end_s"]),
                      (r.get("light") or "day").strip()) for r in csv.DictReader(f)]


def check_labels(labels: list[Label], folder: Path) -> list[str]:
    """Problems that would make the numbers wrong, in plain words (empty list = fine)."""
    problems = []
    for n, lab in enumerate(labels, start=2):  # row 1 is the header
        if not (folder / lab.clip).is_file():
            problems.append(f"row {n}: clip {lab.clip!r} not found in {folder}")
        if lab.event_type not in EVENT_TYPES:
            problems.append(f"row {n}: unknown event type {lab.event_type!r} (use one of {sorted(EVENT_TYPES)})")
        if lab.end < lab.start:
            problems.append(f"row {n}: end {lab.end} is before start {lab.start}")
        if lab.light not in ("day", "night"):
            problems.append(f"row {n}: light must be day or night, not {lab.light!r}")
    by_clip: dict[str, set[str]] = defaultdict(set)
    for lab in labels:
        by_clip[lab.clip].add(lab.light)
    problems += [f"clip {c!r} is labelled both day and night" for c, lights in by_clip.items() if len(lights) > 1]
    return problems


def match(labels: list[Label], events: list[tuple[str, str, float]], tolerance: float) -> dict:
    """labels of ONE clip; events (clip, type, t). Returns per-type counts.

    An event of type T is CORRECT if it falls inside a labelled T interval (± tolerance) not yet found;
    a second event inside an interval already found is a repeat (ignored, not a false alarm);
    otherwise it is FALSE. Labelled intervals never found are MISSED."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "missed": 0, "false": 0})
    used: set[int] = set()
    for _, kind, t in sorted(events, key=lambda e: e[2]):
        hit = next((i for i, lab in enumerate(labels) if i not in used and lab.event_type == kind
                    and lab.start - tolerance <= t <= lab.end + tolerance), None)
        if hit is None:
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


def rule_kinds(engine) -> dict[str, str | None]:
    return {r.id: RULE_TO_EVENT.get((r.type, r.action)) for r in engine.rules}


def run_video(pipe, camera: str, path: Path, start: datetime, fps: float = 0.0,
              max_seconds: float | None = None) -> tuple[list[Fired], float]:
    """Play a video through the pipeline as camera `camera`, starting at wall-clock `start`.

    fps 0 = every frame; otherwise frames are taken at about that rate (like the live system, which
    processes ~10 fps per camera), and the tracker is told that rate. Returns fired events and the
    seconds of video played."""
    import cv2

    kinds = rule_kinds(pipe.engine)
    cap = cv2.VideoCapture(str(path))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(video_fps / fps)) if fps else 1
    pipe.camera(camera, fps=video_fps / step)
    fired, i = [], 0
    while True:
        if max_seconds is not None and i / video_fps >= max_seconds:
            break
        if i % step:
            ok = cap.grab()  # skipped frame: decode nothing more than needed
        else:
            ok, frame = cap.read()
            if ok:
                t = i / video_fps
                for r in pipe.process(camera, frame, start + timedelta(seconds=t))[0]:
                    if r.edge == "fired":
                        fired.append(Fired(path.name, r.rule_id, kinds.get(r.rule_id), r.severity, t))
        if not ok:
            break
        i += 1
    cap.release()
    return fired, i / video_fps


def per_rule_table(fired: list[Fired], seconds: float, rule_ids: list[str] | None = None) -> list[dict]:
    """Alerts and review items per rule, absolute and per hour of footage. Rules in `rule_ids` are listed
    even if they never fired: "0 per hour" is a result, a missing row is not."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"alerts_high": 0, "alerts_low": 0, "review": 0})
    for rule_id in rule_ids or []:
        counts[rule_id]  # noqa: B018 - creates the zero row
    for f in fired:
        key = "review" if f.severity == "review" else ("alerts_high" if f.severity == "high" else "alerts_low")
        counts[f.rule_id][key] += 1
    hours = seconds / 3600 if seconds else float("nan")
    rows = []
    for rule_id, c in sorted(counts.items()):
        alerts = c["alerts_high"] + c["alerts_low"]
        rows.append({"rule": rule_id, **c, "alerts_per_hour": round(alerts / hours, 1),
                     "review_per_hour": round(c["review"] / hours, 1)})
    return rows


def machine_line() -> str:
    """'lab PC: <CPU>, <GPU>' style description of where the numbers came from."""
    from homeguard.runtime.hardware import probe

    hw = probe()
    gpus = ", ".join(f"{g.name} {g.vram_gb} GB" for g in hw.gpus) or "no GPU"
    return f"{platform.node()}: {hw.cpu_name}, {hw.cpu_cores} cores, {gpus}"


def write_metrics_section(metrics: Path, key: str, title: str, body: str) -> None:
    """Put `body` under `title` in docs/metrics.md between markers for `key`, replacing an older
    version of the same section, so re-running the evaluation updates the numbers in place."""
    start, end = f"<!-- auto:{key} start -->", f"<!-- auto:{key} end -->"
    block = f"{start}\n### {title}\n\n{body.strip()}\n{end}"
    text = metrics.read_text(encoding="utf-8") if metrics.exists() else "# Metrics\n"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    text = pattern.sub(lambda _: block, text) if pattern.search(text) else text.rstrip() + "\n\n" + block + "\n"
    metrics.write_text(text, encoding="utf-8")


def markdown_table(rows: list[dict], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in columns) + " |" for r in rows]
    return "\n".join(lines)
