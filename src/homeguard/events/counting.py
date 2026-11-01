"""Line counting: how many people (or vehicles) went IN and OUT through each counting line, per day.

Different from alert rules on purpose: every crossing counts (no cooldown, no dedupe, no severity),
because the goal is a total, not a notification. Crossings use the same hysteresis as the rules
(geometry.LineSideTracker). Lines to count are the lines in zones.yaml that have a `count:` list:

    gate: {a: [0.2, 0.8], b: [0.8, 0.8], in_side: left, count: [person, car]}

Totals are kept per (day, camera, line, class, direction) in memory and written to the database
(storage/db.py, table line_counts) by the hub.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from homeguard.config import CONFIG_DIR, load_yaml
from homeguard.events.geometry import LineSideTracker, anchor


@dataclass(frozen=True)
class CountLine:
    camera: str
    name: str
    a: tuple[float, float]
    b: tuple[float, float]
    in_side: str
    classes: tuple[str, ...]


@dataclass(frozen=True)
class Crossing:
    time: datetime
    camera: str
    line: str
    class_name: str
    direction: str   # "in" | "out"
    track_id: int


def load_count_lines(zones_path: Path | None = None) -> list[CountLine]:
    data = load_yaml(zones_path or CONFIG_DIR / "zones.yaml")
    lines = []
    for cam, geo in (data.get("cameras") or {}).items():
        for name, ln in (geo.get("lines") or {}).items():
            if ln.get("count"):
                lines.append(CountLine(cam, name, tuple(ln["a"]), tuple(ln["b"]), ln["in_side"], tuple(ln["count"])))
    return lines


class LineCounter:
    def __init__(self, lines: list[CountLine], margin: float = 0.02) -> None:
        self.lines = lines
        self.trackers = {(ln.camera, ln.name): LineSideTracker(ln.a, ln.b, margin) for ln in lines}
        self.totals: Counter[tuple[date, str, str, str, str]] = Counter()

    def update(self, camera: str, now: datetime, width: int, height: int,
               tracks: Iterable[tuple[int, str, tuple[float, float, float, float]]]) -> list[Crossing]:
        """tracks: (track_id, class_name, xyxy box in pixels) for this frame. Returns new crossings."""
        tracks = list(tracks)
        out = []
        for ln in self.lines:
            if ln.camera != camera:
                continue
            tracker = self.trackers[(ln.camera, ln.name)]
            for tid, cls, box in tracks:
                if cls not in ln.classes:
                    continue
                d = tracker.update(tid, anchor(box, width, height))
                if d == 0:
                    continue
                direction = "in" if (d > 0) == (ln.in_side == "left") else "out"
                out.append(Crossing(now, camera, ln.name, cls, direction, tid))
                self.totals[(now.date(), camera, ln.name, cls, direction)] += 1
        return out

    def day_totals(self, day: date) -> dict[tuple[str, str, str], dict[str, int]]:
        """{(camera, line, class): {"in": n, "out": m}} for one day."""
        result: dict[tuple[str, str, str], dict[str, int]] = {}
        for (d, cam, line, cls, direction), n in self.totals.items():
            if d == day:
                result.setdefault((cam, line, cls), {"in": 0, "out": 0})[direction] += n
        return result
