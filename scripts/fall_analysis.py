"""Why are falls missed? Per fall clip of the DEV set (CAUCAFall), what the frozen fall rule saw. Refuses GMDCSA-24 (test).

    uv run python scripts/fall_analysis.py           # after scripts/recall_suite.py real (uses its cache)

Split for the fall work of 2026-11-08 (stated before any change): CAUCAFall = dev, GMDCSA-24 = held-out test.
Why this way round: in the previous batch CAUCAFall's missed falls were already looked at frame by frame, GMDCSA-24
only as totals. Fall onset = first frame labelled "fall" in CAUCAFall's per-frame label files (20 fps).

Per clip: the main person (the track nearest the labelled box at the onset), box height/width before and after,
the fastest 1 s drop of the head as a share of standing height, how much of the clip is left after the onset,
breaks in the track, and which part of the frozen rule failed.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from homeguard.config import data_dir
from homeguard.recall_real import cache_clip, caucafall_clips, pipe_factory
from homeguard.replay import load_cache
from homeguard.vision.actions import Person, upright

FPS_LABELS = 20.0


def onset(video: Path) -> tuple[float | None, tuple | None]:
    """(seconds, normalised label box) of the first frame labelled fall."""
    for i, t in enumerate(sorted(video.parent.glob("*.txt"))):
        parts = t.read_text().split()
        if parts and parts[0] == "1":
            return i / FPS_LABELS, tuple(float(v) for v in parts[1:5])
    return None, None


def main_track(cache, t0: float, label_box) -> int | None:
    near = min((f for f in cache.frames if f.people), key=lambda f: abs(f.t - t0), default=None)
    if near is None:
        return None
    cx, cy = label_box[0] * cache.width, label_box[1] * cache.height
    return min(near.people, key=lambda p: np.hypot((p[1][0] + p[1][2]) / 2 - cx, (p[1][1] + p[1][3]) / 2 - cy))[0]


def describe(clip) -> dict:
    cache_path, _ = cache_clip(clip, pipe_factory)
    cache = load_cache(cache_path)
    t0, box = onset(clip.path)
    if t0 is None:
        return {"clip": clip.path.parent.name, "problem": "no fall label"}
    tid = main_track(cache, t0, box)
    seq = [(f.t, Person(tid, b, k)) for f in cache.frames for (i, b, k) in (f.people or []) if i == tid]
    if len(seq) < 5:
        return {"clip": clip.path.parent.name, "problem": "person not tracked"}
    ts = np.array([t for t, _ in seq])
    ratio = np.array([(p.box[3] - p.box[1]) / max(p.box[2] - p.box[0], 1) for _, p in seq])
    height = np.array([p.box[3] - p.box[1] for _, p in seq])
    tops = np.array([p.box[1] for _, p in seq])
    stand = [h for (t, p), h in zip(seq, height) if t < t0 and upright(p)]
    standing = float(np.median(stand)) if stand else float(height[ts < t0].max()) if (ts < t0).any() else float(height.max())
    before, after = ts < t0, ts > t0 + 1.0
    drops = [tops[j] - tops[i] for i in range(len(ts)) for j in range(i + 1, len(ts)) if ts[j] - ts[i] <= 1.05]
    return {"clip": f"{clip.path.parent.parent.name}/{clip.path.parent.name}", "type": clip.path.parent.name,
            "onset_s": round(t0, 1), "clip_left_s": round(cache.seconds - t0, 1),
            "ratio_before_max": round(float(ratio[before].max()), 2) if before.any() else None,
            "ratio_after_min": round(float(ratio[after].min()), 2) if after.any() else None,
            "height_after_vs_standing": round(float(height[after].min() / standing), 2) if after.any() else None,
            "head_drop_1s": round(max(drops, default=0) / standing, 2),
            "seen_upright_before": bool(stand),
            "track_gaps_s": round(float(np.diff(ts).max()), 1),
            "frames_after": int(after.sum())}


def why(d: dict) -> str:
    if "problem" in d:
        return d["problem"]
    if not d["frames_after"]:
        return "person lost after the fall"
    if d["ratio_after_min"] is not None and d["ratio_after_min"] >= 0.9:
        return "never wide after the fall (along the view axis / sitting up)"
    if d["ratio_before_max"] is not None and d["ratio_before_max"] <= 1.5:
        return "never tall before (fall from sitting / track started late)"
    if d["head_drop_1s"] < 0.45:
        return "head came down slower than the 45 % per second limit"
    if d["clip_left_s"] < 3.5:
        return "clip ends too soon after the fall"
    return "other"


def main() -> None:
    falls = [c for c in caucafall_clips() if c.rule == "fall" and c.positive]
    if any("gmdcsa" in str(c.path).lower() for c in falls):
        raise SystemExit("GMDCSA-24 is the test set of this work")
    real = {r["clip"]: r for r in json.loads((data_dir() / "logs" / "recall_real_clips.json").read_text())}
    rows = []
    for c in falls:
        d = describe(c)
        key = str(c.path.relative_to(data_dir() / "datasets"))
        d["frozen_alert"] = real.get(key, {}).get("alert")
        d["why_missed"] = None if d["frozen_alert"] else why(d)
        rows.append(d)
    out = data_dir() / "logs" / "fall_analysis_dev.json"
    out.write_text(json.dumps(rows, indent=1, default=float))
    print(Counter(r["why_missed"] for r in rows))
    for r in rows:
        print({k: r.get(k) for k in ("clip", "frozen_alert", "ratio_before_max", "ratio_after_min",
                                     "height_after_vs_standing", "head_drop_1s", "clip_left_s", "track_gaps_s", "why_missed")})
    print("->", out)


if __name__ == "__main__":
    main()
