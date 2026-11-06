"""Labelled postures from MEVA's own annotations: sitting, bending, standing, per track.

    uv run python scripts/meva_posture_set.py dev_seen dev_labelled -o ~/hg-data/cache/posture_dev.pkl

MEVA has NO crouch label. What it has, used here:
- sit:   the seconds after person_sits_down and before person_stands_up (the person is on a seat);
- bend:  person_picks_up_object / person_puts_down_object, around the moment the box is lowest. The nearest
         thing to crouching: brief, and many are a waist bend, not a squat;
- stand: person_opens_facility_door (someone upright at a door, the case the rule must not fire on).
The annotator's box is matched to our track by overlap, so a sample is exactly what the rules would see.
"""

from __future__ import annotations

import argparse
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import supervision as sv

from homeguard.config import CONFIG_DIR, data_dir, load_yaml
from homeguard.replay import load_cache

FPS = 30.0
ACT = re.compile(r"act2'?:\s*\{\s*'?([a-z_]+)")
ACTOR = re.compile(r"id1'?:\s*(\d+)")
SPAN = re.compile(r"tsr0'?:\s*\[(\d+),\s*(\d+)\]")
GEOM = re.compile(r"g0'?:\s*'?(\d+) (\d+) (\d+) (\d+).*?id1'?:\s*(\d+).*?ts0'?:\s*(\d+)")
WANTED = {"person_sits_down", "person_stands_up", "person_picks_up_object", "person_puts_down_object",
          "person_opens_facility_door"}


def read_annotations(stem: str, root: Path) -> tuple[list[tuple], dict[int, dict[int, np.ndarray]]]:
    files = list(root.rglob(f"{stem}.activities.yml"))
    if not files:
        return [], {}
    acts = []
    for line in files[0].read_text().splitlines():
        m = ACT.search(line)
        if m and m.group(1) in WANTED:
            actor, span = ACTOR.search(line), SPAN.search(line)
            if actor and span:
                acts.append((m.group(1), int(actor.group(1)), int(span.group(1)), int(span.group(2))))
    boxes: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    actors = {a[1] for a in acts}
    for line in files[0].with_name(f"{stem}.geom.yml").read_text().splitlines():
        m = GEOM.search(line)
        if m and int(m.group(5)) in actors:
            boxes[int(m.group(5))][int(m.group(6))] = np.array(m.groups()[:4], float)
    return acts, boxes


def match_track(cache, box: np.ndarray, frame: float, tolerance: float = 0.5, min_iou: float = 0.4) -> int | None:
    """Our person track that best overlaps an annotator's box near a frame number."""
    best, best_iou = None, min_iou
    for f in cache.frames:
        if abs(f.t * FPS - frame) > tolerance * FPS:
            continue
        for tid, name, b in f.tracks:
            if name == "person":
                iou = sv.box_iou_batch(np.array([b]), box[None])[0, 0]
                if iou > best_iou:
                    best, best_iou = tid, iou
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("splits", nargs="+")
    parser.add_argument("-o", "--out", type=Path, required=True)
    args = parser.parse_args()
    root = data_dir() / "datasets" / "meva_annotations" / "repo" / "annotation"
    splits = load_yaml(CONFIG_DIR / "eval" / "meva_splits.yaml")
    samples, unmatched = [], Counter()
    for split in args.splits:
        for c in splits[split]:
            cached = data_dir() / "cache" / "meva" / f"{c['stem']}.pkl.gz"
            acts, boxes = read_annotations(c["stem"], root)
            if not acts or not cached.exists():
                continue
            cache = load_cache(cached)
            # All skeleton samples of each track, for features that need its history.
            seq: dict[int, list] = defaultdict(list)
            for f in cache.frames:
                for tid, box, kps in f.people or []:
                    seq[tid].append((f.t, box, kps))
            for name, actor, a, b in acts:
                geo = boxes.get(actor)
                if not geo:
                    continue
                frames = sorted(geo)
                if name == "person_sits_down":
                    label, ref, at = "sit", geo[frames[-1]], (b / FPS + 1, b / FPS + 4)
                elif name == "person_stands_up":
                    label, ref, at = "sit", geo[frames[0]], (a / FPS - 4, a / FPS - 1)
                elif name == "person_opens_facility_door":
                    label, ref, at = "stand", geo[frames[len(frames) // 2]], (a / FPS, b / FPS)
                else:  # the lowest box of the activity = the moment of bending furthest down
                    low = min(frames, key=lambda k: geo[k][3] - geo[k][1])
                    label, ref, at = "bend", geo[low], (low / FPS - 0.3, low / FPS + 0.3)
                tid = match_track(cache, ref, sum(at) / 2 * FPS)
                if tid is None or not any(at[0] <= t <= at[1] for t, _, _ in seq.get(tid, [])):
                    unmatched[label] += 1
                    continue
                samples.append({"label": label, "activity": name, "clip": c["stem"], "split": split, "track": tid,
                                "window": at, "seq": seq[tid]})
    args.out.expanduser().parent.mkdir(parents=True, exist_ok=True)
    args.out.expanduser().write_bytes(pickle.dumps(samples))
    print("samples", Counter(s["label"] for s in samples), "unmatched", dict(unmatched),
          "cameras", Counter(s["clip"].split(".")[-1] for s in samples))


if __name__ == "__main__":
    main()
