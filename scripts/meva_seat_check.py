"""How good is the seat map? MEVA DEV sitting samples: is a seat under the hips, and would the crouch rule call it a crouch?

    uv run python scripts/meva_seat_check.py ~/hg-data/cache/posture_dev.pkl [--seats-suffix .seats.json]

A sitting person with no seat under them is the seat map's miss: only the seat stops the crouch rule there. Uses the
posture set of scripts/meva_posture_set.py and the seat files of scripts/meva_seats.py. Refuses test samples.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

from homeguard.config import data_dir
from homeguard.vision.actions import Person, crouching, on_seat, upright


def check(samples: list[dict], suffix: str) -> dict:
    out = Counter()
    misses = Counter()
    for s in samples:
        if s["label"] != "sit":
            continue
        rows = json.loads((data_dir() / "cache" / "meva" / f"{s['clip']}{suffix}").read_text())
        stand = None
        for t, box, kps in s["seq"]:
            p = Person(s["track"], box, kps)
            if upright(p):
                stand = np.asarray(box, np.float32)
            if not (s["window"][0] <= t <= s["window"][1]):
                continue
            seats = [np.array(r[1:]) for r in rows if r[0] <= t]
            seated = on_seat(p, seats)
            low = crouching(p, stand)          # without the seat map
            out["frames"] += 1
            out["on_seat"] += seated
            out["low_without_seats"] += low
            out["crouch_with_seats"] += low and not seated
            if low and not seated:
                misses[s["clip"].split(".")[-1]] += 1
    out["missed_seat_by_camera"] = dict(misses)
    return dict(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("posture_set", type=Path)
    parser.add_argument("--seats-suffix", default=".seats.json")
    args = parser.parse_args()
    samples = pickle.loads(args.posture_set.expanduser().read_bytes())
    if any(s["split"].startswith("test") for s in samples):
        raise SystemExit("test samples: the seat map is tuned on dev only")
    print(json.dumps(check(samples, args.seats_suffix), indent=1))


if __name__ == "__main__":
    main()
