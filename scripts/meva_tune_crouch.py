"""Grid over the crouch thresholds on MEVA DEV clips only: door-zone alerts vs the hand-confirmed crouches.

    uv run python scripts/meva_tune_crouch.py

Counts what the rule would fire (5 s continuously low, foot in a porch zone, one alert per track), which is
much faster than replaying every rule. The chosen values go into actions.CrouchLimits and are then checked
with a full replay. Refuses to touch test splits.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from homeguard.config import CONFIG_DIR, data_dir, load_yaml
from homeguard.events.geometry import point_in_polygon
from homeguard.replay import load_cache
from homeguard.vision.actions import CrouchLimits, Person, crouching, upright

DEV = ("dev_seen", "dev_labelled")
LABELS = CONFIG_DIR / "eval" / "meva_crouch_labels.yaml"


def tracks_of(stem: str):
    """Per track: (t, person, last upright box, foot in porch, seats known so far)."""
    cache = load_cache(data_dir() / "cache" / "meva" / f"{stem}.pkl.gz")
    zones = load_yaml(CONFIG_DIR / "eval" / "meva_zones.yaml")["cameras"].get(stem.split(".")[-1], {}).get("zones", {})
    seat_rows = json.loads((data_dir() / "cache" / "meva" / f"{stem}.seats.json").read_text())
    stand, out = {}, {}
    for f in cache.frames:
        seats = [np.array(r[1:]) for r in seat_rows if r[0] <= f.t]
        for tid, box, kps in f.people or []:
            p = Person(tid, box, kps)
            if upright(p):
                stand[tid] = np.asarray(box, np.float32)
            foot = ((box[0] + box[2]) / 2 / cache.width, box[3] / cache.height)
            at_door = "porch" in zones and point_in_polygon(foot, zones["porch"])
            out.setdefault(tid, []).append((f.t, p, stand.get(tid), at_door, seats))
    return out


def alerts(tracks, limits: CrouchLimits, use_seats: bool, debounce_s: float = 5.0) -> int:
    n = 0
    for seq in tracks.values():
        since = None
        for t, p, st, door, seats in seq:
            if door and crouching(p, st, limits, seats if use_seats else None):
                since = t if since is None else since
                if t - since >= debounce_s:
                    n += 1
                    break
            else:
                since = None
    return n


def main() -> None:
    splits = load_yaml(CONFIG_DIR / "eval" / "meva_splits.yaml")
    stems = [c["stem"] for k in DEV for c in splits[k]]
    all_tracks = {s: tracks_of(s) for s in stems}
    positives = [lab for lab in load_yaml(LABELS)["crouches"] if lab["split"] == "dev"]
    hours = sum(max(x[0] for q in tr.values() for x in q) for tr in all_tracks.values() if tr) / 3600
    print(f"dev {len(stems)} clips, {hours:.2f} h, {len(positives)} hand-confirmed crouches")
    rows = []
    for ratio, drift, hoa, knee, seats in itertools.product((0.6, 0.7, 0.8), (0.1, 0.15, 0.25, 9.0), (0.9, 1.1, 1.4, 9.0),
                                                            (100, 115, 130, 180), (True, False)):
        lim = CrouchLimits(ratio, drift, hoa, knee)
        n = sum(alerts(t, lim, seats) for t in all_tracks.values())
        hit = 0
        for lab in positives:
            seq = all_tracks[lab["clip"]].get(lab["track"], [])
            hit += any(lab["start"] <= t <= lab["end"] and crouching(p, st, lim, s if seats else None) for t, p, st, _, s in seq)
        rows.append((n, -hit, ratio, drift, hoa, knee, seats))
    rows.sort(key=lambda r: (r[1], r[0]))
    print("alerts  crouches_found  ratio drift hip/ankle knee seats")
    for n, h, *rest in rows[:12]:
        print(f"{n:6d}  {-h:6d}          {rest}")
    print("no seat map, best:", min((r for r in rows if not r[6]), key=lambda r: (r[1], r[0])))
    # Among settings that find the crouches, the LOOSEST with the fewest alerts: tight limits cost recall silently.
    print("with seat map, alerts per setting (hip/ankle 1.1, knee 115):")
    for r in rows:
        if r[6] and r[4] == 1.1 and r[5] == 115:
            print(f"   ratio {r[2]} drift {r[3]}: {r[0]} alerts, {-r[1]} crouches")
    print("with seat map, ratio 0.7, drift 0.15:")
    for r in rows:
        if r[6] and r[2] == 0.7 and r[3] == 0.15:
            print(f"   hip/ankle {r[4]} knee {r[5]}: {r[0]} alerts")


if __name__ == "__main__":
    main()
