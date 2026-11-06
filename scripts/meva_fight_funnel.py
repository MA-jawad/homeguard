"""How many fight detections survive each filter? Raw score >= 0.7, then persistence, then a closeness check.

    uv run python scripts/meva_fight_funnel.py dev_seen dev_labelled
    uv run python scripts/meva_fight_funnel.py test_unseen test_seen_cameras --only 2 1.0   # the frozen setting

Records every fight observation once per clip (track pair, score, distance in body heights), then runs them
through the same Trigger the rule uses for each setting. Nobody fights in MEVA's activity list.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from homeguard.config import CONFIG_DIR, data_dir, load_yaml
from homeguard.events.trigger import Edge, Trigger
from homeguard.replay import load_cache
from homeguard.vision.actions import ActionMonitor, Person, closest_pair


def observations(stem: str) -> tuple[list, float]:
    """Per action sample: (t, {pair: distance}) for pairs scoring >= 0.7."""
    cache = load_cache(data_dir() / "cache" / "meva" / f"{stem}.pkl.gz")
    monitor = ActionMonitor(data_dir() / "weights" / "actions" / "fight_gru_hardneg.pt", fight_max_pair_distance=None)
    out = []
    for f in cache.frames:
        if f.people is None:
            continue
        people = [Person(t, b, k) for t, b, k in f.people]
        fights = [a for a in monitor.update("c", 1000.0 + f.t, people) if a.kind == "fight"]
        pairs = {a.track_ids: closest_pair(people)[2] for a in fights}
        out.append((f.t, pairs))
    return out, cache.seconds


def count(samples: list, debounce: float, max_dist: float | None, grace: float = 0.5, cooldown: float = 300.0) -> int:
    triggers: dict[tuple, Trigger] = {}
    n = 0
    for t, pairs in samples:
        active = {k for k, d in pairs.items() if max_dist is None or d <= max_dist}
        for key in active | set(triggers):
            trig = triggers.setdefault(key, Trigger(debounce_s=debounce, grace_s=grace, cooldown_s=cooldown))
            n += trig.update(key in active, t) == Edge.FIRED
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("splits", nargs="+")
    parser.add_argument("--only", nargs=2, type=float, metavar=("PERSIST_S", "MAX_DIST"))
    args = parser.parse_args()
    splits = load_yaml(CONFIG_DIR / "eval" / "meva_splits.yaml")
    for split in args.splits:
        per_clip = [observations(c["stem"]) for c in splits[split]]
        hours = sum(s for _, s in per_clip) / 3600
        raw = sum(len(p) for samples, _ in per_clip for _, p in samples)
        print(f"== {split}: {hours:.2f} h; raw samples scoring >= 0.7: {raw} ({raw / hours:.0f} per hour)")
        settings = [(args.only[0], args.only[1])] if args.only else [(d, m) for d in (0.0, 2.0, 3.0, 4.0, 5.0) for m in (None, 2.0, 1.5, 1.0, 0.75)]
        settings = [(0.0, None), (2.0, None)] + [s for s in settings if s not in ((2.0, None), (0.0, None))]
        for debounce, dist in settings:
            n = sum(count(samples, debounce, dist) for samples, _ in per_clip)
            print(f"   persist {debounce:3.0f} s, pair within {str(dist):5s} body heights: {n:4d} reviews, {n / hours:6.2f} per hour")


if __name__ == "__main__":
    main()
