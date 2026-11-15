"""Replay alert rules over cached MEVA clips (homeguard/replay.py): results per rule and per route.

    uv run python scripts/meva_rules_eval.py dev_seen                       # current rules
    uv run python scripts/meva_rules_eval.py dev_seen --rules configs/eval/meva_rules_before.yaml --monitor crouch_mode=simple

The split name is printed with every result, because a number means little without it. Each clip gets a
fresh rule engine and action monitor and starts at the wall-clock time in its file name.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

from homeguard import eval_models
from homeguard.config import CONFIG_DIR, REPO_ROOT, data_dir, load_yaml
from homeguard.evaluation import Fired, per_rule_table
from homeguard.events.policy import DASHBOARD, DIGEST, INSTANT, route
from homeguard.events.rules import RuleEngine
from homeguard.logging_setup import setup_logging
from homeguard.replay import load_cache, replay
from homeguard.vision.actions import ActionMonitor

NAME = re.compile(r"(\d{4}-\d{2}-\d{2})\.(\d{2})-(\d{2})-(\d{2})\.")


def clip_start(stem: str) -> datetime:
    day, hh, mm, ss = NAME.match(stem).groups()
    return datetime.fromisoformat(f"{day}T{hh}:{mm}:{ss}")


def run_split(split: str, rules: Path, zones: Path, monitor_args: dict, use_seats: bool = True,
              use_motion: bool = True) -> tuple[list[Fired], float, int, list[str]]:
    clips = load_yaml(CONFIG_DIR / "eval" / "meva_splits.yaml")[split]
    weights = data_dir() / "weights" / "actions" / "fight_gru_hardneg.pt"
    fired, seconds = [], 0.0
    for c in clips:
        cache = load_cache(eval_models.cache_dir("meva") / f"{c['stem']}.pkl.gz")
        engine = RuleEngine.from_config(rules, zones)
        seat_file = eval_models.cache_dir("meva") / f"{c['stem']}.seats.json"
        seats = json.loads(seat_file.read_text()) if use_seats and seat_file.exists() else None
        # Camera-motion veto: the moving times of this clip (scripts/meva_motion.py); no file = no veto, as before.
        motion_file = data_dir() / "cache" / "meva" / f"{c['stem']}.motion.json"
        moving = json.loads(motion_file.read_text()) if use_motion and motion_file.exists() else None
        fired += replay(cache, c["stem"].split(".")[-1], engine, ActionMonitor(weights, **monitor_args), clip_start(c["stem"]),
                        seats, moving=moving)
        seconds += cache.seconds
    return fired, seconds, len(clips), [r.id for r in engine.rules if r.when != "night"]


def routes_per_hour(fired: list[Fired], seconds: float) -> dict:
    counts = Counter(route(f.severity) for f in fired)
    return {"instant_per_hour": round(counts[INSTANT] / seconds * 3600, 2), "digest_per_hour": round(counts[DIGEST] / seconds * 3600, 2),
            "review_per_hour": round(counts[DASHBOARD] / seconds * 3600, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("splits", nargs="+")
    parser.add_argument("--rules", type=Path, default=REPO_ROOT / "configs" / "eval" / "meva_rules.yaml")
    parser.add_argument("--zones", type=Path, default=REPO_ROOT / "configs" / "eval" / "meva_zones.yaml")
    parser.add_argument("--monitor", nargs="*", default=[], help="ActionMonitor settings, e.g. crouch_mode=simple")
    parser.add_argument("--json", type=Path, help="also write the result here")
    parser.add_argument("--no-motion-veto", action="store_true", help="ignore the clips' camera-motion files")
    args = parser.parse_args()
    setup_logging(level="ERROR")
    monitor_args = {k: yaml.safe_load(v) for k, v in (m.split("=", 1) for m in args.monitor)}
    out = {}
    for split in args.splits:
        fired, seconds, n, ids = run_split(split, args.rules, args.zones, monitor_args, use_motion=not args.no_motion_veto)
        table = per_rule_table(fired, seconds, ids)
        out[split] = {"clips": n, "hours": round(seconds / 3600, 3), "rules_file": args.rules.name, **routes_per_hour(fired, seconds),
                      "motion_veto": not args.no_motion_veto, "per_rule": table, "fired": [f.__dict__ for f in fired]}
        print(f"== {split}: {n} clips, {seconds / 3600:.2f} h, rules {args.rules.name}, monitor {monitor_args}")
        print("  ", {k: out[split][k] for k in ("instant_per_hour", "digest_per_hour", "review_per_hour")})
        for r in table:
            if r["alerts_high"] or r["alerts_low"] or r["review"]:
                print(f"   {r['rule']:28s} high {r['alerts_high']:3d}  low {r['alerts_low']:3d}  review {r['review']:3d}")
    # Always kept (the fired list is what the hand check of instant alerts reads), tagged with the model set.
    path = args.json or data_dir() / "logs" / f"meva_rules_{eval_models.name()}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps({"date": datetime.now().isoformat(timespec="seconds"), "models": eval_models.name(),
                                **out}, indent=1))
    print("result ->", path)


if __name__ == "__main__":
    main()
