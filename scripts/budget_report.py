"""False alarm budget from a finished long-footage run: notifications per hour by route, per rule, per day and camera.

    uv run python scripts/budget_report.py ~/hg-data/logs/eval_long_footage_<stamp>.json

Routes follow events/policy.py: high -> instant (phone now), low -> daily digest, review -> dashboard only.
Lists every instant alert (clip, camera, time) so each one can be checked by eye.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from homeguard.events.policy import DASHBOARD, DIGEST, INSTANT, route


def report(result: dict) -> dict:
    hours = result["hours"]
    fired = result["fired"]
    routes = Counter(route(f["severity"]) for f in fired)
    per_rule: dict[str, Counter] = defaultdict(Counter)
    for f in fired:
        per_rule[f["rule_id"]][route(f["severity"])] += 1
    per_day: dict[str, Counter] = defaultdict(Counter)
    seconds_per_day: Counter = Counter()
    for c in result["per_clip"]:
        seconds_per_day[c["clip"][:10]] += c["seconds"]
    for f in fired:
        per_day[f["clip"][:10]][route(f["severity"])] += 1
    return {
        "hours": hours, "clips": result["clips"],
        "notifications_per_hour_if_all_sent": round(len(fired) / hours, 2),
        "instant_per_hour": round(routes[INSTANT] / hours, 2), "digest_per_hour": round(routes[DIGEST] / hours, 2),
        "review_per_hour": round(routes[DASHBOARD] / hours, 2),
        "per_rule": {r: dict(c) for r, c in sorted(per_rule.items())},
        "per_day": {d: {"hours": round(seconds_per_day[d] / 3600, 2), **{k: round(v / seconds_per_day[d] * 3600, 2)
                                                                       for k, v in c.items()}}
                    for d, c in sorted(per_day.items())},
        "per_split": per_split(result),
        "instant_alerts": [{"clip": f["clip"], "rule": f["rule_id"], "t": f["t"]} for f in fired if route(f["severity"]) == INSTANT],
        "review_items": [{"clip": f["clip"], "rule": f["rule_id"], "t": f["t"]} for f in fired if route(f["severity"]) == DASHBOARD],
    }


def per_split(result: dict) -> dict:
    """Routes per hour for each split of the run (runs before 2026-11-15 had one split and no split field)."""
    split_of = {c["clip"]: c.get("split", "all") for c in result["per_clip"]}
    seconds: Counter = Counter()
    for c in result["per_clip"]:
        seconds[split_of[c["clip"]]] += c["seconds"]
    counts: dict[str, Counter] = defaultdict(Counter)
    for f in result["fired"]:
        counts[split_of[f["clip"]]][route(f["severity"])] += 1
    return {s: {"hours": round(seconds[s] / 3600, 2), **{r: counts[s][r] for r in (INSTANT, DIGEST, DASHBOARD)}}
            for s in seconds}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(json.loads(args.result.expanduser().read_text())), indent=1))


if __name__ == "__main__":
    main()
