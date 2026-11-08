"""Fall RULE v2 on DEV only (CAUCAFall): head-drop limit x the rule's grace period. Refuses GMDCSA-24 (test).

    uv run python scripts/fall_rule_grid.py

Chosen: the highest dev recall with no false alarm on the 50 dev daily-activity clips; ties -> the stricter setting.
"""

from __future__ import annotations

import itertools
import json
import tempfile
from pathlib import Path

import yaml

from homeguard.config import data_dir
from homeguard.evaluation import DAY_START
from homeguard.events.rules import RuleEngine
from homeguard.recall_real import cache_clip, caucafall_clips, pipe_factory
from homeguard.recall_scenarios import RULES, ZONES
from homeguard.replay import load_cache, replay
from homeguard.vision.actions import ActionMonitor


def run(clips, head_drop: float, grace: float) -> tuple[int, int, int, int]:
    rules = yaml.safe_load(RULES.read_text())
    for r in rules["rules"]:
        if r["id"] == "fall":
            r["grace_s"] = grace
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(rules, f)
    found = falls = false = adl = 0
    for c in clips:
        cache_path, seats = cache_clip(c, pipe_factory)
        fired = [x for x in replay(load_cache(cache_path), "replay", RuleEngine.from_config(Path(f.name), ZONES),
                                   ActionMonitor(None, fall_head_drop=head_drop), DAY_START,
                                   json.loads(seats.read_text())) if x.rule_id == "fall"]
        if c.positive:
            falls += 1
            found += bool(fired)
        else:
            adl += 1
            false += bool(fired)
    return found, falls, false, adl


def main() -> None:
    clips = [c for c in caucafall_clips() if c.rule == "fall"]
    rows = []
    for drop, grace in itertools.product((0.45, 0.4, 0.35, 0.3, 0.25), (0.0, 1.0, 2.0)):
        found, falls, false, adl = run(clips, drop, grace)
        rows.append({"head_drop": drop, "grace_s": grace, "falls": f"{found}/{falls}", "adl_false": f"{false}/{adl}",
                     "recall": found / falls, "false": false})
        print(rows[-1])
    ok = [r for r in rows if r["false"] == 0]
    best = max(ok, key=lambda r: (r["recall"], r["head_drop"], -r["grace_s"]))
    print("chosen", best)
    (data_dir() / "logs" / "fall_rule_grid_dev.json").write_text(json.dumps({"rows": rows, "chosen": best}, indent=1))


if __name__ == "__main__":
    main()
