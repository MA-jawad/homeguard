"""ONE run on the held-out fall test set (GMDCSA-24), after the choice was frozen on dev (commit e44630e).

    uv run python scripts/fall_eval_test.py

Per variant, through the shipped rules (replay): falls alerted (within 1 s before to 3 s after the labelled fall) and
daily-activity clips with any fall alert. Rule v2 was rejected on dev; it is shown for information only.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime

from homeguard.config import data_dir
from homeguard.evaluation import machine_line
from homeguard.recall_real import cache_clip, gmdcsa_clips, pipe_factory, score_clip

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from fall_rule_grid import run as rule_v2_run  # noqa: E402

GRU = data_dir() / "weights" / "actions" / "fall_gru.pt"


def main() -> None:
    clips = [c for c in gmdcsa_clips() if c.rule == "fall"]
    out = {"date": datetime.now().isoformat(timespec="seconds"), "machine": machine_line(), "set": "GMDCSA-24 (test)"}
    for name, args in (("frozen rule", {}), ("shipped: rule OR fall GRU", {"fall_weights": GRU})):
        rows = [score_clip(c, *cache_clip(c, pipe_factory), monitor_args=args) for c in clips]
        falls = [r for r in rows if r["positive"]]
        adl = [r for r in rows if not r["positive"]]
        out[name] = {"falls": f"{sum(r['alert'] for r in falls)}/{len(falls)}",
                     "adl_false": f"{sum(r['any_alert'] for r in adl)}/{len(adl)}",
                     "false_on": [r["activity"] for r in adl if r["any_alert"]]}
    found, n, false, adl = rule_v2_run(clips, 0.3, 1.0)
    out["rule v2 (rejected on dev)"] = {"falls": f"{found}/{n}", "adl_false": f"{false}/{adl}"}
    path = data_dir() / "logs" / f"fall_eval_test_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), "\n->", path)


if __name__ == "__main__":
    main()
