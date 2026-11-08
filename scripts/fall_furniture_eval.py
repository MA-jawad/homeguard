"""Does excluding beds and sofas from the fall rule lose real falls? furniture: off vs auto, same clips, same models.

    uv run python scripts/fall_furniture_eval.py dev     # CAUCAFall (dev)
    uv run python scripts/fall_furniture_eval.py test    # GMDCSA-24 (held out): run ONCE, settings fixed beforehand

Settings fixed in docs/decisions.md ("Furniture zones for the fall rule") before this script first ran: COCO bed +
couch from the seat scan of the clip's first frame, body point = hips, inside the box with no margin.
Per variant (frozen rule; shipped rule OR fall GRU): falls alerted, daily-activity clips with a fall alert, and
how many clips have any bed or couch found at all. On dev the GRU was trained on these clips: its dev numbers are
training-set numbers; only the off-vs-auto DIFFERENCE is the measurement there.
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import yaml

from homeguard.config import data_dir
from homeguard.evaluation import machine_line
from homeguard.recall_real import RULES, cache_clip, caucafall_clips, gmdcsa_clips, pipe_factory, score_clip

GRU = data_dir() / "weights" / "actions" / "fall_gru.pt"


def rules_with(furniture: str) -> Path:
    data = yaml.safe_load(RULES.read_text())
    for r in data["rules"]:
        if r["id"] == "fall":
            r["furniture"] = furniture
    path = Path(tempfile.mkstemp(suffix=".yaml")[1])
    path.write_text(yaml.safe_dump(data))
    return path


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "dev"
    clips = [c for c in (caucafall_clips() if which == "dev" else gmdcsa_clips()) if c.rule == "fall"]
    cached = [(c, *cache_clip(c, pipe_factory)) for c in clips]
    with_furniture = sum(bool(json.loads(Path(str(s).replace(".seats.json", ".furniture.json")).read_text()))
                         for _, _, s in cached)
    out = {"date": datetime.now().isoformat(timespec="seconds"), "machine": machine_line(),
           "set": "CAUCAFall (dev)" if which == "dev" else "GMDCSA-24 (held-out test)",
           "clips": len(clips), "clips_with_bed_or_couch": with_furniture}
    for furniture in ("off", "auto"):
        rules = rules_with(furniture)
        for name, args in (("frozen rule", {}), ("rule OR fall GRU", {"fall_weights": GRU})):
            rows = [score_clip(c, cp, sp, monitor_args=args, rules_path=rules) for c, cp, sp in cached]
            falls = [r for r in rows if r["positive"]]
            adl = [r for r in rows if not r["positive"]]
            out[f"{name}, furniture {furniture}"] = {
                "falls": f"{sum(r['alert'] for r in falls)}/{len(falls)}",
                "adl_false": f"{sum(r['any_alert'] for r in adl)}/{len(adl)}",
                "false_on": sorted({r["activity"] for r in adl if r["any_alert"]}),
                "alerted": sorted(r["clip"] for r in falls if r["alert"])}
        rules.unlink()
    for name in ("frozen rule", "rule OR fall GRU"):
        off, auto = (set(out[f"{name}, furniture {m}"]["alerted"]) for m in ("off", "auto"))
        out[f"{name}: falls lost by furniture auto"] = sorted(off - auto)
    path = data_dir() / "logs" / f"fall_furniture_{which}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}
                     | {k: {kk: vv for kk, vv in v.items() if kk != "alerted"} for k, v in out.items()
                        if isinstance(v, dict)}, indent=1), "\n->", path)


if __name__ == "__main__":
    main()
