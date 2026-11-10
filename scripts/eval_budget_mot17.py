"""False alarm budget on the other normal footage: all MOT17 train sequences + the COCO loop, daytime.

    uv run python scripts/eval_budget_mot17.py

The full pipeline with the shipped rules on every camera (configs/eval/meva_rules.yaml). These cameras have no
porch or driveway zones, except the COCO loop, so mostly the camera-wide rules can fire. 4.6 minutes only.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from eval_fight_policy import CAM, MOT, frames  # noqa: E402

from homeguard import eval_models
from homeguard.config import CONFIG_DIR, REPO_ROOT, data_dir, load_yaml  # noqa: E402
from homeguard.evaluation import Fired, per_rule_table, rule_kinds  # noqa: E402
from homeguard.events.policy import DASHBOARD, DIGEST, INSTANT, route  # noqa: E402
from homeguard.events.rules import RuleEngine  # noqa: E402
from homeguard.logging_setup import setup_logging  # noqa: E402
from homeguard.pipeline import Pipeline, load_pipeline_config  # noqa: E402


def main() -> None:
    setup_logging(level="ERROR")
    tmp = data_dir() / "tmp" / "budget"
    tmp.mkdir(parents=True, exist_ok=True)
    zones = load_yaml(REPO_ROOT / "configs" / "eval" / "mot17_zones.yaml")
    zones["cameras"].update(load_yaml(CONFIG_DIR / "zones.yaml")["cameras"])
    (tmp / "zones.yaml").write_text(yaml.safe_dump(zones))
    rules = REPO_ROOT / "configs" / "eval" / "meva_rules.yaml"
    sources = [(CAM.get(p.name, p.name.lower()), p) for p in sorted(MOT.iterdir())]
    sources.append(("replay", data_dir() / "videos" / "coco_loop.mp4"))
    fired, seconds = [], 0.0
    for cam, source in sources:
        cfg = load_pipeline_config(cameras=[cam], snapshots=False, event_dir=str(tmp / "events"))
        engine = RuleEngine.from_config(rules, tmp / "zones.yaml")
        pipe = Pipeline(cfg, engine=engine, with_face=False, with_reid=False, with_actions=True, zones_path=tmp / "zones.yaml",
                        **eval_models.pipeline_kwargs())
        kinds, t = rule_kinds(engine), 0.0
        for t, frame in frames(source):
            for r in pipe.process(cam, frame, datetime(2026, 11, 6, 12, 0) + timedelta(seconds=t))[0]:
                if r.edge == "fired":
                    fired.append(Fired(cam, r.rule_id, kinds.get(r.rule_id), r.severity, t))
        seconds += t
    ids = [r.id for r in engine.rules if r.when != "night"]
    per = {k: round(sum(route(f.severity) == k for f in fired) / seconds * 3600, 1) for k in (INSTANT, DIGEST, DASHBOARD)}
    result = {"date": datetime.now().isoformat(timespec="seconds"), "seconds": round(seconds, 1), "per_hour": per,
              "high_events": [(f.clip, f.rule_id, round(f.t, 1)) for f in fired if f.severity == "high"],
              "per_rule": per_rule_table(fired, seconds, ids)}
    print(json.dumps({k: v for k, v in result.items() if k != "per_rule"}))
    for r in result["per_rule"]:
        if r["alerts_high"] or r["alerts_low"] or r["review"]:
            print(r)
    (data_dir() / "logs" / f"eval_budget_mot17_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
