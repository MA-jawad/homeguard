"""Alerts and review items per hour, per rule, over long PUBLIC footage of normal activity (MEVA).

    uv run python training/download_meva.py
    uv run python scripts/eval_long_footage.py                       # ~/hg-data/datasets/meva, 10 fps

The full pipeline (detector -> tracker -> re-link -> pose actions -> rules, as the live system runs it
at ~10 fps per camera) over every clip, with the SHIPPED alert rules (configs/rules.yaml) applied to
each MEVA camera through configs/eval/meva_rules.yaml + meva_zones.yaml (a driveway and a porch zone
drawn per camera on its first frame, before any pipeline result was seen). Recognition is off: none of
the people are "family", so every person is a stranger, the hardest case for false alarms.

Each clip starts at the wall-clock time in its file name (MEVA was recorded in daytime), so the
night-only rules are not active; this measures the daytime rules. MEVA's actors perform its 37
scripted activity types (arXiv 2012.00914, Fig. 2: talking, carrying, loading cars, riding bicycles,
embracing, ...). None is a fight, climb, fall or vandalism. Crouching is NOT excluded (people pick
things up), and two types are "threat" activities (person_steals_object, person_abandons_package), so
an alert is only called false after looking at it: every suspicious-activity alert is listed for
checking by hand. Zone alerts (a stranger in the "driveway") are what those rules are meant to do,
so they are reported apart.
Results: printed, ~/hg-data/logs/eval_long_footage_<stamp>.json, and the "Long normal footage" section
of docs/metrics.md (with --metrics). --from-json rebuilds the tables from a finished run without
processing the video again. This job is not resumable: a stopped run starts again from the first clip.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path

from homeguard.config import CONFIG_DIR, REPO_ROOT, data_dir, load_yaml
from homeguard.evaluation import RULE_TO_EVENT, Fired, machine_line, markdown_table, per_rule_table, run_video, write_metrics_section

NAME = re.compile(r"(\d{4}-\d{2}-\d{2})\.(\d{2})-(\d{2})-(\d{2})\..*?\.(\w+)\.(G\d+)\.")


def clip_info(path: Path) -> tuple[str, datetime, str]:
    """MEVA file name -> (camera id, start time, site). e.g. 2018-03-07.11-00-00.11-05-00.bus.G331.r13.avi"""
    m = NAME.match(path.name)
    if not m:
        raise SystemExit(f"not a MEVA file name: {path.name}")
    day, hh, mm, ss, site, cam = m.groups()
    return cam, datetime.fromisoformat(f"{day}T{hh}:{mm}:{ss}"), site


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=data_dir() / "datasets" / "meva")
    parser.add_argument("--rules", type=Path, default=REPO_ROOT / "configs" / "eval" / "meva_rules.yaml")
    parser.add_argument("--zones", type=Path, default=REPO_ROOT / "configs" / "eval" / "meva_zones.yaml")
    parser.add_argument("--split", default="dev_seen", help="a split of configs/eval/meva_splits.yaml")
    parser.add_argument("--fps", type=float, default=10.0, help="frames per second processed (live: ~10)")
    parser.add_argument("--max-clips", type=int)
    parser.add_argument("--metrics", action="store_true", help="write the results into docs/metrics.md")
    parser.add_argument("--from-json", type=Path, help="rebuild the report from a finished run's JSON")
    args = parser.parse_args()

    from homeguard.events.rules import RuleEngine
    from homeguard.logging_setup import setup_logging
    from homeguard.pipeline import Pipeline, load_pipeline_config
    setup_logging(level="WARNING")

    rules = RuleEngine.from_config(args.rules, args.zones).rules
    if args.from_json:
        result = json.loads(args.from_json.read_text())
        fired = [Fired(**f) for f in result["fired"]]
        out, total_s = args.from_json, result["hours"] * 3600
    else:
        result, fired, total_s, out = run_all(args, rules, Pipeline, RuleEngine, load_pipeline_config)
    active = [r for r in rules if r.when != "night"]  # MEVA is daytime footage
    activity_ids = [r.id for r in active if rule_kinds_of(r) is not None]
    other_ids = [r.id for r in active if rule_kinds_of(r) is None]
    result["suspicious_activity_rules"] = per_rule_table([f for f in fired if f.kind is not None], total_s, activity_ids)
    result["zone_and_camera_rules"] = per_rule_table([f for f in fired if f.kind is None], total_s, other_ids)
    result["not_active_in_this_footage"] = [r.id for r in rules if r.when == "night"]
    print(json.dumps({k: v for k, v in result.items() if k not in ("fired", "per_clip", "zone_line_rules")}, indent=1))
    if not args.from_json:
        out.write_text(json.dumps(result, indent=1))
        print(f"results -> {out}")
    if args.metrics:
        cols = ["rule", "alerts_high", "alerts_low", "review", "alerts_per_hour", "review_per_hour"]
        body = "\n".join([
            f"`{result['command']}`, {result['date']}, {result['machine']}. {result['clips']} MEVA clips, "
            f"{total_s / 3600:.2f} h of footage at {result['fps']:g} fps. Raw: `{out}`.", "",
            "**Suspicious-activity rules** (read with the hand check below):", "",
            markdown_table(result["suspicious_activity_rules"], cols), "",
            "**Zone and camera-health rules** (strangers in the drawn driveway / porch are what zone rules are "
            "for, so these are not false alarms; they show how noisy such a rule is on a busy view):", "",
            markdown_table(result["zone_and_camera_rules"], cols), "",
            f"Not active in daytime footage: {', '.join(result['not_active_in_this_footage'])}."])
        write_metrics_section(REPO_ROOT / "docs" / "metrics.md", "long_footage",
                              "Long normal footage: alerts and review items per hour (MEVA)", body)
    return 0


def rule_kinds_of(rule) -> str | None:
    return RULE_TO_EVENT.get((rule.type, rule.action))


def run_all(args, rules, Pipeline, RuleEngine, load_pipeline_config) -> tuple[dict, list[Fired], float, Path]:
    wanted = load_yaml(CONFIG_DIR / "eval" / "meva_splits.yaml")[args.split]
    clips = [args.folder / Path(c["key"]).name for c in wanted][: args.max_clips]
    if not all(c.exists() for c in clips):
        raise SystemExit(f"clips of {args.split} missing in {args.folder}; run training/download_meva.py --splits")
    fired: list[Fired] = []
    per_clip, total_s = [], 0.0
    started = time.monotonic()
    for clip in clips:
        cam, start, site = clip_info(clip)
        cfg = load_pipeline_config(cameras=[cam], snapshots=False, event_dir=str(data_dir() / "tmp" / "eval_long"))
        # A fresh pipeline per clip: MEVA clips of one camera are not continuous in our selection.
        pipe = Pipeline(cfg, engine=RuleEngine.from_config(args.rules, args.zones), with_face=False,
                        with_reid=False, with_actions=True, zones_path=args.zones)
        t0 = time.monotonic()
        events, seconds = run_video(pipe, cam, clip, start, args.fps)
        fired += events
        total_s += seconds
        per_clip.append({"clip": clip.name, "camera": cam, "site": site, "seconds": round(seconds, 1),
                         "events": len(events), "wall_s": round(time.monotonic() - t0, 1)})
        print(per_clip[-1], sorted({f.rule_id for f in events}))
    result = {"date": datetime.now().isoformat(timespec="seconds"), "machine": machine_line(),
              "command": "uv run python scripts/eval_long_footage.py " + shlex.join(sys.argv[1:]),
              "clips": len(clips), "hours": round(total_s / 3600, 3), "fps": args.fps,
              "wall_minutes": round((time.monotonic() - started) / 60, 1), "per_clip": per_clip,
              "fired": [f.__dict__ for f in fired]}
    return result, fired, total_s, data_dir() / "logs" / f"eval_long_footage_{datetime.now():%Y%m%d_%H%M%S}.json"


if __name__ == "__main__":
    raise SystemExit(main())
