"""One command: precision / recall per rule on your labelled clips, false alarms per hour on look-alikes.

    uv run python scripts/eval_events.py ~/hg-data/staged/                  # uses <folder>/labels.csv
    uv run python scripts/eval_events.py ~/hg-data/staged/ --camera gate --zones configs/zones.yaml

1. Label the clips first (scripts/label_events.py; recording advice in docs/recording_guide.md).
   labels.csv columns: clip, event_type, start_s, end_s, light (day/night), notes. Event types:
   climb, crouch, run, fall, fight, bike_theft, vandalism, and "normal" for look-alike clips.
2. This script checks the labels (missing clips, unknown types, day+night on one clip) and stops
   with a clear message if something is wrong.
3. Every clip goes through the real pipeline offline (detector -> tracker -> pose actions -> rules),
   as camera --camera (its zones and rules apply), from noon for "day" clips and 23:00 for "night"
   clips (so night-only rules apply). Recognition is off: staged actors are not enrolled.
4. Output, printed and written into docs/metrics.md (section "Your clips", replaced on every run,
   with the machine, command and date):
   - per rule and light: correct / missed / false, precision, recall (a rule is matched against
     labels of the event type it detects; a rule that is not active in that light is marked so);
   - false alarms per hour on the look-alike clips, per suspicious-activity rule (zone / line rules
     are listed apart: a person in a zone may be a correct alert even on a look-alike clip);
   - review items (fight) are counted apart from alerts.
   Use --no-metrics to only print. Raw JSON: ~/hg-data/logs/eval_events_staged_<stamp>.json.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from homeguard.evaluation import (DAY_START, NIGHT_START, Label, Fired, check_labels, machine_line, markdown_table,
                                  match, per_rule_table, read_labels, run_video, write_metrics_section)

__all__ = ["Label", "match", "read_labels"]  # kept importable from here (tests, older notes)


def rule_active(rule, light: str) -> bool:
    return rule.when == "always" or rule.when == light


def evaluate(labels: list[Label], fired: list[Fired], rules, tolerance: float) -> list[dict]:
    """Per rule (that detects a labelled type) and per light: correct / missed / false."""
    by_clip: dict[str, list[Label]] = defaultdict(list)
    for lab in labels:
        by_clip[lab.clip].append(lab)
    rows = []
    for rule in rules:
        kind = next((f.kind for f in fired if f.rule_id == rule.id), None) or _kind_of(rule)
        if kind is None:
            continue
        for light in sorted({lab.light for lab in labels}):
            c = {"correct": 0, "missed": 0, "false": 0}
            for clip, clip_labels in by_clip.items():
                if clip_labels[0].light != light:
                    continue
                events = [(f.clip, kind, f.t) for f in fired if f.clip == clip and f.rule_id == rule.id]
                relevant = [lab for lab in clip_labels if lab.event_type in (kind, "normal")]
                for k, v in match(relevant, events, tolerance).get(kind, {}).items():
                    c[k] += v
            if not rule_active(rule, light):
                rows.append({"rule": rule.id, "detects": kind, "light": light, **c, "precision": "-", "recall": "-",
                             "note": f"rule only active at {rule.when}"})
                continue
            if c["correct"] + c["missed"] + c["false"] == 0:
                continue  # nothing labelled of this type in this light, nothing fired
            p = c["correct"] / (c["correct"] + c["false"]) if c["correct"] + c["false"] else None
            r = c["correct"] / (c["correct"] + c["missed"]) if c["correct"] + c["missed"] else None
            rows.append({"rule": rule.id, "detects": kind, "light": light, **c,
                         "precision": "-" if p is None else round(p, 3), "recall": "-" if r is None else round(r, 3),
                         "note": ""})
    return rows


def _kind_of(rule) -> str | None:
    from homeguard.evaluation import RULE_TO_EVENT
    return RULE_TO_EVENT.get((rule.type, rule.action))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--csv", type=Path, help="default: <folder>/labels.csv")
    parser.add_argument("--camera", default="replay", help="camera id whose zones/rules apply")
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--zones", type=Path)
    parser.add_argument("--tolerance", type=float, default=2.0, help="seconds of slack around each label")
    parser.add_argument("--fps", type=float, default=0, help="process this many frames per second (0 = all)")
    parser.add_argument("--metrics", type=Path, help="default: docs/metrics.md")
    parser.add_argument("--no-metrics", action="store_true", help="print only, do not touch docs/metrics.md")
    args = parser.parse_args(argv)

    from homeguard.config import REPO_ROOT, data_dir
    from homeguard.events.rules import RuleEngine
    from homeguard.logging_setup import setup_logging
    from homeguard.pipeline import Pipeline, load_pipeline_config
    setup_logging(level="WARNING")

    csv_path = args.csv or args.folder / "labels.csv"
    if not csv_path.is_file():
        print(f"No labels at {csv_path}. Label the clips first: uv run python scripts/label_events.py {args.folder}",
              file=sys.stderr)
        return 2
    labels = read_labels(csv_path)
    problems = check_labels(labels, args.folder) or ([] if labels else [f"{csv_path} has no labels"])
    if problems:
        print("Fix the labels first:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    lights = {lab.clip: lab.light for lab in labels}
    normal = {c for c in lights if all(lab.event_type == "normal" for lab in labels if lab.clip == c)}
    cfg = load_pipeline_config(cameras=[args.camera], snapshots=False, event_dir=str(data_dir() / "tmp" / "eval_events"))
    fired: list[Fired] = []
    normal_seconds: dict[str, float] = defaultdict(float)
    rules = None
    for clip in sorted(lights):
        # A fresh pipeline per clip: no tracks or timers carried over from the previous clip.
        engine = RuleEngine.from_config(args.rules, args.zones)
        rules = engine.rules
        pipe = Pipeline(cfg, engine=engine, with_face=False, with_reid=False, with_actions=True, zones_path=args.zones)
        start = NIGHT_START if lights[clip] == "night" else DAY_START
        events, seconds = run_video(pipe, args.camera, args.folder / clip, start, args.fps)
        fired += events
        if clip in normal:
            normal_seconds[lights[clip]] += seconds
        print(f"{clip} ({lights[clip]}, {seconds:.0f} s):", [f"{f.rule_id}@{f.t:.1f}s" for f in events] or "no events")

    rows = evaluate(labels, fired, rules or [], args.tolerance)
    # On look-alike clips nothing suspicious happens, so every alert of a suspicious-activity rule is false.
    # Zone / line rules are different: "a person in the driveway at night" may be exactly right there,
    # so they are listed apart and NOT called false alarms.
    def on_normal(light, kit):
        return [f for f in fired if f.clip in normal and lights[f.clip] == light and (f.kind is not None) == kit]
    false_alarms = {light: per_rule_table(on_normal(light, True), s,
                                          [r.id for r in rules or [] if _kind_of(r) and rule_active(r, light)])
                    for light, s in normal_seconds.items()}
    zone_line = {light: per_rule_table(on_normal(light, False), s) for light, s in normal_seconds.items()}
    result = {"date": datetime.now().isoformat(timespec="seconds"), "machine": machine_line(),
              "command": "uv run python scripts/eval_events.py " + shlex.join(argv if argv is not None else sys.argv[1:]),
              "clips": len(lights), "labels": len(labels), "per_rule": rows,
              "normal_footage_seconds": dict(normal_seconds), "false_alarms_on_lookalikes": false_alarms,
              "zone_line_alerts_on_lookalikes": zone_line,
              "fired": [f.__dict__ for f in fired]}
    print(json.dumps({k: v for k, v in result.items() if k != "fired"}, indent=1))
    out = data_dir() / "logs" / f"eval_events_staged_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"results -> {out}")

    if not args.no_metrics:
        body = [f"`{result['command']}`, {result['date']}, {result['machine']}. {len(lights)} clips, "
                f"{len(labels)} labels. Raw: `{out}`.", "",
                "**Per rule** (matched against labels of the event type the rule detects, ± "
                f"{args.tolerance:g} s):", "",
                markdown_table(rows, ["rule", "detects", "light", "correct", "missed", "false", "precision",
                                      "recall", "note"]) if rows else "_No rule fired and nothing was labelled for the kit rules._"]
        for light, table in false_alarms.items():
            minutes = normal_seconds[light] / 60
            cols = ["rule", "alerts_high", "alerts_low", "review", "alerts_per_hour", "review_per_hour"]
            body += ["", f"**False alarms on look-alike clips, {light}** ({minutes:.1f} min of footage; suspicious-"
                         "activity rules, so every alert or review item here is false):", "",
                     markdown_table(table, cols) if table else "_None._",
                     "", f"Zone / line rules on the same clips ({light}; not counted as false: a person in a zone "
                         "may be a correct alert):", "",
                     markdown_table(zone_line[light], cols) if zone_line[light] else "_None._"]
        metrics = args.metrics or REPO_ROOT / "docs" / "metrics.md"
        write_metrics_section(metrics, "your_clips", "Your clips: per-rule precision / recall (scripts/eval_events.py)",
                              "\n".join(body))
        print(f"written to {metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
