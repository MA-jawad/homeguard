"""Recall suite: do the crouch, climb, fall and bike-theft rules fire on the event, and stay quiet on look-alikes?

    uv run python scripts/recall_suite.py synthetic                 # stick figures, seconds
    uv run python scripts/recall_suite.py semi                      # real MEVA dev skeletons, edited (needs the cache)
    uv run python scripts/recall_suite.py real                      # public fall videos through the full pipeline
    uv run python scripts/recall_suite.py stills                    # still photos (people at fences) as look-alikes
    uv run python scripts/recall_suite.py all --metrics             # everything, written into docs/metrics.md

Three kinds of evidence, never mixed in one number:
- synthetic: posed stick figures (homeguard/recall_scenarios.py). Tests the rule logic and timing only.
- semi-synthetic: real tracks and skeletons from the MEVA DEV cache (real detector boxes, real keypoint noise and
  dropouts), re-timed or edited into the event. Tests the rules on real pose noise; the event itself is made up.
- real: public videos with the event really happening (GMDCSA-24, CAUCAFall: CC BY 4.0), through the full
  pipeline (detector -> tracker -> pose -> rules). The only evidence about the detector and pose model.
Every scenario runs through the shipped rules (configs/rules.yaml) and a fresh ActionMonitor, as homeguard.replay does.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections import defaultdict
from datetime import datetime

from homeguard.config import REPO_ROOT, data_dir
from homeguard.evaluation import DAY_START, machine_line, markdown_table, write_metrics_section
from homeguard.recall_scenarios import found, run_scenario

SUITE_RULES = ("crouching_at_door", "climbing", "fall", "bike_moved", "vandalism")


def score(scenarios, evidence: str, monitor_args: dict | None = None) -> list[dict]:
    """One row per scenario name: how many variants fired (in the window, for positives)."""
    rows: dict[tuple, dict] = {}
    for sc in scenarios:
        hit = found(sc, run_scenario(sc, monitor_args))
        r = rows.setdefault((sc.rule, sc.name), {"rule": sc.rule, "scenario": sc.name, "evidence": evidence,
                                                 "kind": "event" if sc.positive else "look-alike", "n": 0, "fired": 0,
                                                 "note": sc.note})
        r["n"] += 1
        r["fired"] += hit
    for r in rows.values():
        r["rate"] = f"{r['fired']}/{r['n']}"
        r["reads_as"] = (f"recall {r['fired'] / r['n']:.2f}" if r["kind"] == "event"
                         else f"false alarms on {r['fired']} of {r['n']}")
    return sorted(rows.values(), key=lambda r: (SUITE_RULES.index(r["rule"]), r["kind"], r["scenario"]))


def synthetic(variants: int) -> list[dict]:
    from homeguard.recall_scenarios import draw_all
    return score(draw_all(variants), "synthetic")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=["synthetic", "semi", "real", "stills", "all"])
    parser.add_argument("--variants", type=int, default=20, help="random draws per synthetic scenario")
    parser.add_argument("--metrics", action="store_true", help="write the tables into docs/metrics.md")
    args = parser.parse_args()
    from homeguard.logging_setup import setup_logging
    setup_logging(level="ERROR")
    result = {"date": datetime.now().isoformat(timespec="seconds"), "machine": machine_line(),
              "command": "uv run python scripts/recall_suite.py " + shlex.join(sys.argv[1:])}
    if args.part in ("synthetic", "all"):
        result["synthetic"] = synthetic(args.variants)
    if args.part in ("semi", "all"):
        from homeguard.recall_semi import semi_synthetic
        result["semi"] = semi_synthetic()
    if args.part in ("real", "all"):
        from homeguard.recall_real import real_videos
        result["real"] = real_videos()
    if args.part in ("stills", "all"):
        from homeguard.recall_stills import still_lookalikes
        result["stills"] = still_lookalikes()
    cols = ["rule", "scenario", "kind", "evidence", "rate", "reads_as", "note"]
    for part in ("synthetic", "semi", "real", "stills"):
        if part in result:
            print(f"== {part}")
            print(markdown_table(result[part], cols))
    out = data_dir() / "logs" / f"recall_suite_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"results -> {out}")
    if args.metrics:
        write_recall_metrics(result, out, cols)
    return 0


def write_recall_metrics(result: dict, out, cols) -> None:
    body = [f"`{result['command']}`, {result['date']}, {result['machine']}. Raw: `{out}`.", ""]
    titles = {"synthetic": "Synthetic (stick figures: rule logic and timing only)",
              "semi": "Semi-synthetic (real MEVA dev skeletons and boxes, edited into the event)",
              "real": "Real (public videos, full pipeline)",
              "stills": "Real still photos as look-alikes (frozen 3 s clips, full pipeline; no recall from stills)"}
    for part, title in titles.items():
        if part in result:
            body += [f"**{title}**", "", markdown_table(result[part], cols), ""]
    write_metrics_section(REPO_ROOT / "docs" / "metrics.md", "recall_suite",
                          "Recall suite: crouch, climb, fall, bike theft (scripts/recall_suite.py)", "\n".join(body))


if __name__ == "__main__":
    raise SystemExit(main())
