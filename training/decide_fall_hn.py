"""Apply the pre-registered keep rule of task 1 (configs/eval/batch_2026_12.yaml, fall_hardneg) and record it.

    uv run --no-sync python training/decide_fall_hn.py

Needs: both models scored by training/video_score.py on the four sets, and the candidate's CAUCAFall cross-validation
(<data>/runs/video/video_fall_videomae_hmdb_hn.json, written by video_finetune.py run --hardneg). Writes
<data>/runs/video/decision_fall_hn.json and a row in docs/training_log.md (progress_log). If the candidate ships, its
weights become the accuracy profile's fall model (configs/profiles.yaml is changed by hand in the commit that
reports it, so the change is visible in git).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

sys.path.insert(0, str(Path(__file__).parent))
import progress_log  # noqa: E402
from video_score import alarms_per_hour, gmdcsa_result  # noqa: E402

SETS = ("ucf_normal_test", "street_scene_train", "meva_seen")


def main() -> None:
    setup_logging()
    base, cand = "fall_base", "fall_hn"
    res = {m: {s: alarms_per_hour(m, s, "fall") for s in SETS} | {"gmdcsa24": gmdcsa_result(m)} for m in (base, cand)}
    cv_base = json.loads((data_dir() / "runs" / "video" / "video_fall_videomae_hmdb.json").read_text())["cv"]
    cv_cand = json.loads((data_dir() / "runs" / "video" / "video_fall_videomae_hmdb_hn.json").read_text())["cv"]
    found = lambda cv: int(cv["falls_found"].split("/")[0])  # noqa: E731
    b, c = res[base], res[cand]
    checks = {
        "a_ucf_halved": c["ucf_normal_test"]["per_hour"] <= 0.5 * b["ucf_normal_test"]["per_hour"],
        "b_street_halved": c["street_scene_train"]["per_hour"] <= 0.5 * b["street_scene_train"]["per_hour"],
        "c_meva_not_worse": c["meva_seen"]["per_hour"] <= b["meva_seen"]["per_hour"] + 0.2,
        "d_gmdcsa_recall": c["gmdcsa24"]["falls_found"] >= b["gmdcsa24"]["falls_found"] - 3,
        "d_gmdcsa_adl": c["gmdcsa24"]["adl_flagged"] <= b["gmdcsa24"]["adl_flagged"] + 3,
        "e_caucafall_cv": found(cv_cand) >= 46,
    }
    decision = {"date": datetime.now().isoformat(timespec="seconds"), "rule": "configs/eval/batch_2026_12.yaml fall_hardneg",
                "checks": checks, "ships": all(checks.values()),
                "caucafall_cv": {"baseline_2026_11_11": cv_base, "candidate": cv_cand},
                "numbers": {m: {s: {k: v for k, v in r.items() if k != "where"} for s, r in rr.items()} for m, rr in res.items()},
                "alarm_places": {m: {s: r.get("where") for s, r in rr.items() if "where" in r} for m, rr in res.items()}}
    out = data_dir() / "runs" / "video" / "decision_fall_hn.json"
    out.write_text(json.dumps(decision, indent=1, default=str))
    short = {m: {s: r.get("per_hour", f"{r.get('falls_found')}/{r.get('falls')}") for s, r in rr.items()} for m, rr in res.items()}
    progress_log.update("decide_fall_hn", "done", latest=f"ships {decision['ships']}: {json.dumps(checks)}",
                        best=json.dumps(short))
    print(json.dumps({k: v for k, v in decision.items() if k != "alarm_places"}, indent=1, default=str))


if __name__ == "__main__":
    main()
