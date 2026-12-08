"""Apply the pre-registered ship rule of task 2 (configs/eval/batch_2026_12.yaml, actions_large) and record it.

    uv run --no-sync python training/decide_actions_large.py

Each class is judged on its own, on the TEST sets only (measured once, with the same scoring code for every model):
- FALL  vs the fall model shipped after task 1 (fall_hn if decision_fall_hn.json says it ships, else fall_base):
        GMDCSA-24 Subjects 3-4 falls found >= shipped - 1, pooled fall alarms/h <= 0.8 x shipped, no normal set
        > shipped + 0.5/h;
- FIGHT vs video_fight_videomae_hmdb (fight_base): UCF-Crime test Fighting + Assault videos with an alarm inside an
        annotated window (start - 2 s .. end + 5 s) >= shipped - 1, pooled <= 0.8 x shipped, no set > shipped + 1/h;
- CLIMB (absolute; the rule finds 0/30): HMDB-51 climb TEST found >= 15/30, look-alikes flagged <= 7/150, pooled
        climb alarms/h <= 0.2, every normal set <= 0.5/h.
Pooled = all alarms of the three normal sets / all their hours. Writes <data>/runs/actions_large/decision.json and a
row in docs/training_log.md. A model that ships for a class is switched on by hand in configs/profiles.yaml.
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
from video_actions import alarm_times  # noqa: E402
from video_score import STRIDE_S, THRESHOLD, alarms_per_hour, gmdcsa_result, load_scores  # noqa: E402

NORMAL = ("ucf_normal_test", "street_scene_train", "meva_seen")
TEST_SUBJECTS = {"Subject 3", "Subject 4"}
NEW = "actions_large"


def alarms(d: dict, cls: str) -> list[float]:
    return alarm_times(d["t"], d["p"][:, d["classes"].index(cls)], THRESHOLD, max_gap=STRIDE_S + 0.05) if len(d["t"]) else []


def false_alarms(model: str, cls: str) -> dict:
    per_set = {s: alarms_per_hour(model, s, cls) for s in NORMAL}
    n, h = sum(r["alarms"] for r in per_set.values()), sum(r["hours"] for r in per_set.values())
    return {"per_set": {s: r["per_hour"] for s, r in per_set.items()}, "pooled": round(n / max(h, 1e-9), 3),
            "alarms": n, "hours": round(h, 2)}


def fights_found(model: str) -> dict:
    found, n = 0, 0
    for d in load_scores(model, "ucf_fight_test").values():
        n += 1
        found += any(a <= t <= b for t in alarms(d, "fight") for a, b in d["item"]["windows"])
    return {"found": found, "videos": n}


def climbs(model: str) -> dict:
    found = flagged = n_pos = n_neg = 0
    for d in load_scores(model, "hmdb_climb_test").values():
        fired = bool(alarms(d, "climb"))
        if d["item"]["group"] == "climb":
            n_pos, found = n_pos + 1, found + fired
        else:
            n_neg, flagged = n_neg + 1, flagged + fired
    return {"found": found, "climbs": n_pos, "look_alikes_flagged": flagged, "look_alikes": n_neg}


def within(new: dict, old: dict, max_rise: float) -> bool:
    return all(new["per_set"][s] <= old["per_set"][s] + max_rise for s in NORMAL)


def main() -> None:
    setup_logging()
    fall_decision = data_dir() / "runs" / "video" / "decision_fall_hn.json"
    shipped_fall = "fall_hn" if json.loads(fall_decision.read_text())["ships"] else "fall_base"

    fall_new, fall_old = gmdcsa_result(NEW, TEST_SUBJECTS), gmdcsa_result(shipped_fall, TEST_SUBJECTS)
    fa_fall_new, fa_fall_old = false_alarms(NEW, "fall"), false_alarms(shipped_fall, "fall")
    fight_new, fight_old = fights_found(NEW), fights_found("fight_base")
    fa_fight_new, fa_fight_old = false_alarms(NEW, "fight"), false_alarms("fight_base", "fight")
    climb_new, fa_climb_new = climbs(NEW), false_alarms(NEW, "climb")

    checks = {
        "fall": {"found": fall_new["falls_found"] >= fall_old["falls_found"] - 1,
                 "pooled": fa_fall_new["pooled"] <= 0.8 * fa_fall_old["pooled"],
                 "per_set": within(fa_fall_new, fa_fall_old, 0.5)},
        "fight": {"found": fight_new["found"] >= fight_old["found"] - 1,
                  "pooled": fa_fight_new["pooled"] <= 0.8 * fa_fight_old["pooled"],
                  "per_set": within(fa_fight_new, fa_fight_old, 1.0)},
        "climb": {"found": climb_new["found"] >= 15, "look_alikes": climb_new["look_alikes_flagged"] <= 7,
                  "pooled": fa_climb_new["pooled"] <= 0.2,
                  "per_set": all(v <= 0.5 for v in fa_climb_new["per_set"].values())},
    }
    ships = {cls: all(c.values()) for cls, c in checks.items()}
    decision = {
        "date": datetime.now().isoformat(timespec="seconds"), "rule": "configs/eval/batch_2026_12.yaml actions_large",
        "compared_with": {"fall": shipped_fall, "fight": "fight_base", "climb": "climbing rule (0/30, 0/150)"},
        "checks": checks, "ships": ships,
        "numbers": {"fall": {"new": fall_new | {"false": fa_fall_new}, "shipped": fall_old | {"false": fa_fall_old}},
                    "fight": {"new": fight_new | {"false": fa_fight_new}, "shipped": fight_old | {"false": fa_fight_old}},
                    "climb": {"new": climb_new | {"false": fa_climb_new}}},
    }
    out = data_dir() / "runs" / "actions_large" / "decision.json"
    out.write_text(json.dumps(decision, indent=1))
    progress_log.update("decide_actions_large", "done", latest=f"ships {json.dumps(ships)}",
                        best=f"fall {fall_new['falls_found']}/{fall_new['falls']} vs {fall_old['falls_found']}; "
                             f"fight {fight_new['found']}/{fight_new['videos']} vs {fight_old['found']}; "
                             f"climb {climb_new['found']}/{climb_new['climbs']}")
    print(json.dumps(decision, indent=1))


if __name__ == "__main__":
    main()
