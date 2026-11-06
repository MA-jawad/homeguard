"""Consistency check for the pose stage: fight scores on the public Surveillance Camera Fight clips.

    uv run python scripts/eval_fight_clips.py [--pose-scope all]

Runs the real pipeline (detector -> tracker -> pose -> ActionMonitor with the fight GRU) over every clip
of the dataset (150 fight, 150 no-fight) and records the HIGHEST fight score per clip. Reports the
share of fight clips and of no-fight clips whose highest score reaches the threshold (0.7).

This is NOT an accuracy number: the shipped GRU was trained on these clips. It answers one question:
does changing how pose runs (whole frame vs crops, gating, batching) change what the fight model sees?
Same numbers before and after = the speed change did not hurt this part.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
from homeguard.pipeline import Pipeline, load_pipeline_config

CLIPS = data_dir() / "datasets" / "surv_fight" / "fight-detection-surv-dataset-master"
T0 = datetime(2026, 11, 3, 12, 0)


def max_fight_score(pipe: Pipeline, clip: Path) -> float:
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    best, i = 0.0, 0
    original = pipe.actions.update

    def spy(camera, t, people):  # keep the score of every fight observation
        nonlocal best
        out = original(camera, t, people)
        best = max([best] + [a.score for a in out if a.kind == "fight"])
        return out

    pipe.actions.update = spy
    camera = f"clip{clip.stem}"
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pipe.process(camera, frame, T0 + timedelta(seconds=i / fps))
        i += 1
    cap.release()
    pipe.actions.update = original
    pipe.cameras.pop(camera, None)
    pipe.actions.history.pop(camera, None)
    getattr(pipe.actions, "features", {}).pop(camera, None)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--pose-scope", choices=["rules", "all"], default="all",
                        help="the shipped fight rule is camera-wide, so 'rules' gives everybody a skeleton too")
    parser.add_argument("--max-pair-distance", type=float, help="fight pair must be this close, in body heights")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    setup_logging()
    # Threshold 0 so every score reaches the spy; the clip's maximum is compared with the real threshold.
    overrides = {"fight_threshold": 0.0, "snapshots": False}
    try:
        cfg = load_pipeline_config(pose_scope=args.pose_scope, **overrides)
    except Exception:  # older pipeline versions have no pose_scope setting
        cfg = load_pipeline_config(**overrides)
    pipe = Pipeline(cfg, with_face=False, with_reid=False, with_actions=True)
    pipe.actions.fight_max_pair_distance = args.max_pair_distance
    scores: dict[str, dict[str, float]] = {"fight": {}, "noFight": {}}
    for kind in scores:
        for clip in sorted((CLIPS / kind).glob("*.mp4")):
            scores[kind][clip.name] = round(max_fight_score(pipe, clip), 4)
    result = {"date": datetime.now().isoformat(timespec="seconds"), "threshold": args.threshold, "scores": scores}
    for kind, s in scores.items():
        v = np.array(list(s.values()))
        result[f"{kind}_share_over_threshold"] = round(float((v >= args.threshold).mean()), 3)
        result[f"{kind}_mean_max_score"] = round(float(v.mean()), 3)
        print(kind, len(v), "clips: share >= threshold", result[f"{kind}_share_over_threshold"],
              "mean max score", result[f"{kind}_mean_max_score"])
    out = data_dir() / "logs" / f"eval_fight_clips_{datetime.now():%Y%m%d_%H%M%S}{args.label}.json"
    out.write_text(json.dumps(result, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
