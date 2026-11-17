"""A skeleton model for climbing, trained on HMDB-51 DEV only (pre-registered: configs/eval/real_video_splits.yaml,
climbing_hmdb51), because the explainable climbing rule found 0 of 70 real climbs on DEV.

    uv run --no-sync python training/train_climb_gru.py cache          # x-pose skeletons of every dev + test clip
    uv run --no-sync python training/train_climb_gru.py cv             # 5-fold CV on DEV -> choice, final model, MEVA check
    uv run --no-sync python training/train_climb_gru.py test           # ONCE: TEST, rule alone vs rule OR model

What it is: the fall GRU's architecture and features (vision/actions.py: FallGRU, fall_window_features: 2 s of one
person's skeleton at 10 fps, relative to the feet, divided by body height, plus the frame-to-frame change), trained to
tell a climbing person from a look-alike. Nothing new in the model: what is new is the data.
- Caches: what the accuracy profile's detector (stock yolo26x@960) and yolo26x-pose see, every frame of each clip at
  10 fps (homeguard.replay.build_cache, pose for everybody, camera-motion veto off: a cache stores what the models saw).
- Labels: in a climb clip, every window of the clip's MAIN track (the one seen in most frames) is positive; other
  tracks are left out. In a look-alike clip every window of every track is negative. Nothing from MEVA is trained on,
  so the MEVA dev check below is an honest check, not a training score.
- Decision (as in the fall GRU): a track "climbs" when two windows in a row (0.5 s apart) score >= the threshold.
- Choice: 5 folds by video, stratified by class, seed 0. Threshold from [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]: the highest
  CV recall of "rule OR model" whose look-alike false alarms stay <= the rule's (1/350) + 0.02; ties -> the higher
  threshold. Ships if CV recall rises by >= 0.15 over the rule (0/70) AND the final model adds 0 climbing alerts on
  MEVA dev (2.83 h). TEST is then scored once for both and reported, not acted on.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
from homeguard.replay import build_cache, load_cache

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_fall_gru import detections, track_windows, train  # noqa: E402

CACHE = data_dir() / "cache" / "hmdb_accuracy"
RUN = data_dir() / "runs" / "climb_gru"
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
RULE_DEV = {"recall": 0 / 70, "false_alarm": 1 / 350}   # eval_hmdb_climb_dev.json (2026-11-17, veto on)
SEED = 0


def items(part: str) -> list[dict]:
    import eval_video_set  # noqa: E402  (the same pre-registered lists as the rule's evaluation)
    return eval_video_set.build_hmdb_climb(part)


def cache_path(item: dict) -> Path:
    return CACHE / f"{Path(item['path']).stem}.pkl.gz"


def cmd_cache() -> None:
    from homeguard.pipeline import Pipeline, load_pipeline_config
    from homeguard.runtime.profiles import load_profiles, resolve_models

    profile = next(p for p in load_profiles() if p.name == "accuracy_cuda")
    det, models, _ = resolve_models(profile, data_dir() / "weights")
    todo = [it for part in ("dev", "test") for it in items(part) if not cache_path(it).exists()]
    for k, it in enumerate(todo):
        cfg = load_pipeline_config(cameras=["clip"], snapshots=False, pose_scope="all", motion_veto=False,
                                   event_dir=str(data_dir() / "tmp" / "climb_cache"), pose_model=models["pose_model"])
        pipe = Pipeline(cfg, with_face=False, with_reid=False, with_actions=True, detector_overrides=det)
        build_cache(pipe, "clip", Path(it["path"]), cache_path(it))   # atomic, restartable
        print(f"{k + 1}/{len(todo)} {it['group']} {Path(it['path']).name[:60]}", flush=True)


def clip_windows(it: dict) -> dict:
    wins = track_windows(load_cache(cache_path(it)))
    if it["positive"] and wins:   # only the main track of a climb clip is the climber
        counts: dict[int, int] = {}
        for tid, _, _ in wins:
            counts[tid] = counts.get(tid, 0) + 1
        main = max(counts, key=counts.get)
        wins = [w for w in wins if w[0] == main]
    return {"clip": Path(it["path"]).name, "group": it["group"], "positive": it["positive"], "windows": wins}


def scores(model, clip: dict) -> list[tuple[int, float, float]]:
    if not clip["windows"]:
        return []
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy(np.stack([w for _, _, w in clip["windows"]])))).numpy()
    return [(tid, t, float(s)) for (tid, t, _), s in zip(clip["windows"], p)]


def rule_fired(part: str) -> dict[str, bool]:
    """clip -> did the shipped climbing RULE fire (from the rule's own evaluation run)."""
    res = json.loads((data_dir() / "logs" / f"eval_hmdb_climb_{part}.json").read_text())
    return {r["clip"]: any(a[0] == "climbing" for a in r["alerts"]) for r in res["per_clip"]}


def evaluate(clips: list[dict], clip_scores: list[list], threshold: float, rule: dict[str, bool]) -> dict:
    pos = [(c, s) for c, s in zip(clips, clip_scores) if c["positive"]]
    neg = [(c, s) for c, s in zip(clips, clip_scores) if not c["positive"]]
    fired = lambda c, s: bool(detections(s, threshold)) or rule.get(c["clip"], False)  # noqa: E731
    return {"threshold": threshold, "found": sum(fired(c, s) for c, s in pos), "positives": len(pos),
            "false_alarms": sum(fired(c, s) for c, s in neg), "negatives": len(neg),
            "recall": round(sum(fired(c, s) for c, s in pos) / max(len(pos), 1), 4),
            "false_alarm_rate": round(sum(fired(c, s) for c, s in neg) / max(len(neg), 1), 4)}


def cmd_cv() -> None:
    clips = [clip_windows(it) for it in items("dev")]
    rule = rule_fired("dev")
    rng = np.random.default_rng(SEED)
    folds = [[] for _ in range(5)]
    for group in sorted({c["group"] for c in clips}):     # stratified by class
        idx = [i for i, c in enumerate(clips) if c["group"] == group]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % 5].append(i)
    held_scores: list = [None] * len(clips)
    for fold in folds:
        train_idx = [i for i in range(len(clips)) if i not in set(fold)]
        x = np.stack([w for i in train_idx for _, _, w in clips[i]["windows"]])
        y = np.array([int(clips[i]["positive"]) for i in train_idx for _ in clips[i]["windows"]])
        model = train(x, y)
        for i in fold:
            held_scores[i] = scores(model, clips[i])
    table = [evaluate(clips, held_scores, t, rule) for t in THRESHOLDS]
    # Compare counts, not the rounded rates: the first version compared 0.0229 (8/350 rounded) with 0.022857 and
    # wrongly excluded a threshold that sits exactly on the limit.
    allowed = [r for r in table if r["false_alarms"] / r["negatives"] <= RULE_DEV["false_alarm"] + 0.02 + 1e-12]
    best = max(allowed, key=lambda r: (r["recall"], r["threshold"])) if allowed else None
    x = np.stack([w for c in clips for _, _, w in c["windows"]])
    y = np.array([int(c["positive"]) for c in clips for _ in c["windows"]])
    final = train(x, y)
    RUN.mkdir(parents=True, exist_ok=True)
    torch.save(final.state_dict(), RUN / "climb_gru.pt")
    meva = meva_check(final, best["threshold"]) if best else None
    ships = bool(best and best["recall"] >= RULE_DEV["recall"] + 0.15 and meva["alerts"] == 0)
    result = {"date": datetime.now().isoformat(timespec="seconds"), "dev": "HMDB-51 split 1 train ids, 5-fold CV by video",
              "rule_dev": RULE_DEV, "cv_table": table, "chosen": best, "meva_dev_check": meva, "ships": ships,
              "windows": {"positive": int(y.sum()), "negative": int((y == 0).sum())}}
    (RUN / "cv.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def meva_check(model, threshold: float) -> dict:
    """Climbing alerts the model alone would add on MEVA dev (accuracy caches; never trained on)."""
    from homeguard.recall_semi import dev_stems
    alerts, clips_with, seconds = 0, [], 0.0
    for stem in dev_stems():
        cache = load_cache(data_dir() / "cache" / "meva_accuracy" / f"{stem}.pkl.gz")
        seconds += cache.seconds
        dets = detections(scores(model, {"windows": track_windows(cache)}), threshold)
        if dets:
            alerts += 1
            clips_with.append([stem, round(dets[0], 1)])
    return {"hours": round(seconds / 3600, 3), "alerts": alerts, "clips_total": len(dev_stems()), "clips": clips_with}


def cmd_test() -> None:
    """ONCE: HMDB-51 TEST. Rule alone (its own run: eval_hmdb_climb_test.json) and rule OR the final model at the
    threshold chosen on DEV. Reported either way; nothing is chosen here."""
    cv = json.loads((RUN / "cv.json").read_text())
    out = RUN / "test.json"
    if out.exists():
        raise SystemExit("the test was already scored once: " + str(out))
    from homeguard.vision.actions import FallGRU
    model = FallGRU()
    model.load_state_dict(torch.load(RUN / "climb_gru.pt", map_location="cpu"))
    model.eval()
    clips = [clip_windows(it) for it in items("test")]
    rule = rule_fired("test")
    held = [scores(model, c) for c in clips]
    thr = cv["chosen"]["threshold"]
    rule_only = {"found": sum(rule.get(c["clip"], False) for c in clips if c["positive"]),
                 "false_alarms": sum(rule.get(c["clip"], False) for c in clips if not c["positive"])}
    result = {"date": datetime.now().isoformat(timespec="seconds"), "test": "HMDB-51 split 1 test ids (30 per class)",
              "rule_only": rule_only, "rule_or_model": evaluate(clips, held, thr, rule), "threshold": thr}
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["cache", "cv", "test"])
    args = ap.parse_args()
    {"cache": cmd_cache, "cv": cmd_cv, "test": cmd_test}[args.cmd]()


if __name__ == "__main__":
    main()
