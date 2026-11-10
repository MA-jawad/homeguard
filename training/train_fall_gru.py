"""A small temporal model for falls over one person's skeleton, trained on DEV only (CAUCAFall + MEVA dev negatives).

    uv run python scripts/recall_suite.py real          # builds the pose caches first
    uv run python training/train_fall_gru.py            # CV on CAUCAFall by actor, then a final model
    uv run python training/train_fall_gru.py --test     # ONCE, after choosing on dev: GMDCSA-24 (held out)

Why: on dev, 15 of 43 missed falls were falls along a high camera's view axis. The body lying on the floor then
looks about as TALL as when standing (0.85-1.26 x standing height), so no rule on the box shape can see it. The
skeleton still changes: joints bunch together, the head goes below the hips, the limbs move fast.

Input: 2 s windows (20 samples at 10 fps) of one track: 17 keypoints relative to the feet at the window start,
divided by the tallest box in the window, their confidences, box height and width (same scale), a "present" flag.
Label: positive when the labelled fall onset (CAUCAFall per-frame labels) lies in the window's last 1.5 s.
Negatives: every other window of CAUCAFall (falls before/after, walking, kneeling, sitting, hopping, picking up)
and windows of people in the MEVA dev split (sitting, bending, walking; no falls there).
A clip counts as a detected fall when 2 consecutive windows (0.5 s apart) score over the threshold within
[onset - 1 s, onset + 3 s]; a daily-activity clip counts as a false alarm when that happens anywhere.
Model selection (threshold) by 5-fold cross-validation over CAUCAFall's 10 actors (2 actors per fold), so no actor
is in both training and validation. Results: ~/hg-data/logs/train_fall_gru_<stamp>.json.
"""

from __future__ import annotations

import argparse
import json
import pickle
from datetime import datetime

import numpy as np
import torch
from torch import nn

from homeguard import eval_models
from homeguard.config import data_dir
from homeguard.recall_real import cache_clip, caucafall_clips, gmdcsa_clips, pipe_factory
from homeguard.replay import load_cache
from homeguard.vision.actions import FALL_WIN, FallGRU, fall_window_features, whole_body_at_start

WIN, STRIDE, FPS = FALL_WIN, 5, 10.0
SEED = 0


window_features = fall_window_features


def track_windows(cache) -> list[tuple[int, float, np.ndarray]]:
    """(track id, window end time, features) for every track and every 0.5 s."""
    times = [f.t for f in cache.frames]
    per: dict[int, dict[int, tuple]] = {}
    for i, f in enumerate(cache.frames):
        for tid, box, kps in f.people or []:
            per.setdefault(tid, {})[i] = (np.asarray(box, np.float32), np.asarray(kps, np.float32))
    out = []
    for tid, frames in per.items():
        idx = sorted(frames)
        for end in range(idx[0] + WIN - 1, idx[-1] + 1, STRIDE):
            seq = [frames.get(j) for j in range(end - WIN + 1, end + 1)]
            if sum(s is not None for s in seq) >= WIN // 2:
                out.append((tid, times[end], window_features(seq)))
    return out


def caucafall_onset(video) -> float | None:
    for i, t in enumerate(sorted(video.parent.glob("*.txt"))):
        parts = t.read_text().split()
        if parts and parts[0] == "1":
            return i / 20.0
    return None


def load_set(clips, onset_of) -> list[dict]:
    """Per clip: actor, positive?, onset, windows."""
    out = []
    for c in clips:
        if c.rule != "fall":
            continue
        cache = load_cache(cache_clip(c, pipe_factory)[0])
        onset = onset_of(c) if c.positive else None
        out.append({"clip": str(c.path), "actor": c.path.parent.parent.name, "positive": c.positive, "onset": onset,
                    "windows": track_windows(cache)})
    return out


def label(w_end: float, onset: float | None) -> int:
    return int(onset is not None and w_end - 1.5 <= onset <= w_end)


def train(x: np.ndarray, y: np.ndarray, epochs: int = 25) -> FallGRU:
    torch.manual_seed(SEED)
    model = FallGRU()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    pos_weight = torch.tensor(max((y == 0).sum() / max((y == 1).sum(), 1), 1.0) ** 0.5)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
    rng = np.random.default_rng(SEED)
    model.train()
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(xt)), max(1, len(xt) // 128)):
            opt.zero_grad()
            loss_fn(model(xt[idx]), yt[idx]).backward()
            opt.step()
    model.eval()
    return model


def scores(model: FallGRU, clip: dict) -> list[tuple[int, float, float]]:
    if not clip["windows"]:
        return []
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy(np.stack([w for _, _, w in clip["windows"]])))).numpy()
    # Same gate as at run time (ActionMonitor): only windows that start with the whole body in view are judged.
    return [(tid, t, float(s) if whole_body_at_start(w) else 0.0) for (tid, t, w), s in zip(clip["windows"], p)]


def detections(clip_scores, threshold: float) -> list[float]:
    """Times where 2 consecutive windows of one track score >= threshold."""
    out, by = [], {}
    for tid, t, s in sorted(clip_scores, key=lambda r: (r[0], r[1])):
        prev = by.get(tid)
        if s >= threshold and prev is not None and prev[1] >= threshold and t - prev[0] <= 0.55:
            out.append(t)
        by[tid] = (t, s)
    return out


def clip_result(clip: dict, dets: list[float]) -> bool:
    if clip["positive"]:
        return any(clip["onset"] - 1.0 <= t <= clip["onset"] + 3.0 for t in dets)
    return bool(dets)


def per_clip(per_clip_scores, threshold: float) -> dict[str, bool]:
    """clip path -> fired (in the onset window for falls, anywhere for daily activities)."""
    return {c["clip"]: clip_result(c, detections(s, threshold)) for c, s in per_clip_scores}


def evaluate(per_clip_scores: list[tuple[dict, list]], threshold: float) -> dict:
    falls = [(c, s) for c, s in per_clip_scores if c["positive"]]
    adl = [(c, s) for c, s in per_clip_scores if not c["positive"]]
    found = sum(clip_result(c, detections(s, threshold)) for c, s in falls)
    false = sum(clip_result(c, detections(s, threshold)) for c, s in adl)
    return {"threshold": threshold, "falls_found": f"{found}/{len(falls)}", "recall": round(found / max(len(falls), 1), 3),
            "adl_false": f"{false}/{len(adl)}"}


def meva_negatives(max_windows: int = 20000) -> np.ndarray:
    """Windows of people in the MEVA dev split: normal life, no falls (dev only, never test or fresh)."""
    from homeguard.recall_semi import dev_stems
    rng = np.random.default_rng(SEED)
    out = []
    for stem in dev_stems():
        out += [w for _, _, w in track_windows(load_cache(eval_models.cache_dir("meva") / f"{stem}.pkl.gz"))]
    out = np.stack(out)
    return out[rng.choice(len(out), min(max_windows, len(out)), replace=False)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", action="store_true", help="evaluate the saved final model on GMDCSA-24, once")
    args = parser.parse_args()
    # Another model set (HG_EVAL_MODELS) never overwrites the shipped GRU or its window cache.
    tag = "" if eval_models.name() == "baseline" else f"_{eval_models.name()}"
    weights = data_dir() / "weights" / "actions" / f"fall_gru{tag}.pt"
    result_path = data_dir() / "logs" / f"train_fall_gru_{datetime.now():%Y%m%d_%H%M%S}.json"
    if args.test:
        chosen = json.loads((weights.with_suffix(".json")).read_text())
        model = FallGRU()
        model.load_state_dict(torch.load(weights, map_location="cpu"))
        model.eval()
        test = load_set(gmdcsa_clips(), lambda c: c.window[0])
        test_scores = [(c, scores(model, c)) for c in test]
        res = evaluate(test_scores, chosen["threshold"])
        res["per_clip"] = per_clip(test_scores, chosen["threshold"])
        res |= {"set": "GMDCSA-24 (held-out test)", "date": datetime.now().isoformat(timespec="seconds")}
        result_path.write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return
    cache = data_dir() / "cache" / f"fall_dev_windows{tag}.pkl"
    if cache.exists():
        dev, neg = pickle.loads(cache.read_bytes())
    else:
        dev = load_set(caucafall_clips(), lambda c: caucafall_onset(c.path))
        neg = meva_negatives()
        cache.write_bytes(pickle.dumps((dev, neg)))
    actors = sorted({c["actor"] for c in dev})
    folds = [actors[i::5] for i in range(5)]
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    cv_scores = []
    for held in folds:
        train_clips = [c for c in dev if c["actor"] not in held]
        x = np.concatenate([np.stack([w for _, _, w in c["windows"]]) for c in train_clips if c["windows"]] + [neg])
        y = np.concatenate([np.array([label(t, c["onset"]) for _, t, _ in c["windows"]]) for c in train_clips
                            if c["windows"]] + [np.zeros(len(neg), int)])
        model = train(x, y)
        cv_scores += [(c, scores(model, c)) for c in dev if c["actor"] in held]
    cv = [evaluate(cv_scores, th) for th in thresholds]
    for row in cv:
        print("CV", row)
    # The threshold: the highest recall with NO false alarm on dev daily activities; ties -> the higher threshold.
    ok = [r for r in cv if r["adl_false"].startswith("0/")]
    chosen = max(ok, key=lambda r: (r["recall"], r["threshold"])) if ok else max(cv, key=lambda r: r["threshold"])
    x = np.concatenate([np.stack([w for _, _, w in c["windows"]]) for c in dev if c["windows"]] + [neg])
    y = np.concatenate([np.array([label(t, c["onset"]) for _, t, _ in c["windows"]]) for c in dev if c["windows"]]
                       + [np.zeros(len(neg), int)])
    final = train(x, y)
    weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(final.state_dict(), weights)
    weights.with_suffix(".json").write_text(json.dumps({"threshold": chosen["threshold"], "trained_on": "CAUCAFall + MEVA dev"}))
    (data_dir() / "logs" / "fall_gru_dev_cv_per_clip.json").write_text(json.dumps(per_clip(cv_scores, chosen["threshold"])))
    result = {"date": datetime.now().isoformat(timespec="seconds"), "dev": "CAUCAFall, 5-fold CV by actor",
              "meva_negative_windows": len(neg), "windows": int(len(y)), "positive_windows": int(y.sum()),
              "cv": cv, "chosen": chosen}
    result_path.write_text(json.dumps(result, indent=1))
    print("chosen", chosen, "->", weights)


if __name__ == "__main__":
    main()
