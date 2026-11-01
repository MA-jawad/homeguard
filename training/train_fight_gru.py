"""Train and evaluate the skeleton fight detector vs the rule baseline (PUBLIC data only).

    uv run python scripts/extract_pose_sequences.py surv_fight
    uv run python scripts/extract_pose_sequences.py mot17
    uv run python training/train_fight_gru.py

1. 5-fold cross-validation on Surveillance Camera Fight (300 clips, 150 fight / 150 not), split by
   CLIP (windows of one clip never sit in both train and test). In each fold:
   - GRU: trained on the training clips' windows; a clip's score = mean of its window probabilities.
   - Rule: (max distance, min wrist speed, score threshold) chosen by F1 on the TRAINING clips only.
   Precision / recall / F1 and the confusion matrix are pooled over the 5 test folds.
2. A final GRU on all 300 clips (saved to ~/hg-data/weights/actions/fight_gru.pt), then FALSE ALARMS
   on normal footage: all 7 MOT17 train sequences (people walking; nobody fights), sliding 1.6 s
   windows every 0.5 s, an alarm = 2 positive windows in a row, merged while it lasts.
Results: ~/hg-data/logs/train_fight_gru_<stamp>.json
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
from homeguard.vision.actions import FPS, WINDOW, FightGRU, Person, pair_features, rule_fight_score, windows

log = logging.getLogger("train_fight_gru")
POSE = data_dir() / "actions" / "pose"
SEED = 0


def load_clip(path: Path) -> tuple[list[list[Person]], int]:
    z = np.load(path)
    n = int(z["n_frames"]) if z["n_frames"].ndim == 0 else int(z["n_frames"])
    seq: list[list[Person]] = [[] for _ in range(max(n, 1))]
    for f, tid, box, kps in zip(z["frame"], z["track_id"], z["box"], z["kps"]):
        seq[int(f)].append(Person(int(tid), box, kps))
    return seq, int(z["label"])


def features(seq: list[list[Person]]) -> np.ndarray:
    return np.stack([pair_features(people) for people in seq]) if seq else np.zeros((1, 106), np.float32)


def train_gru(x: np.ndarray, y: np.ndarray, epochs: int = 60) -> FightGRU:
    torch.manual_seed(SEED)
    model = FightGRU()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    xt, yt = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
    rng = np.random.default_rng(SEED)
    model.train()
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(xt)), max(1, len(xt) // 64)):
            batch = xt[idx]
            opt.zero_grad()
            loss_fn(model(batch), yt[idx]).backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def clip_score(model: FightGRU, feats: np.ndarray) -> float:
    return float(torch.sigmoid(model(torch.from_numpy(windows(feats)))).mean())


def prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / max(p + r, 1e-9), 3),
            "accuracy": round((tp + tn) / len(y_true), 3), "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def fit_rule(seqs, labels) -> tuple[float, float, float]:
    best, best_f1 = (1.0, 2.0, 0.1), -1.0
    for max_dist in (0.75, 1.0, 1.5):
        for min_speed in (1.0, 2.0, 3.0, 4.0):
            scores = np.array([rule_fight_score(s, max_dist, min_speed) for s in seqs])
            for thr in (0.05, 0.1, 0.2, 0.3):
                f1 = prf(labels, (scores >= thr).astype(int))["f1"]
                if f1 > best_f1:
                    best, best_f1 = (max_dist, min_speed, thr), f1
    return best


def alarms(probs: np.ndarray, threshold: float) -> int:
    """Count alarms: 2 positive windows in a row start one; it lasts until a negative window."""
    count, run, active = 0, 0, False
    for p in probs:
        run = run + 1 if p >= threshold else 0
        if run >= 2 and not active:
            count, active = count + 1, True
        if run == 0:
            active = False
    return count


HARD_NEG_SEQS = ("MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09")  # normal crowds used as "not fight" in training
HELD_OUT_SEQS = ("MOT17-10", "MOT17-11", "MOT17-13")              # false alarms measured only on these


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--hard-negatives", action="store_true",
                        help=f"add windows of {HARD_NEG_SEQS} as negatives; false alarms only on {HELD_OUT_SEQS}")
    args = parser.parse_args()
    setup_logging()
    paths = sorted((POSE / "surv_fight").glob("*.npz"))
    clips = [load_clip(p) for p in paths]
    seqs = [c[0] for c in clips]
    labels = np.array([c[1] for c in clips])
    feats = [features(s) for s in seqs]
    log.info("%d clips (%d fight), mean %.1f frames at %d fps", len(clips), labels.sum(),
             np.mean([len(s) for s in seqs]), FPS)

    # Stratified 5 folds by clip.
    rng = np.random.default_rng(SEED)
    fold = np.zeros(len(clips), int)
    for label in (0, 1):
        idx = rng.permutation(np.nonzero(labels == label)[0])
        fold[idx] = np.arange(len(idx)) % 5
    hard_x = np.zeros((0, WINDOW, feats[0].shape[1]), np.float32)
    if args.hard_negatives:
        hard_x = np.concatenate([windows(features(load_clip(POSE / "mot17" / f"{s_}.npz")[0]), stride=FPS // 2)
                                 for s_ in HARD_NEG_SEQS])
        log.info("hard negatives: %d windows from %s", len(hard_x), HARD_NEG_SEQS)
    gru_pred, rule_pred, gru_scores = np.zeros(len(clips), int), np.zeros(len(clips), int), np.zeros(len(clips))
    rule_params = []
    for k in range(5):
        train, test = np.nonzero(fold != k)[0], np.nonzero(fold == k)[0]
        xw = [windows(feats[i]) for i in train]
        x = np.concatenate(xw + [hard_x])
        y = np.concatenate([[labels[i]] * len(w) for i, w in zip(train, xw)] + [np.zeros(len(hard_x))])
        model = train_gru(x, y)
        for i in test:
            gru_scores[i] = clip_score(model, feats[i])
            gru_pred[i] = int(gru_scores[i] >= 0.5)
        params = fit_rule([seqs[i] for i in train], labels[train])
        rule_params.append(params)
        for i in test:
            rule_pred[i] = int(rule_fight_score(seqs[i], params[0], params[1]) >= params[2])
        log.info("fold %d: GRU acc %.3f, rule acc %.3f (rule params %s)", k, np.mean(gru_pred[test] == labels[test]),
                 np.mean(rule_pred[test] == labels[test]), params)
    result = {"date": datetime.now().isoformat(timespec="seconds"), "hard_negatives": args.hard_negatives,
              "clips": len(clips), "fight_clips": int(labels.sum()),
              "window_frames": WINDOW, "fps": FPS,
              "cv_gru": prf(labels, gru_pred), "cv_rule": prf(labels, rule_pred), "rule_params_per_fold": rule_params}

    # Final model on everything, then false alarms on normal footage.
    xw = [windows(f) for f in feats]
    final = train_gru(np.concatenate(xw + [hard_x]),
                      np.concatenate([[labels[i]] * len(w) for i, w in enumerate(xw)] + [np.zeros(len(hard_x))]))
    out = data_dir() / "weights" / "actions" / ("fight_gru_hardneg.pt" if args.hard_negatives else "fight_gru.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(final.state_dict(), out)
    final_rule = fit_rule(seqs, labels)
    mot = sorted((POSE / "mot17").glob("*.npz"))
    if args.hard_negatives:  # never measure false alarms on footage the model trained on
        mot = [p_ for p_ in mot if p_.stem in HELD_OUT_SEQS]
    total_s, fa_gru, fa_rule = 0.0, 0, 0
    per_seq = {}
    all_probs = []
    for p in mot:
        seq, _ = load_clip(p)
        f = features(seq)
        w = windows(f, stride=FPS // 2)
        with torch.no_grad():
            probs = torch.sigmoid(final(torch.from_numpy(w))).numpy()
        starts = range(0, max(len(seq) - WINDOW, 0) + 1, FPS // 2)
        rule_scores = np.array([rule_fight_score(seq[s:s + WINDOW], final_rule[0], final_rule[1]) for s in starts])
        all_probs.append(probs)
        g, r = alarms(probs, 0.5), alarms(rule_scores, final_rule[2])
        seconds = len(seq) / FPS
        per_seq[p.stem] = {"seconds": round(seconds, 1), "gru_alarms": g, "rule_alarms": r,
                           "max_people": int(max((len(x) for x in seq), default=0))}
        total_s, fa_gru, fa_rule = total_s + seconds, fa_gru + g, fa_rule + r
    result["false_alarms_mot17"] = {"seconds": round(total_s, 1), "gru": fa_gru, "rule": fa_rule,
                                    "gru_per_hour": round(fa_gru / total_s * 3600, 1),
                                    "rule_per_hour": round(fa_rule / total_s * 3600, 1),
                                    "rule_params": final_rule, "per_sequence": per_seq}
    # Operating points: a higher threshold means fewer false alarms but fewer fights found.
    # Recall/precision use the out-of-fold CV scores; alarms use the final model on MOT17.
    result["threshold_sweep"] = []
    for thr in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        cv = prf(labels, (gru_scores >= thr).astype(int))
        fa = sum(alarms(p_, thr) for p_ in all_probs)
        result["threshold_sweep"].append({"threshold": thr, "cv_precision": cv["precision"], "cv_recall": cv["recall"],
                                          "mot17_alarms": fa, "mot17_alarms_per_hour": round(fa / total_s * 3600, 1)})
    print(json.dumps(result, indent=1))
    log_path = data_dir() / "logs" / f"train_fight_gru_{datetime.now():%Y%m%d_%H%M%S}.json"
    log_path.write_text(json.dumps(result, indent=1))
    log.info("model -> %s ; results -> %s", out, log_path)


if __name__ == "__main__":
    main()
