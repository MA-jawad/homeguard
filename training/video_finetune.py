"""Stage B of task 4: fully fine-tune a pretrained video model for fight or fall, same folds as the GRUs (dev only).

    uv run --no-sync python training/video_finetune.py cache                            # decode windows once (CPU)
    uv run --no-sync python training/video_finetune.py run --task fight --backbone videomae [--hmdb]
    uv run --no-sync python training/video_finetune.py test --run video_fight_videomae_hmdb   # ONCE, the dev winner

Protocol: configs/eval/accuracy_splits.yaml (amendments 2026-11-10 14:20 and 14:30), fixed before this ran.
Each run trains 5 fold models (scored on their held-out fold) and one model on all dev clips (scored on MEVA dev_seen
for false alarms per hour), then writes one row to docs/training_log.md and a JSON in the logs folder.
Resumable: every finished fold model's scores are stored; a restarted run skips them.

Windows are cached as uint8 arrays (16 x 224 x 224 x 3, ~2.4 MB each) so the 6 trainings of a run do not decode the
videos again. The MEVA dev_labelled hard negatives use one window every 4 s; MEVA dev_seen (the false-alarm check)
one every 1 s, as in Stage A.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
import progress_log
from video_actions import (Backbone, alarm_times, fall_clip_fired, fall_clips, fall_window_labels, fight_clips,
                           meva_clips, prf, windows)

log = logging.getLogger("video_finetune")
WIN = data_dir() / "cache" / "video_windows"
HMDB = data_dir() / "datasets" / "hmdb51" / "raw"
HMDB_FIGHT = ("punch", "kick", "hit", "push")
HMDB_FALL = ("fall_floor",)
HMDB_NORMAL = ("walk", "sit", "stand", "pick", "turn", "run", "climb_stairs")
SEED = 0


# ------------------------------------------------------------------------------------------- window cache
def _paths(out: Path) -> tuple[Path, Path]:
    """(times file, windows file). Plain string concatenation: names like "Subject.10__Fall" or MEVA's
    "...bus.G331" contain dots, and Path.with_suffix would cut them (a first version made clips overwrite each other)."""
    return Path(f"{out}.t.npy"), Path(f"{out}.w.npy")


def cache_video(video: Path, out: Path, stride_s: float) -> None:
    t_file, w_file = _paths(out)
    if t_file.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    ts, ws = [], []
    for t, w in windows(video, stride_s):
        ts.append(t)
        ws.append(w)
    arr = np.stack(ws) if ws else np.zeros((0, 16, 224, 224, 3), np.uint8)
    np.save(w_file, arr)
    np.save(t_file, np.array(ts))  # written last: it marks the clip as complete


def load_windows(out: Path) -> tuple[np.ndarray, np.ndarray]:
    t_file, w_file = _paths(out)
    return np.load(t_file), np.load(w_file, mmap_mode="r")


def fall_key(c: dict) -> str:
    return f"{c['actor']}__{c['path'].parent.name}"


def cmd_cache() -> None:
    for p in fight_clips()[0]:
        cache_video(p, WIN / "fight" / p.stem, 0.5)
    for c in fall_clips():
        cache_video(c["path"], WIN / "caucafall" / fall_key(c), 0.5)
    for v in meva_clips("dev_labelled"):
        cache_video(v, WIN / "meva_neg" / v.stem, 4.0)
    for v in meva_clips("dev_seen"):
        cache_video(v, WIN / "meva_dev" / v.stem, 1.0)
    for cls in HMDB_FIGHT + HMDB_FALL + HMDB_NORMAL:
        for v in sorted((HMDB / cls).glob("*.avi")):
            cache_video(v, WIN / "hmdb" / cls / v.stem, 1.0)
    log.info("window cache complete: %s", WIN)


# ------------------------------------------------------------------------------------------- model
class VideoClassifier(nn.Module):
    """Pretrained video backbone + a new 1-logit head ("is this window a fight / a fall?")."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.bb = Backbone(name)  # loads Kinetics weights, moves to GPU
        self.name = name
        if name in ("videomae", "timesformer"):
            self.bb.model.gradient_checkpointing_enable()  # ~3x less activation memory: the GPU is shared
            dim = self.bb.model.config.hidden_size
        else:
            dim = self.bb.model.head[1].in_features
        self.head = nn.Linear(dim, 1).cuda()
        self.backbone_module = self.bb.model

    def forward(self, batch_uint8: torch.Tensor) -> torch.Tensor:
        x = self.bb._tensor(batch_uint8)
        if self.name == "videomae":
            seq = self.bb.model.videomae(x)[0]
            feat = self.bb.model.fc_norm(seq.mean(1)) if self.bb.model.fc_norm is not None else seq.mean(1)
        elif self.name == "timesformer":
            feat = self.bb.model.timesformer(x)[0][:, 0]
        else:
            self.bb.model(x.permute(0, 2, 1, 3, 4))
            feat = self.bb._feat
        return self.head(feat.float()).squeeze(1)


def augment(batch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Horizontal flip and a brightness change per window (CCTV light varies)."""
    out = batch.copy()
    for i in range(len(out)):
        if rng.random() < 0.5:
            out[i] = out[i][:, :, ::-1]
        gain = rng.uniform(0.7, 1.3)
        out[i] = np.clip(out[i].astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return out


def train(name: str, items: list[tuple[np.ndarray, int]], epochs: int = 4, batch: int = 4) -> VideoClassifier:
    """items: (window uint8 [16, 224, 224, 3], label). Class-balanced BCE, AdamW, fp16."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = VideoClassifier(name)
    model.train()
    opt = torch.optim.AdamW([{"params": model.backbone_module.parameters(), "lr": 5e-5},
                             {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=0.05)
    y = np.array([lab for _, lab in items])
    pos_w = torch.tensor(max((y == 0).sum() / max((y == 1).sum(), 1), 1.0), device="cuda")
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    scaler = torch.amp.GradScaler("cuda")
    steps = epochs * (len(items) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[5e-5, 1e-3], total_steps=max(steps, 1), pct_start=0.1)
    for _ in range(epochs):
        order = rng.permutation(len(items))
        for i in range(0, len(order) - batch + 1, batch):
            idx = order[i:i + batch]
            xb = torch.from_numpy(augment(np.stack([np.asarray(items[j][0]) for j in idx]), rng)).cuda()
            yb = torch.tensor([float(items[j][1]) for j in idx], device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model: VideoClassifier, wins: np.ndarray, batch: int = 8) -> np.ndarray:
    out = []
    for i in range(0, len(wins), batch):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.sigmoid(model(torch.from_numpy(np.asarray(wins[i:i + batch])).cuda()).float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


# ------------------------------------------------------------------------------------------- data per task
def hmdb_items(task: str) -> list[tuple[np.ndarray, int]]:
    pos = HMDB_FIGHT if task == "fight" else HMDB_FALL
    items = []
    for cls in pos + HMDB_NORMAL:
        for t_file in sorted((WIN / "hmdb" / cls).glob("*.t.npy")):
            _, w = load_windows(t_file.with_name(t_file.name[: -len(".t.npy")]))
            items += [(w[k], int(cls in pos)) for k in range(len(w))]
    return items


def meva_neg_items() -> list[tuple[np.ndarray, int]]:
    items = []
    for v in meva_clips("dev_labelled"):
        _, w = load_windows(WIN / "meva_neg" / v.stem)
        items += [(w[k], 0) for k in range(len(w))]
    return items


def meva_dev_alarms(model: VideoClassifier) -> dict:
    n, seconds = 0, 0.0
    for v in meva_clips("dev_seen"):
        t, w = load_windows(WIN / "meva_dev" / v.stem)
        if len(t):
            n += len(alarm_times(t, predict(model, w), 0.5, max_gap=1.05))
            seconds += float(t[-1] - t[0] + 2.0)
    return {"alarms": n, "hours": round(seconds / 3600, 3), "per_hour": round(n / max(seconds / 3600, 1e-9), 2)}


def cmd_run(task: str, name: str, use_hmdb: bool) -> None:
    run = f"video_{task}_{name}{'_hmdb' if use_hmdb else ''}"
    state_file = data_dir() / "runs" / "video" / f"{run}.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(state_file.read_text()) if state_file.exists() else {"folds": {}}
    extra = meva_neg_items() + (hmdb_items(task) if use_hmdb else [])
    t0 = time.time()
    progress_log.update(run, "running", notes=f"5 folds + final; extra windows {len(extra)}")
    if task == "fight":
        paths, labels, fold = fight_clips()
        wins = {p.stem: load_windows(WIN / "fight" / p.stem) for p in paths}
        for k in range(5):
            if str(k) in state["folds"]:
                continue
            items = [(w[j], int(labels[i])) for i, p in enumerate(paths) if fold[i] != k
                     for w in [wins[p.stem][1]] for j in range(len(w))] + extra
            model = train(name, items)
            scores = {p.stem: float(predict(model, wins[p.stem][1]).mean()) if len(wins[p.stem][0]) else 0.0
                      for i, p in enumerate(paths) if fold[i] == k}
            state["folds"][str(k)] = scores
            state_file.write_text(json.dumps(state))
            del model
            torch.cuda.empty_cache()
            progress_log.update(run, "running", f"fold {k + 1}/5", notes=f"{(time.time() - t0) / 3600:.2f} h")
        score = {s: v for f in state["folds"].values() for s, v in f.items()}
        pred = np.array([int(score[p.stem] >= 0.5) for p in paths])
        state["cv"] = prf(labels, pred)
        all_items = [(w[j], int(labels[i])) for i, p in enumerate(paths) for w in [wins[p.stem][1]] for j in range(len(w))]
    else:
        falls = fall_clips()
        actors = sorted({c["actor"] for c in falls})
        wins = {fall_key(c): load_windows(WIN / "caucafall" / fall_key(c)) for c in falls}

        def items_of(clips):
            out = []
            for c in clips:
                t, w = wins[fall_key(c)]
                out += [(w[j], int(lab)) for j, lab in enumerate(fall_window_labels(t, c["onset"]))]
            return out

        for k, held in enumerate([actors[i::5] for i in range(5)]):
            if str(k) in state["folds"]:
                continue
            model = train(name, items_of([c for c in falls if c["actor"] not in held]) + extra)
            fired = {}
            for c in (c for c in falls if c["actor"] in held):
                t, w = wins[fall_key(c)]
                fired[fall_key(c)] = bool(fall_clip_fired(c, t, predict(model, w)))
            state["folds"][str(k)] = fired
            state_file.write_text(json.dumps(state))
            del model
            torch.cuda.empty_cache()
            progress_log.update(run, "running", f"fold {k + 1}/5", notes=f"{(time.time() - t0) / 3600:.2f} h")
        fired = {key: v for f in state["folds"].values() for key, v in f.items()}
        pos = [c for c in falls if c["positive"]]
        state["cv"] = {"falls_found": f"{sum(fired[fall_key(c)] for c in pos)}/{len(pos)}",
                       "recall": round(sum(fired[fall_key(c)] for c in pos) / len(pos), 3),
                       "adl_false": f"{sum(fired[fall_key(c)] for c in falls if not c['positive'])}/{len(falls) - len(pos)}"}
        all_items = items_of(falls)
    if "meva_dev" not in state:
        model = train(name, all_items + extra)
        state["meva_dev"] = meva_dev_alarms(model)
        weights = data_dir() / "weights" / "actions" / f"{run}.pt"
        torch.save(model.state_dict(), weights)  # final dev model (not distributed: non-commercial backbones/data)
        state["weights"] = str(weights)
    state["hours"] = round((time.time() - t0) / 3600, 2)
    state["date"] = datetime.now().isoformat(timespec="seconds")
    state_file.write_text(json.dumps(state, indent=1))
    progress_log.update(run, "done", latest=json.dumps(state["cv"]), best=f"MEVA dev {state['meva_dev']}",
                        notes=f"{state['hours']} h (GPU shared)")
    print(json.dumps({k: v for k, v in state.items() if k != "folds"}, indent=1))


@torch.no_grad()
def cmd_test(run: str, splits: list[str], with_gmdcsa: bool = True) -> None:
    """ONCE, for the model that won on dev: alarms per hour on MEVA test splits (already seen; comparison only).
    Windows every 1 s streamed from the videos (not cached), alarm = 2 consecutive windows >= 0.5, merged."""
    state_file = data_dir() / "runs" / "video" / f"{run}.json"
    state = json.loads(state_file.read_text())
    done_before = set(state.get("test", {}))
    if done_before & (set(splits) | ({"gmdcsa24"} if with_gmdcsa and "_fall_" in run else set())):
        raise SystemExit(f"{run}: {sorted(done_before)} already tested once")
    name = "videomae" if "videomae" in run else run.split("_")[2]
    model = VideoClassifier(name)
    model.load_state_dict(torch.load(state["weights"], map_location="cuda"))
    model.eval()
    out = {}
    for split in splits:
        n, seconds, fired = 0, 0.0, []
        for v in meva_clips(split):
            ts, ws = [], []
            for t, w in windows(v, 1.0):
                ts.append(t)
                ws.append(w)
            if not ts:
                continue
            p = predict(model, np.stack(ws))
            alarms = alarm_times(np.array(ts), p, 0.5, max_gap=1.05)
            fired += [{"clip": v.stem, "t": a} for a in alarms]
            n += len(alarms)
            seconds += ts[-1] - ts[0] + 2.0
        out[split] = {"alarms": n, "hours": round(seconds / 3600, 3), "per_hour": round(n / max(seconds / 3600, 1e-9), 2),
                      "fired": fired}
        log.info("%s %s: %s", run, split, {k: v for k, v in out[split].items() if k != "fired"})
    if "_fall_" in run and with_gmdcsa:  # falls: also the GMDCSA-24 clips (already seen once in batch 2026-11-08)
        clips = fall_clips(test=True)
        fired = {}
        for c in clips:
            ts, ws = [], []
            for t, w in windows(c["path"], 0.5):
                ts.append(t)
                ws.append(w)
            fired[str(c["path"])] = bool(ts) and bool(fall_clip_fired(c, np.array(ts), predict(model, np.stack(ws))))
        pos = [c for c in clips if c["positive"]]
        out["gmdcsa24"] = {"falls_found": f"{sum(fired[str(c['path'])] for c in pos)}/{len(pos)}",
                           "adl_false": f"{sum(fired[str(c['path'])] for c in clips if not c['positive'])}/{len(clips) - len(pos)}"}
        log.info("%s gmdcsa24: %s", run, out["gmdcsa24"])
    state["test"] = state.get("test", {}) | out | {f"date_{'_'.join(splits)}": datetime.now().isoformat(timespec="seconds")}
    state_file.write_text(json.dumps(state, indent=1))
    progress_log.update(f"{run}_test", "done", latest=json.dumps({k: v.get("per_hour", v) for k, v in out.items()}),
                        notes="MEVA test splits, already seen (comparison only), run once")


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["cache", "run", "test"])
    ap.add_argument("--run", help="test: the run name, e.g. video_fight_videomae_hmdb")
    ap.add_argument("--splits", nargs="+", default=["test_unseen", "test_seen_cameras"], help="test: MEVA splits")
    ap.add_argument("--task", choices=["fight", "fall"])
    ap.add_argument("--backbone", default="videomae")
    ap.add_argument("--hmdb", action="store_true")
    args = ap.parse_args()
    if args.cmd == "cache":
        cmd_cache()
    elif args.cmd == "test":
        cmd_test(args.run, args.splits, with_gmdcsa=args.splits == ["test_unseen", "test_seen_cameras"])
    else:
        cmd_run(args.task, args.backbone, args.hmdb)


if __name__ == "__main__":
    main()
