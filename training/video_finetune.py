"""Stage B of task 4: fully fine-tune a pretrained video model for fight or fall, same folds as the GRUs (dev only).

    uv run --no-sync python training/video_finetune.py cache                            # decode windows once (CPU)
    uv run --no-sync python training/video_finetune.py run --task fight --backbone videomae [--hmdb]
    uv run --no-sync python training/video_finetune.py test --run video_fight_videomae_hmdb   # ONCE, the dev winner
    uv run --no-sync python training/video_finetune.py cache_hardneg                           # batch 2026-12 (CPU)
    uv run --no-sync python training/video_finetune.py run --task fall --backbone videomae --hmdb --hardneg

Protocol: configs/eval/accuracy_splits.yaml (amendments 2026-11-10 14:20 and 14:30), fixed before this ran.
Each run trains 5 fold models (scored on their held-out fold) and one model on all dev clips (scored on MEVA dev_seen
for false alarms per hour), then writes one row to docs/training_log.md and a JSON in the logs folder.
Resumable: every finished fold model's scores are stored; a restarted run skips them, and inside a fold the model,
optimizer, schedule and random-number state are saved after every epoch (<run>_ckpt.pt), so a reboot loses at most
the epoch in progress. Every run is logged to MLflow (training/mlflow_setup.py).

Batch 2026-12 (`--hardneg`, configs/eval/batch_2026_12.yaml fall_hardneg): the same recipe plus hard negatives from
cameras unlike the training data: UCF-Crime TRAINING normal videos (one window every 6 s, at most 10 per video) and
the Street Scene TEST sequences (one window every 4 s), all "no fall".

Windows are cached as uint8 arrays (16 x 224 x 224 x 3, ~2.4 MB each) so the 6 trainings of a run do not decode the
videos again. The MEVA dev_labelled hard negatives use one window every 4 s; MEVA dev_seen (the false-alarm check)
one every 1 s, as in Stage A.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
import progress_log
from mlflow_setup import start_run
from video_actions import (Backbone, alarm_times, fall_clip_fired, fall_clips, fall_window_labels, fight_clips,
                           meva_clips, prf, windows)

log = logging.getLogger("video_finetune")
WIN = data_dir() / "cache" / "video_windows"
HMDB = data_dir() / "datasets" / "hmdb51" / "raw"
HMDB_FIGHT = ("punch", "kick", "hit", "push")
HMDB_FALL = ("fall_floor",)
HMDB_NORMAL = ("walk", "sit", "stand", "pick", "turn", "run", "climb_stairs")
UCF = data_dir() / "datasets" / "ucf_crime"
STREET_TEST = data_dir() / "datasets" / "street_scene" / "StreetScene" / "Test"
SEED = 0


# ------------------------------------------------------------------------------------------- window cache
def _paths(out: Path) -> tuple[Path, Path]:
    """(times file, windows file). Plain string concatenation: names like "Subject.10__Fall" or MEVA's
    "...bus.G331" contain dots, and Path.with_suffix would cut them (a first version made clips overwrite each other)."""
    return Path(f"{out}.t.npy"), Path(f"{out}.w.npy")


def cache_video(video: Path, out: Path, stride_s: float, max_windows: int | None = None) -> None:
    """max_windows: keep at most this many windows, evenly spread over the clip (long videos must not dominate)."""
    t_file, w_file = _paths(out)
    if t_file.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    ts, ws = [], []
    for t, w in windows(video, stride_s):
        ts.append(t)
        ws.append(w)
    if max_windows is not None and len(ws) > max_windows:
        keep = np.unique(np.linspace(0, len(ws) - 1, max_windows).round().astype(int))
        ts, ws = [ts[k] for k in keep], [ws[k] for k in keep]
    arr = np.stack(ws) if ws else np.zeros((0, 16, 224, 224, 3), np.uint8)
    np.save(w_file, arr)
    np.save(t_file, np.array(ts))  # written last: it marks the clip as complete


def load_windows(out: Path) -> tuple[np.ndarray, np.ndarray]:
    t_file, w_file = _paths(out)
    return np.load(t_file), np.load(w_file, mmap_mode="r")


class WindowRef:
    """One cached window ([16, 224, 224, 3] uint8) on disk, read only when the training loop asks for it.

    Why not the memory-mapped array itself: training visits every window in a new random order each epoch, and the
    fall training set is ~32 GB. Memory-mapped pages stay in the page cache, which on the shared PC (62 GB, other
    users' programs, the detector's loaders) thrashed: memory pressure rose and systemd-oomd killed the queues on
    2026-12-09. Here each window is read with os.pread and its pages are dropped again at once (POSIX_FADV_DONTNEED):
    the same bytes reach the model, the page cache does not grow. np.asarray(ref) returns the window."""

    __slots__ = ("path", "offset", "shape")

    def __init__(self, path: str, offset: int, shape: tuple[int, ...]) -> None:
        self.path, self.offset, self.shape = path, offset, shape

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        n = int(np.prod(self.shape))
        fd = os.open(self.path, os.O_RDONLY)
        try:
            raw = os.pread(fd, n, self.offset)
            os.posix_fadvise(fd, self.offset, n, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        arr = np.frombuffer(raw, np.uint8).reshape(self.shape)
        return arr.astype(dtype) if dtype is not None else arr


def window_refs(w: np.memmap) -> list[WindowRef]:
    """References to every window of one memory-mapped cache file (no data is read here)."""
    per = int(np.prod(w.shape[1:]))
    return [WindowRef(str(w.filename), int(w.offset) + k * per, tuple(w.shape[1:])) for k in range(len(w))]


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


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def ucf_train_normal() -> list[Path]:
    """The official UCF-Crime TRAINING normal videos (Anomaly_Train.txt), minus any whose bytes equal a TEST video's
    (pre-registered check: the published test list already has duplicates, so train/test duplicates are possible)."""
    names = [line.strip().split("/")[-1] for line in (UCF / "downloads" / "Anomaly_Train.txt").read_text().splitlines()
             if line.startswith("Training_Normal_Videos_Anomaly/")]
    videos = {p.name: p for p in (UCF / "videos").rglob("*.mp4")}
    missing = [n for n in names if n not in videos]
    if missing:
        raise SystemExit(f"{len(missing)} UCF-Crime training normal videos missing (e.g. {missing[0]}): download not finished")
    test_names = {line.split()[0] for line in (UCF / "downloads" / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt")
                  .read_text().splitlines() if line.strip()}
    dup_file = data_dir() / "logs" / "ucf_train_test_duplicates.json"
    if not dup_file.exists():
        test_sizes: dict[int, list[Path]] = {}
        for n in test_names:
            if n in videos:
                test_sizes.setdefault(videos[n].stat().st_size, []).append(videos[n])
        dups = []
        for n in names:  # compare hashes only where the file sizes match
            same = test_sizes.get(videos[n].stat().st_size, [])
            if same and any(_sha256(videos[n]) == _sha256(t) for t in same):
                dups.append(n)
        dup_file.write_text(json.dumps({"date": datetime.now().isoformat(timespec="seconds"), "train_videos": len(names),
                                        "identical_to_a_test_video": dups}, indent=1))
    dups = set(json.loads(dup_file.read_text())["identical_to_a_test_video"])
    return [videos[n] for n in names if n not in dups]


def street_scene_test() -> list[Path]:
    return [d for d in sorted(STREET_TEST.glob("Test*")) if d.is_dir()]


def cmd_cache_hardneg() -> None:
    for v in ucf_train_normal():
        cache_video(v, WIN / "hardneg_ucf" / v.stem, 6.0, max_windows=10)
    for d in street_scene_test():
        cache_video(d, WIN / "hardneg_street" / d.name, 4.0)
    log.info("hard-negative cache complete")


def hardneg_items() -> list[tuple[np.ndarray, int]]:
    items = []
    for out in [WIN / "hardneg_ucf" / v.stem for v in ucf_train_normal()] + \
               [WIN / "hardneg_street" / d.name for d in street_scene_test()]:
        _, w = load_windows(out)
        items += [(r, 0) for r in window_refs(w)]
    return items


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


def train(name: str, items: list[tuple[np.ndarray, int]], epochs: int = 4, batch: int = 4,
          ckpt: Path | None = None, log_as: str | None = None) -> VideoClassifier:
    """items: (window uint8 [16, 224, 224, 3], label). Class-balanced BCE, AdamW, fp16.
    ckpt: file for the per-epoch checkpoint; if it exists, training continues after its epoch (same result as an
    uninterrupted run up to cuDNN nondeterminism). log_as: MLflow metric prefix for the epoch losses."""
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
    first = 0
    if ckpt is not None and ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)  # the optimizer moves its state to the GPU itself
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        first = state["epoch"] + 1
        log.info("resumed from %s after epoch %d", ckpt.name, first)
    def read_batch(idx: np.ndarray) -> np.ndarray:
        return np.stack([np.asarray(items[j][0]) for j in idx])

    reader = ThreadPoolExecutor(1)  # reads the NEXT batch from disk while the GPU works on this one
    for epoch in range(first, epochs):
        order = rng.permutation(len(items))
        losses = []
        batches = [order[i:i + batch] for i in range(0, len(order) - batch + 1, batch)]
        pending = reader.submit(read_batch, batches[0]) if batches else None
        for b, idx in enumerate(batches):
            raw = pending.result()
            if b + 1 < len(batches):
                pending = reader.submit(read_batch, batches[b + 1])
            xb = torch.from_numpy(augment(raw, rng)).cuda()  # augmentation stays here: same random numbers as before
            yb = torch.tensor([float(items[j][1]) for j in idx], device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.detach())  # no float() here: it would wait for the GPU after every step
        if log_as:
            import mlflow

            mean_loss = float(torch.stack(losses).float().mean()) if losses else float("nan")
            mlflow.log_metric(f"{log_as}_loss", mean_loss, step=epoch)
        if ckpt is not None:  # written to a temporary name first: a shutdown during the write keeps the old one
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(), "epoch": epoch}, ckpt.with_suffix(".tmp"))
            ckpt.with_suffix(".tmp").replace(ckpt)
    reader.shutdown()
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
            items += [(r, int(cls in pos)) for r in window_refs(w)]
    return items


def meva_neg_items() -> list[tuple[np.ndarray, int]]:
    items = []
    for v in meva_clips("dev_labelled"):
        _, w = load_windows(WIN / "meva_neg" / v.stem)
        items += [(r, 0) for r in window_refs(w)]
    return items


def meva_dev_alarms(model: VideoClassifier) -> dict:
    n, seconds = 0, 0.0
    for v in meva_clips("dev_seen"):
        t, w = load_windows(WIN / "meva_dev" / v.stem)
        if len(t):
            n += len(alarm_times(t, predict(model, w), 0.5, max_gap=1.05))
            seconds += float(t[-1] - t[0] + 2.0)
    return {"alarms": n, "hours": round(seconds / 3600, 3), "per_hour": round(n / max(seconds / 3600, 1e-9), 2)}


def cmd_run(task: str, name: str, use_hmdb: bool, use_hardneg: bool = False) -> None:
    run = f"video_{task}_{name}{'_hmdb' if use_hmdb else ''}{'_hn' if use_hardneg else ''}"
    state_file = data_dir() / "runs" / "video" / f"{run}.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(state_file.read_text()) if state_file.exists() else {"folds": {}}
    extra = meva_neg_items() + (hmdb_items(task) if use_hmdb else []) + (hardneg_items() if use_hardneg else [])
    ckpt = state_file.with_name(f"{run}_ckpt.pt")  # one at a time: removed when its fold / the final model is done
    start_run(run, state_file.parent / run, {"task": task, "backbone": name, "hmdb": use_hmdb, "hardneg": use_hardneg,
                                             "extra_windows": len(extra), "epochs": 4, "batch": 4, "seed": SEED})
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
            model = train(name, items, ckpt=ckpt, log_as=f"fold{k}")
            ckpt.unlink(missing_ok=True)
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
                out += [(r, int(lab)) for r, lab in zip(window_refs(w), fall_window_labels(t, c["onset"]))]
            return out

        for k, held in enumerate([actors[i::5] for i in range(5)]):
            if str(k) in state["folds"]:
                continue
            model = train(name, items_of([c for c in falls if c["actor"] not in held]) + extra, ckpt=ckpt,
                          log_as=f"fold{k}")
            ckpt.unlink(missing_ok=True)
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
        model = train(name, all_items + extra, ckpt=ckpt, log_as="final")
        state["meva_dev"] = meva_dev_alarms(model)
        weights = data_dir() / "weights" / "actions" / f"{run}.pt"
        torch.save(model.state_dict(), weights)  # final dev model (not distributed: non-commercial backbones/data)
        state["weights"] = str(weights)
        ckpt.unlink(missing_ok=True)
    state["hours"] = round((time.time() - t0) / 3600, 2)
    state["date"] = datetime.now().isoformat(timespec="seconds")
    state_file.write_text(json.dumps(state, indent=1))
    import mlflow

    mlflow.log_metrics({f"cv_{k}": float(v) for k, v in state["cv"].items() if isinstance(v, (int, float))}
                       | {"meva_dev_per_hour": state["meva_dev"]["per_hour"], "hours": state["hours"]})
    mlflow.log_dict(state, "state.json")
    mlflow.end_run()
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
    ap.add_argument("cmd", choices=["cache", "cache_hardneg", "run", "test"])
    ap.add_argument("--run", help="test: the run name, e.g. video_fight_videomae_hmdb")
    ap.add_argument("--splits", nargs="+", default=["test_unseen", "test_seen_cameras"], help="test: MEVA splits")
    ap.add_argument("--task", choices=["fight", "fall"])
    ap.add_argument("--backbone", default="videomae")
    ap.add_argument("--hmdb", action="store_true")
    ap.add_argument("--hardneg", action="store_true", help="batch 2026-12: add the UCF-Crime / Street Scene hard negatives")
    args = ap.parse_args()
    if args.cmd == "cache":
        cmd_cache()
    elif args.cmd == "cache_hardneg":
        cmd_cache_hardneg()
    elif args.cmd == "test":
        cmd_test(args.run, args.splits, with_gmdcsa=args.splits == ["test_unseen", "test_seen_cameras"])
    else:
        cmd_run(args.task, args.backbone, args.hmdb, args.hardneg)


if __name__ == "__main__":
    main()
