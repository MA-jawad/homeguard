"""Pretrained video action models vs the shipped fight GRU and fall rule/GRU (accuracy batch, task 4, Stage A).

    uv run --no-sync python training/video_actions.py features --backbone videomae   # cache window features (GPU)
    uv run --no-sync python training/video_actions.py stage_a                        # linear heads, CV, MEVA dev
    uv run --no-sync python training/video_actions.py test --backbone ... --task ... # ONCE, after the dev choice

Protocol: configs/eval/accuracy_splits.yaml (amendment 2026-11-10 14:20), fixed before any of this ran.
- Input: the whole frame resized to 224x224, 2 s windows (16 frames at 8 fps), one window every 0.5 s (MEVA: every 1 s).
- Backbones (Kinetics-400): VideoMAE-base, TimeSformer-base (8 of the 16 frames), torchvision MViT-v2-S. Each gives a
  feature vector per window (what the backbone "sees") and its Kinetics-400 class scores (for the zero-shot check).
- Stage A: the backbone stays frozen; a linear head (logistic regression) is trained on the cached features with exactly
  the GRUs' folds, so the numbers sit next to theirs.

Why whole frames and not person crops: the public fight clips are whole-frame CCTV shots and the fall clips are room
cameras where the person is large, so a whole-frame model matches the training data. On wide outdoor CCTV (MEVA) people
are small in the frame; the false-alarm count there shows what that costs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from homeguard.config import CONFIG_DIR, data_dir
from homeguard.logging_setup import setup_logging

log = logging.getLogger("video_actions")

FPS = 8              # frames per second fed to the models
T = 16               # frames per window (2 s)
SIZE = 224
CACHE = data_dir() / "cache" / "video_actions"
FIGHT_CLIPS = data_dir() / "datasets" / "surv_fight" / "fight-detection-surv-dataset-master"
MEVA = data_dir() / "datasets" / "meva"
SEED = 0
BACKBONES = ("videomae", "timesformer", "mvit")
# Kinetics-400 classes that look like a fight (zero-shot check only).
FIGHT_K400 = ("punching person (boxing)", "wrestling", "slapping", "headbutting", "drop kicking", "side kick",
              "high kick", "sword fighting")


# ----------------------------------------------------------------------------------------------- video -> windows
FOLDER_FPS = 15.0    # Street Scene ships 15 fps JPEG folders instead of video files


def drop_cache(path: Path) -> None:
    """Ask the kernel to forget the cached pages of a file we read once (Linux; elsewhere a no-op).
    Why: twelve decoders reading hours of video filled 37 GB of page cache, and the reclaim it forced on the rest of
    the machine made systemd-oomd kill the detector's training (2026-12-09 22:12). Dropping our own pages as we go
    keeps one-time reads from pushing out other programs' memory."""
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def frames_of(source: Path):
    """Yield (t_seconds, BGR frame) from a video file, or from a folder of numbered JPEG frames (Street Scene), where
    the time comes from the frame's own number so a gap in the numbering keeps its place in time.
    The file's page cache is dropped as it is read (drop_cache)."""
    if source.is_dir():
        files = sorted(source.glob("*.jpg"))
        first = int(files[0].stem) if files else 0
        for f in files:
            frame = cv2.imread(str(f))
            drop_cache(f)
            if frame is not None:
                yield (int(f.stem) - first) / FOLDER_FPS, frame
        return
    cap = cv2.VideoCapture(str(source))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield i / src_fps, frame
            i += 1
            if i % 300 == 0:  # every ~10 s of 30 fps video: the decoder re-reads what it still needs
                drop_cache(source)
    finally:
        cap.release()
        drop_cache(source)


def windows(video: Path, stride_s: float, start_s: float = 0.0, end_s: float | None = None):
    """Yield (t_end_seconds, uint8 array [T, 224, 224, 3] RGB) for windows ending every stride_s seconds.
    `video` may be a video file or a folder of JPEG frames (see frames_of)."""
    frames: list[np.ndarray] = []
    next_sample, next_emit = start_s, start_s + (T - 1) / FPS
    for t, frame in frames_of(video):
        if t + 1e-6 < next_sample:
            continue
        if end_s is not None and t > end_s:
            break
        next_sample += 1.0 / FPS
        frames.append(cv2.cvtColor(cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        frames = frames[-T:]
        if len(frames) == T and t + 1e-6 >= next_emit:
            yield t, np.stack(frames)
            next_emit += stride_s


# ----------------------------------------------------------------------------------------------- backbones
class Backbone:
    """Frozen pretrained video model: window batch -> (features [B, D], Kinetics-400 probabilities [B, 400])."""

    def __init__(self, name: str, device: str = "cuda") -> None:
        self.name, self.device = name, device
        if name == "videomae":
            from transformers import VideoMAEForVideoClassification

            self.model = VideoMAEForVideoClassification.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics")
            self.mean, self.std, self.frames = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), T
            self.labels = [self.model.config.id2label[i] for i in range(400)]
        elif name == "timesformer":
            from transformers import TimesformerForVideoClassification

            self.model = TimesformerForVideoClassification.from_pretrained("facebook/timesformer-base-finetuned-k400")
            self.mean, self.std, self.frames = (0.45, 0.45, 0.45), (0.225, 0.225, 0.225), 8
            self.labels = [self.model.config.id2label[i] for i in range(400)]
        elif name == "mvit":
            from torchvision.models.video import MViT_V2_S_Weights, mvit_v2_s

            weights = MViT_V2_S_Weights.KINETICS400_V1
            self.model = mvit_v2_s(weights=weights)
            self.mean, self.std, self.frames = (0.45, 0.45, 0.45), (0.225, 0.225, 0.225), T
            self.labels = list(weights.meta["categories"])
            self._feat = None
            self.model.head.register_forward_hook(lambda _m, inp, _out: setattr(self, "_feat", inp[0]))
        else:
            raise ValueError(name)
        self.model.eval().to(device)

    def _tensor(self, batch: np.ndarray) -> torch.Tensor:
        x = (batch if isinstance(batch, torch.Tensor) else torch.from_numpy(batch)).to(self.device)  # B, T, H, W, C uint8
        if self.frames != T:
            x = x[:, :: T // self.frames]
        x = x.permute(0, 1, 4, 2, 3).float() / 255.0              # B, T, C, H, W
        mean = torch.tensor(self.mean, device=self.device).view(1, 1, 3, 1, 1)
        std = torch.tensor(self.std, device=self.device).view(1, 1, 3, 1, 1)
        return (x - mean) / std

    @torch.no_grad()
    def __call__(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = self._tensor(batch)
        with torch.autocast("cuda", dtype=torch.float16):
            if self.name == "videomae":
                seq = self.model.videomae(x)[0]
                feat = self.model.fc_norm(seq.mean(1)) if self.model.fc_norm is not None else seq.mean(1)
                logits = self.model.classifier(feat)
            elif self.name == "timesformer":
                feat = self.model.timesformer(x)[0][:, 0]
                logits = self.model.classifier(feat)
            else:
                logits = self.model(x.permute(0, 2, 1, 3, 4))      # torchvision wants B, C, T, H, W
                feat = self._feat
        return feat.float().cpu().numpy(), torch.softmax(logits.float(), -1).cpu().numpy()


def cache_clip(bb: Backbone, video: Path, out: Path, stride_s: float, batch: int = 8) -> dict:
    if out.exists():
        return dict(np.load(out))
    times, feats, probs, buf = [], [], [], []

    def flush():
        f, p = bb(np.stack([w for _, w in buf]))
        times.extend(t for t, _ in buf), feats.append(f), probs.append(p)
        buf.clear()

    for t, w in windows(video, stride_s):
        buf.append((t, w))
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    d = {"t": np.array(times), "feat": np.concatenate(feats) if feats else np.zeros((0, 1)),
         "prob": np.concatenate(probs) if probs else np.zeros((0, 400))}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".part.npz"), **d)
    out.with_suffix(".part.npz").rename(out)
    return d


# ----------------------------------------------------------------------------------------------- datasets
def fight_clips() -> tuple[list[Path], np.ndarray, np.ndarray]:
    """Clips in the GRU's order (sorted pose-cache names) with the GRU's stratified folds (seed 0)."""
    names = sorted(p.stem for p in (data_dir() / "actions" / "pose" / "surv_fight").glob("*.npz"))
    paths = [FIGHT_CLIPS / ("fight" if n.startswith("fi") else "noFight") / f"{n}.mp4" for n in names]
    labels = np.array([1 if n.startswith("fi") else 0 for n in names])
    rng = np.random.default_rng(SEED)
    fold = np.zeros(len(paths), int)
    for label in (0, 1):
        idx = rng.permutation(np.nonzero(labels == label)[0])
        fold[idx] = np.arange(len(idx)) % 5
    return paths, labels, fold


def fall_clips(test: bool = False) -> list[dict]:
    sys.path.insert(0, str(Path(__file__).parent))
    from train_fall_gru import caucafall_onset  # noqa: E402
    from homeguard.recall_real import caucafall_clips, gmdcsa_clips

    out = []
    for c in (gmdcsa_clips() if test else caucafall_clips()):
        if c.rule != "fall":
            continue
        onset = (c.window[0] if test else caucafall_onset(c.path)) if c.positive else None
        out.append({"path": c.path, "positive": c.positive, "onset": onset, "actor": c.path.parent.parent.name})
    return out


def meva_clips(split: str) -> list[Path]:
    splits = yaml.safe_load((CONFIG_DIR / "eval" / "meva_splits.yaml").read_text())
    return [MEVA / Path(item["key"]).name for item in splits[split]]


# ----------------------------------------------------------------------------------------------- heads + scoring
def train_head(x: np.ndarray, y: np.ndarray, epochs: int = 300) -> tuple:
    """Logistic regression with balanced classes and L2, on standardised features (full batch, Adam)."""
    mu, sd = x.mean(0), x.std(0) + 1e-6
    xt = torch.from_numpy((x - mu) / sd).float()
    yt = torch.from_numpy(y.astype(np.float32))
    torch.manual_seed(SEED)
    lin = torch.nn.Linear(x.shape[1], 1)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-3)
    pos_w = torch.tensor(max((y == 0).sum() / max((y == 1).sum(), 1), 1e-3))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    for _ in range(epochs):
        opt.zero_grad()
        loss_fn(lin(xt).squeeze(1), yt).backward()
        opt.step()
    return lin, mu, sd


def head_probs(head: tuple, x: np.ndarray) -> np.ndarray:
    lin, mu, sd = head
    if len(x) == 0:
        return np.zeros(0)
    with torch.no_grad():
        return torch.sigmoid(lin(torch.from_numpy((x - mu) / sd).float()).squeeze(1)).numpy()


def alarm_times(t: np.ndarray, p: np.ndarray, thr: float, max_gap: float) -> list[float]:
    """Start times of alarms: 2 consecutive windows >= thr, merged while they keep firing."""
    out, prev_hit, in_alarm = [], None, False
    for ti, pi in zip(t, p):
        hit = pi >= thr
        if hit and prev_hit is not None and ti - prev_hit <= max_gap:
            if not in_alarm:
                out.append(float(ti))
            in_alarm = True
        elif not hit:
            in_alarm = False
        prev_hit = ti if hit else None
    return out


def prf(y: np.ndarray, pred: np.ndarray) -> dict:
    tp, fp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / max(p + r, 1e-9), 3),
            "tp": tp, "fp": fp, "fn": fn}


def fall_window_labels(t: np.ndarray, onset: float | None) -> np.ndarray:
    return np.array([int(onset is not None and te - 1.5 <= onset <= te) for te in t])


def fall_clip_fired(c: dict, t: np.ndarray, p: np.ndarray, thr: float = 0.5) -> bool:
    alarms = alarm_times(t, p, thr, max_gap=0.55)
    if c["positive"]:
        return any(c["onset"] - 1.0 <= a <= c["onset"] + 3.0 for a in alarms)
    return bool(alarms)


def meva_alarms_per_hour(name: str, head: tuple, split: str = "dev_seen") -> dict:
    n, seconds = 0, 0.0
    for v in meva_clips(split):
        d = dict(np.load(CACHE / name / "meva" / f"{v.stem}.npz"))
        if len(d["t"]):
            n += len(alarm_times(d["t"], head_probs(head, d["feat"]), 0.5, max_gap=1.05))
            seconds += float(d["t"][-1] - d["t"][0] + 2.0)
    return {"alarms": n, "hours": round(seconds / 3600, 3), "per_hour": round(n / max(seconds / 3600, 1e-9), 2)}


# ----------------------------------------------------------------------------------------------- commands
def cmd_features(name: str, sets: list[str]) -> None:
    bb = Backbone(name)
    (CACHE / name).mkdir(parents=True, exist_ok=True)
    (CACHE / name / "labels.json").write_text(json.dumps(bb.labels))  # Kinetics class names, for the zero-shot check
    t0 = datetime.now()
    if "fight" in sets:
        for p in fight_clips()[0]:
            cache_clip(bb, p, CACHE / name / "fight" / f"{p.stem}.npz", stride_s=0.5)
        log.info("%s fight done", name)
    if "fall" in sets:
        for c in fall_clips():
            cache_clip(bb, c["path"], CACHE / name / "caucafall" / f"{c['actor']}__{c['path'].parent.name}.npz", 0.5)
        log.info("%s fall done", name)
    if "meva" in sets:
        for v in meva_clips("dev_seen"):
            cache_clip(bb, v, CACHE / name / "meva" / f"{v.stem}.npz", stride_s=1.0)
        log.info("%s meva dev done", name)
    log.info("%s features in %s (GPU shared with training jobs)", name, datetime.now() - t0)


def fall_key(c: dict) -> str:
    return f"{c['actor']}__{c['path'].parent.name}"


def cmd_stage_a() -> dict:
    result = {"date": datetime.now().isoformat(timespec="seconds"), "protocol": "accuracy_splits.yaml 2026-11-10 14:20"}
    paths, labels, fold = fight_clips()
    falls = fall_clips()
    actors = sorted({c["actor"] for c in falls})
    for name in BACKBONES:
        if not all((CACHE / name / "meva" / f"{v.stem}.npz").exists() for v in meva_clips("dev_seen")):
            log.warning("%s: features not complete yet, skipped", name)
            continue
        fd = [dict(np.load(CACHE / name / "fight" / f"{p.stem}.npz")) for p in paths]
        # Zero-shot: sum of the Kinetics fight-like class probabilities, mean over the clip; threshold-free AUC.
        bb_labels = json.loads((CACHE / name / "labels.json").read_text())
        fight_idx = [i for i, lab in enumerate(bb_labels) if lab in FIGHT_K400]
        zs = np.array([d["prob"][:, fight_idx].sum(1).mean() if len(d["t"]) else 0.0 for d in fd])
        order = np.argsort(-zs)
        ranks = np.empty(len(zs))
        ranks[order] = np.arange(len(zs))
        pos = labels == 1
        auc = 1.0 - (ranks[pos].mean() - (pos.sum() - 1) / 2) / (~pos).sum()
        # Linear head, GRU folds.
        pred = np.zeros(len(paths), int)
        for k in range(5):
            tr = [i for i in range(len(paths)) if fold[i] != k and len(fd[i]["t"])]
            x = np.concatenate([fd[i]["feat"] for i in tr])
            y = np.concatenate([np.full(len(fd[i]["t"]), labels[i]) for i in tr])
            head = train_head(x, y)
            for i in np.nonzero(fold == k)[0]:
                pred[i] = int(len(fd[i]["t"]) > 0 and head_probs(head, fd[i]["feat"]).mean() >= 0.5)
        x_all = np.concatenate([d["feat"] for d in fd if len(d["t"])])
        y_all = np.concatenate([np.full(len(d["t"]), labels[i]) for i, d in enumerate(fd) if len(d["t"])])
        fight_meva = meva_alarms_per_hour(name, train_head(x_all, y_all))
        # Falls: folds by actor.
        cd = {fall_key(c): dict(np.load(CACHE / name / "caucafall" / f"{fall_key(c)}.npz")) for c in falls}
        found = false = 0
        for held in [actors[i::5] for i in range(5)]:
            tr = [c for c in falls if c["actor"] not in held]
            x = np.concatenate([cd[fall_key(c)]["feat"] for c in tr])
            y = np.concatenate([fall_window_labels(cd[fall_key(c)]["t"], c["onset"]) for c in tr])
            head = train_head(x, y)
            for c in (c for c in falls if c["actor"] in held):
                d = cd[fall_key(c)]
                fired = fall_clip_fired(c, d["t"], head_probs(head, d["feat"]))
                found += fired and c["positive"]
                false += fired and not c["positive"]
        x = np.concatenate([cd[fall_key(c)]["feat"] for c in falls])
        y = np.concatenate([fall_window_labels(cd[fall_key(c)]["t"], c["onset"]) for c in falls])
        fall_meva = meva_alarms_per_hour(name, train_head(x, y))
        n_pos = sum(c["positive"] for c in falls)
        result[name] = {
            "fight_zero_shot_auc": round(float(auc), 3),
            "fight_cv_linear": prf(labels, pred),
            "fight_meva_dev": fight_meva,
            "fall_cv_linear": {"falls_found": f"{found}/{n_pos}", "recall": round(found / n_pos, 3),
                               "adl_false": f"{false}/{len(falls) - n_pos}"},
            "fall_meva_dev": fall_meva,
        }
        log.info("%s: %s", name, json.dumps(result[name]))
    out = data_dir() / "logs" / f"video_actions_stage_a_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))
    return result


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["features", "stage_a"])
    ap.add_argument("--backbone", choices=BACKBONES)
    ap.add_argument("--sets", nargs="+", default=["fight", "fall", "meva"])
    args = ap.parse_args()
    if args.cmd == "features":
        cmd_features(args.backbone, args.sets)
    else:
        cmd_stage_a()


if __name__ == "__main__":
    main()
