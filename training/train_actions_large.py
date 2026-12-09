"""Task 2 of batch 2026-12: ONE larger video model for fall / fight / climb / none (configs/eval/batch_2026_12.yaml,
actions_large). Everything here was fixed in that file before this script first ran.

    uv run --no-sync python training/train_actions_large.py index      # list the training / val videos (CPU)
    uv run --no-sync python training/train_actions_large.py prep       # decode them once into the frame store (CPU)
    uv run --no-sync python training/train_actions_large.py probe      # pick the backbone that fits (GPU, minutes)
    uv run --no-sync python training/train_actions_large.py train      # train; resumable after every epoch (GPU, days)
    uv run --no-sync python training/train_actions_large.py register   # make the best epoch scorable by video_score.py

How it works, in plain words:
- FRAME STORE. Every training video is decoded ONCE at 8 frames per second, each frame squeezed to 256x256 (the
  whole picture, as the live system squeezes it to 224x224) and kept as JPEG bytes in one raw file per video
  (<data>/cache/frames8/<id>.jpgs) plus a small index (<id>.idx.npz: frame times and byte offsets). The home disk is a
  spinning HDD: one compact file per video reads far faster than thousands of loose files, and 16-frame JPEG windows
  decode in a few milliseconds on the CPU workers. A window reads ONLY its 16 frames' bytes (os.pread at the indexed
  offsets) and the decoder streams frames to the file: nothing holds a whole video in memory. (The first version kept
  the bytes inside an .npz, which numpy cannot memory-map, so every access loaded the whole video; together with the
  other jobs that pushed the shared PC into memory pressure and systemd-oomd killed everything on 2026-12-09 05:47.)
- WINDOWS. A training example is 16 consecutive stored frames (2 s) ending at time t, with the class of what happens
  in it. Each epoch draws NEW random end times per video (a fixed number per video, so a 2-hour normal video does
  not drown a 3-second fall clip), then applies the pre-registered augmentation (random resized crop, flip, colour
  jitter, sometimes grey, sometimes every 2nd frame = a 4 s window).
- MODEL. VideoMAE (Kinetics-400 weights) with a new 4-way head; class-weighted cross-entropy (inverse frequency of
  the epoch's draws, capped at 10), noisy labels (UCF-Crime video-level) at half weight. fp16 and gradient
  checkpointing so the large model fits next to other jobs.
- STOPPING. After every epoch the model scores fixed val windows (one per second); the metric is the mean of the
  fall, fight and climb average precision. Best epoch kept; stop after 4 epochs without improvement or at 30.
- RESUMING. A checkpoint (model, optimizer, schedule, scaler, random state, epoch, best so far) is written after
  every epoch; the queue restarts the job after a crash or reboot and it continues from there.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from homeguard.config import CONFIG_DIR, data_dir, load_yaml
from homeguard.logging_setup import setup_logging

sys.path.insert(0, str(Path(__file__).parent))
import progress_log  # noqa: E402
from mlflow_setup import start_run  # noqa: E402
from video_actions import FPS, T, fall_clips, fight_clips, frames_of, meva_clips  # noqa: E402

log = logging.getLogger("actions_large")
CLASSES = ["none", "fall", "fight", "climb"]
STORE = data_dir() / "cache" / "frames8"
RUN = data_dir() / "runs" / "actions_large"
STORE_SIZE = 256           # stored frame size; training crops from it, val / test use the whole frame
SIZE = 224                 # model input, as at run time
SEED = 0
MAX_EPOCHS, PATIENCE = 30, 4
BACKBONES = {"large": "MCG-NJU/videomae-large-finetuned-kinetics", "base": "MCG-NJU/videomae-base-finetuned-kinetics"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DS = data_dir() / "datasets"
HMDB = DS / "hmdb51" / "raw"
HMDB_CLASS = {"fall_floor": "fall", "punch": "fight", "kick": "fight", "hit": "fight", "push": "fight",
              "climb": "climb", "walk": "none", "sit": "none", "pick": "none", "turn": "none", "run": "none",
              "stand": "none", "climb_stairs": "none", "pullup": "none", "jump": "none", "handstand": "none"}
HMDB_NO_TEST = {"climb", "stand", "climb_stairs", "pullup", "jump", "handstand"}  # their split-1 TEST is held out
UCF_TRAIN_CLASS = {"Fighting": ("fight", 0.5), "Assault": ("fight", 0.5), "Training_Normal_Videos_Anomaly": ("none", 1.0),
                   "Burglary": ("none", 0.5), "Stealing": ("none", 0.5), "Shoplifting": ("none", 0.5),
                   "Vandalism": ("none", 0.5), "Arson": ("none", 0.5)}
VAL_ACTORS = {"Subject.9", "Subject.4"}  # CAUCAFall: the two smallest hash_pct(actor) (batch_2026_12.yaml)
GMDCSA_TRAIN_SUBJECTS = {"Subject 1", "Subject 2"}


def hash_pct(key: str) -> int:
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 100


# ------------------------------------------------------------------------------------------------- index
@dataclass
class Source:
    """One training video and how to draw windows from it. draws: (lo, hi, class, n): each epoch, n window END
    times are drawn uniformly in [lo, hi] (seconds) and labelled class. hi = None means 'to the end of the clip'."""
    key: str
    path: str
    split: str                                   # train | val
    weight: float = 1.0                          # loss weight (0.5 = video-level label, noisy)
    draws: list = field(default_factory=list)
    group: str = ""                              # for the report: which dataset / class it came from


def _whole(key: str, path: Path, cls: str, split: str, n: int, weight: float = 1.0, group: str = "") -> Source:
    return Source(key, str(path), split, weight, [((T - 1) / FPS, None, cls, n)], group)


def build_index() -> list[Source]:
    out: list[Source] = []
    # Falls with an onset: windows ending between the onset and 1.5 s later are "fall" (as the shipped fall model was
    # trained); windows far from it are "none"; the half second around it is left out (half a fall).
    for c in fall_clips():                                       # CAUCAFall, onsets estimated as for the fall GRU
        split = "val" if c["actor"] in VAL_ACTORS else "train"
        key = f"caucafall/{c['actor']}/{c['path'].parent.name}"
        out.append(_fall_source(key, c, split, "caucafall"))
    for c in fall_clips(test=True):                              # GMDCSA-24: subjects 1-2 only (3-4 = TEST)
        if c["actor"] not in GMDCSA_TRAIN_SUBJECTS:
            continue
        rel = f"{c['actor']}/{c['path'].parent.name}/{c['path'].name}"
        out.append(_fall_source(f"gmdcsa24/{rel}", c, "val" if hash_pct(rel) < 10 else "train", "gmdcsa24"))
    for cls, label in HMDB_CLASS.items():
        held = set()
        if cls in HMDB_NO_TEST:
            for line in (HMDB / "testTrainMulti_7030_splits" / f"{cls}_test_split1.txt").read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == "2":
                    held.add(parts[0])
        for v in sorted((HMDB / cls).glob("*.avi")):
            if v.name in held:
                continue
            key = f"hmdb51/{cls}/{v.name}"
            out.append(_whole(key, v, label, "val" if hash_pct(key) < 10 else "train", 3, group=f"hmdb51/{cls}"))
    paths, labels, _ = fight_clips()                             # Surveillance Camera Fight
    for p, y in zip(paths, labels):
        key = f"surv_fight/{p.name}"
        out.append(_whole(key, p, "fight" if y else "none", "val" if hash_pct(key) < 10 else "train", 4,
                          group="surv_fight/" + ("fight" if y else "noFight")))
    videos = {p.name: p for p in (DS / "ucf_crime" / "videos").rglob("*.mp4")}
    dups = set(json.loads((data_dir() / "logs" / "ucf_train_test_duplicates.json").read_text())["identical_to_a_test_video"])
    for line in (DS / "ucf_crime" / "downloads" / "Anomaly_Train.txt").read_text().splitlines():
        cat, name = line.strip().split("/")[0], line.strip().split("/")[-1]
        if cat not in UCF_TRAIN_CLASS or name in dups:
            continue
        label, weight = UCF_TRAIN_CLASS[cat]
        key = f"ucf_crime/{name}"
        n = 12 if label == "fight" else 6                        # long videos: a few windows each per epoch
        out.append(_whole(key, videos[name], label, "val" if hash_pct(key) < 10 else "train", n, weight, f"ucf/{cat}"))
    for d in sorted((DS / "street_scene" / "StreetScene" / "Test").glob("Test*")):
        key = f"street_scene/{d.name}"
        out.append(_whole(key, d, "none", "val" if hash_pct(key) < 10 else "train", 10, group="street_scene_test"))
    for v in meva_clips("dev_labelled"):
        key = f"meva/{v.name}"
        out.append(_whole(key, v, "none", "val" if hash_pct(key) < 10 else "train", 10, group="meva_dev_labelled"))
    return out


def _fall_source(key: str, c: dict, split: str, group: str) -> Source:
    if not c["positive"]:
        return _whole(key, c["path"], "none", split, 3, group=f"{group}/adl")
    o = float(c["onset"])
    draws = [(o, o + 1.5, "fall", 4), ((T - 1) / FPS, o - 0.5, "none", 1), (o + 2.5, None, "none", 1)]
    return Source(key, str(c["path"]), split, 1.0, draws, f"{group}/fall")


# ------------------------------------------------------------------------------------------------- frame store
def store_file(key: str) -> Path:
    """The index file; it is written LAST, so its existence means the video is completely stored."""
    return STORE / f"{hashlib.sha1(key.encode()).hexdigest()[:20]}.idx.npz"


def bytes_file(key: str) -> Path:
    return STORE / f"{hashlib.sha1(key.encode()).hexdigest()[:20]}.jpgs"


def old_store_file(key: str) -> Path:
    """Layout of the first version (JPEG bytes inside one .npz), converted by `prep`."""
    return STORE / f"{hashlib.sha1(key.encode()).hexdigest()[:20]}.npz"


def write_index(key: str, ts: list[float], offsets: list[int]) -> None:
    tmp = store_file(key).with_name(store_file(key).name + ".part.npz")
    np.savez(tmp, t=np.array(ts, np.float64), offsets=np.array(offsets, np.int64), key=key)
    tmp.rename(store_file(key))


def convert_old(key: str) -> None:
    """Old .npz -> .jpgs + .idx.npz (one video in memory at a time, in a worker), then the old file is deleted."""
    d = np.load(old_store_file(key))
    part = bytes_file(key).with_suffix(".jpgs.part")
    part.write_bytes(d["data"].tobytes())
    part.rename(bytes_file(key))
    write_index(key, list(d["t"]), list(d["offsets"]))
    old_store_file(key).unlink()


def store_video(args: tuple[str, str]) -> str:
    """Decode one video at 8 fps (the same sampling as video_actions.windows) into JPEG frames, 256x256."""
    key, path = args
    if store_file(key).exists():
        return key
    if old_store_file(key).exists():
        convert_old(key)
        return key
    ts, offsets = [], [0]
    next_sample = 0.0
    part = bytes_file(key).with_suffix(".jpgs.part")
    with part.open("wb") as out:  # each JPEG goes straight to disk; only the times and offsets stay in memory
        for t, frame in frames_of(Path(path)):
            if t + 1e-6 < next_sample:
                continue
            next_sample += 1.0 / FPS
            small = cv2.resize(frame, (STORE_SIZE, STORE_SIZE), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                out.write(buf.tobytes())
                ts.append(t)
                offsets.append(offsets[-1] + len(buf))
    part.rename(bytes_file(key))
    write_index(key, ts, offsets)  # last: marks the video as complete
    return key


class FrameStore:
    """Read-only access to one stored video. Holds only the index (times, offsets: a few hundred KB for an hour of
    video); the JPEG bytes are read from disk when a window needs them, 16 frames at a time."""

    def __init__(self, key: str) -> None:
        d = np.load(store_file(key))
        self.t, self.offsets, self.path = d["t"], d["offsets"], bytes_file(key)

    def __len__(self) -> int:
        return len(self.t)

    def frames(self, idx: list[int]) -> list[np.ndarray]:
        out = []
        with self.path.open("rb") as f:  # opened per window: thousands of videos would exhaust the open-file limit
            for i in idx:
                raw = os.pread(f.fileno(), int(self.offsets[i + 1] - self.offsets[i]), int(self.offsets[i]))
                out.append(cv2.cvtColor(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
            # Drop the pages again: the store (22+ GB) is read in random order and must not crowd the shared RAM.
            start, end = int(self.offsets[min(idx)]), int(self.offsets[max(idx) + 1])
            os.posix_fadvise(f.fileno(), start, end - start, os.POSIX_FADV_DONTNEED)
        return out

    def frame(self, i: int) -> np.ndarray:
        return self.frames([i])[0]

    def window(self, t_end: float, step: int = 1) -> np.ndarray | None:
        """16 frames, every `step`-th stored frame, the last one at or before t_end; None if the clip is too short."""
        last = int(np.searchsorted(self.t, t_end + 1e-6)) - 1
        first = last - step * (T - 1)
        if first < 0:
            return None
        return np.stack(self.frames(list(range(first, last + 1, step))))


# ------------------------------------------------------------------------------------------------- data
def augment(win: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The pre-registered augmentation, the same for all 16 frames of a window: random resized crop (scale 0.6-1.0
    of the frame, aspect 3/4-4/3) to 224, flip, brightness / contrast / saturation x0.7-1.3, grey with p 0.1."""
    h, w = win.shape[1:3]
    scale, aspect = rng.uniform(0.6, 1.0), np.exp(rng.uniform(np.log(3 / 4), np.log(4 / 3)))
    cw = int(min(w, round(np.sqrt(scale * aspect) * w)))
    ch = int(min(h, round(np.sqrt(scale / aspect) * h)))
    x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    out = np.stack([cv2.resize(f[y0:y0 + ch, x0:x0 + cw], (SIZE, SIZE), interpolation=cv2.INTER_AREA) for f in win])
    if rng.random() < 0.5:
        out = out[:, :, ::-1]
    x = out.astype(np.float32)
    x *= rng.uniform(0.7, 1.3)                                                    # brightness
    mean = x.mean()
    x = (x - mean) * rng.uniform(0.7, 1.3) + mean                                 # contrast
    grey = x.mean(axis=3, keepdims=True)
    x = (x - grey) * (0.0 if rng.random() < 0.1 else rng.uniform(0.7, 1.3)) + grey  # saturation, or grey
    return np.clip(x, 0, 255).astype(np.uint8)


def whole_frame(win: np.ndarray) -> np.ndarray:
    """Val / test input: the whole stored frame resized to 224 (what the live system feeds)."""
    return np.stack([cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for f in win])


class WindowSet(torch.utils.data.Dataset):
    """items: (source key, window end time, class index, loss weight, train?)."""

    def __init__(self, items: list[tuple], seed: int) -> None:
        self.items, self.seed = items, seed
        self._stores: dict[str, FrameStore] = {}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        key, t_end, cls, weight, train = self.items[i]
        store = self._stores.get(key)
        if store is None:
            store = self._stores[key] = FrameStore(key)
        rng = np.random.default_rng((self.seed, i))
        step = 2 if (train and rng.random() < 0.2) else 1                         # sometimes a 4 s window
        win = store.window(t_end, step) if step == 2 else None
        if win is None:
            win = store.window(t_end, 1)
        if win is None:                                                          # shorter than 2 s: pad by repeating
            frames = [store.frame(k) for k in range(len(store))] or [np.zeros((STORE_SIZE, STORE_SIZE, 3), np.uint8)]
            win = np.stack((frames * T)[:T])
        x = augment(win, rng) if train else whole_frame(win)
        return torch.from_numpy(np.ascontiguousarray(x)), cls, float(weight)


def epoch_draws(sources: list[Source], epoch: int) -> list[tuple]:
    """New random window end times for every training video (seeded by the epoch, so a resumed epoch is the same)."""
    rng = np.random.default_rng((SEED, epoch))
    items = []
    for s in sources:
        if s.split != "train":
            continue
        dur = float(FrameStore(s.key).t[-1]) if store_file(s.key).exists() else 0.0
        for lo, hi, cls, n in s.draws:
            hi = dur if hi is None else min(hi, dur)
            lo = min(lo, hi)
            if hi <= 0:
                continue
            for t in rng.uniform(lo, hi, n) if hi > lo else [hi] * n:
                items.append((s.key, float(t), CLASSES.index(cls), s.weight, True))
    return items


def val_items(sources: list[Source], max_per_video: int = 60) -> list[tuple]:
    """Fixed val windows: one per second inside each draw range, at most 60 per video (evenly spread)."""
    items = []
    for s in sources:
        if s.split != "val" or not store_file(s.key).exists():
            continue
        dur = float(FrameStore(s.key).t[-1])
        rows = []
        for lo, hi, cls, _ in s.draws:
            hi = dur if hi is None else min(hi, dur)
            rows += [(s.key, float(t), CLASSES.index(cls), s.weight, False) for t in np.arange(lo, hi + 1e-6, 1.0)]
        if len(rows) > max_per_video:
            rows = [rows[k] for k in np.unique(np.linspace(0, len(rows) - 1, max_per_video).round().astype(int))]
        items += rows
    return items


# ------------------------------------------------------------------------------------------------- model
class Multi(nn.Module):
    """VideoMAE with a new 4-way head. Input: uint8 [B, 16, 224, 224, 3] RGB, as the pipeline buffers frames."""

    def __init__(self, backbone: str, pretrained: bool = True) -> None:
        super().__init__()
        from transformers import VideoMAEConfig, VideoMAEForVideoClassification

        name = BACKBONES[backbone]
        if pretrained:
            self.net = VideoMAEForVideoClassification.from_pretrained(name, num_labels=len(CLASSES),
                                                                      ignore_mismatched_sizes=True)
        else:  # loading a trained checkpoint: only the architecture is needed
            self.net = VideoMAEForVideoClassification(VideoMAEConfig.from_pretrained(name, num_labels=len(CLASSES)))
        self.net.gradient_checkpointing_enable()  # recompute activations in the backward pass: far less memory
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 1, 3, 1, 1), persistent=False)

    def forward(self, x_uint8: torch.Tensor) -> torch.Tensor:
        x = x_uint8.permute(0, 1, 4, 2, 3).float() / 255.0      # B, T, C, H, W
        return self.net(pixel_values=(x - self.mean) / self.std).logits


def load_multi(weights: Path):
    """For training/video_score.py: a function uint8 [B, 16, 224, 224, 3] -> class probabilities [B, 4]."""
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model = Multi(ckpt["backbone"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.eval().cuda()

    @torch.no_grad()
    def run(x):
        with torch.autocast("cuda", dtype=torch.float16):
            return torch.softmax(model(x.cuda()).float(), -1).cpu().numpy()
    return run


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, s)) if y.any() else float("nan")


@torch.no_grad()
def evaluate(model: Multi, loader) -> dict:
    model.eval()
    probs, ys = [], []
    for x, y, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            probs.append(torch.softmax(model(x.cuda(non_blocking=True)).float(), -1).cpu().numpy())
        ys.append(y.numpy())
    model.train()
    p, y = np.concatenate(probs), np.concatenate(ys)
    ap = {c: average_precision(y == k, p[:, k]) for k, c in enumerate(CLASSES) if c != "none"}
    return {"ap": ap, "metric": float(np.nanmean(list(ap.values()))), "windows": int(len(y)),
            "positives": {c: int((y == k).sum()) for k, c in enumerate(CLASSES)}}


# ------------------------------------------------------------------------------------------------- commands
def cmd_index() -> list[Source]:
    sources = build_index()
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "index.json").write_text(json.dumps([asdict(s) for s in sources], indent=0))
    summary: dict[str, dict] = {}
    for s in sources:
        g = summary.setdefault(s.group, {"train": 0, "val": 0})
        g[s.split] += 1
    log.info("index: %d videos; per group: %s", len(sources), json.dumps(summary))
    return sources


def load_index() -> list[Source]:
    return [Source(**d) for d in json.loads((RUN / "index.json").read_text())]


def cmd_prep(workers: int = 20) -> None:
    sources = load_index()
    todo = [(s.key, s.path) for s in sources if not store_file(s.key).exists()]
    n_old = sum(old_store_file(k).exists() for k, _ in todo)
    log.info("frame store: %d of %d videos to do (%d only converted from the first layout)", len(todo), len(sources), n_old)
    STORE.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(store_video, todo, chunksize=1), start=1):
            if k % 100 == 0:
                log.info("frame store: %d / %d", k, len(todo))
    log.info("frame store complete: %s", STORE)


def peak_gb(backbone: str, batch: int) -> float:
    """Peak GPU memory of one training step (fp16, gradient checkpointing, AdamW) at this batch size."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = Multi(backbone).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    x = torch.randint(0, 255, (batch, T, SIZE, SIZE, 3), dtype=torch.uint8, device="cuda")
    for _ in range(2):  # the second step includes the optimizer state
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(x).float().mean()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
    peak = torch.cuda.max_memory_reserved() / 1e9
    del model, opt
    torch.cuda.empty_cache()
    return peak


def cmd_probe() -> dict:
    """Pre-registered: the largest VideoMAE that trains at batch >= 2 within 14 GB; the batch is the largest of
    8 / 4 / 2 that fits."""
    result = {"date": datetime.now().isoformat(timespec="seconds"), "limit_gb": 14.0, "tried": []}
    for backbone in ("large", "base"):
        for batch in (8, 4, 2):
            try:
                gb = peak_gb(backbone, batch)
            except torch.cuda.OutOfMemoryError:
                gb = float("inf")
                torch.cuda.empty_cache()
            result["tried"].append({"backbone": backbone, "batch": batch, "peak_gb": round(gb, 2)})
            log.info("probe %s batch %d: %.2f GB", backbone, batch, gb)
            if gb <= 14.0:
                result["chosen"] = {"backbone": backbone, "batch": batch}
                (RUN / "probe.json").write_text(json.dumps(result, indent=1))
                return result
    raise SystemExit(f"nothing fits: {result}")


def cmd_train(workers: int = 16, accumulate_to: int = 16) -> None:
    probe = json.loads((RUN / "probe.json").read_text())["chosen"]
    backbone, batch = probe["backbone"], probe["batch"]
    accum = max(1, accumulate_to // batch)
    sources = load_index()
    missing = [s.key for s in sources if not store_file(s.key).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} videos not in the frame store yet (run prep): e.g. {missing[0]}")
    ckpt_path, best_path, state_path = RUN / "checkpoint.pt", RUN / "best.pt", RUN / "state.json"
    torch.manual_seed(SEED)
    model = Multi(backbone).cuda()
    head = [p for n, p in model.named_parameters() if n.startswith("net.classifier") or n.startswith("net.fc_norm")]
    body = [p for n, p in model.named_parameters() if not (n.startswith("net.classifier") or n.startswith("net.fc_norm"))]
    opt = torch.optim.AdamW([{"params": body, "lr": 1e-5 if backbone == "large" else 2e-5}, {"params": head, "lr": 5e-4}],
                            weight_decay=0.05)
    steps_per_epoch = max(1, len(epoch_draws(sources, 0)) // (batch * accum))
    total = steps_per_epoch * MAX_EPOCHS
    warm = steps_per_epoch                       # one epoch of linear warm-up, then cosine to zero at epoch 30
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler("cuda")
    state = {"epoch": -1, "best_metric": -1.0, "best_epoch": None, "history": []}
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["torch_rng"])
        state = ck["state"]
        log.info("resumed after epoch %d (best %.4f at epoch %s)", state["epoch"], state["best_metric"], state["best_epoch"])
    start_run("actions_large", RUN, {"backbone": backbone, "batch": batch, "accumulate": accum, "max_epochs": MAX_EPOCHS,
                                     "patience": PATIENCE, "classes": CLASSES, "seed": SEED,
                                     "train_videos": sum(s.split == "train" for s in sources),
                                     "val_videos": sum(s.split == "val" for s in sources)})
    import mlflow

    val = val_items(sources)
    val_loader = torch.utils.data.DataLoader(WindowSet(val, SEED), batch_size=batch * 2, num_workers=workers,
                                             pin_memory=True)
    progress = data_dir() / "logs" / "progress_actions_large.log"
    model.train()
    for epoch in range(state["epoch"] + 1, MAX_EPOCHS):
        if state["best_epoch"] is not None and epoch - state["best_epoch"] > PATIENCE:
            break
        items = epoch_draws(sources, epoch)
        counts = np.bincount([c for _, _, c, _, _ in items], minlength=len(CLASSES)).astype(float)
        cw = counts.sum() / np.maximum(counts, 1) / len(CLASSES)
        cw = np.minimum(cw / cw.min(), 10.0)                                     # inverse frequency, capped at 10
        class_w = torch.tensor(cw, dtype=torch.float32, device="cuda")
        loader = torch.utils.data.DataLoader(WindowSet(items, SEED * 1000 + epoch), batch_size=batch, shuffle=True,
                                             num_workers=workers, pin_memory=True, drop_last=True, persistent_workers=False,
                                             generator=torch.Generator().manual_seed(SEED * 1000 + epoch))
        t0, last_note, losses = time.time(), time.time(), []
        for i, (x, y, w) in enumerate(loader):
            y, w = y.cuda(non_blocking=True), w.float().cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x.cuda(non_blocking=True))
            ce = nn.functional.cross_entropy(logits.float(), y, reduction="none")
            wt = class_w[y] * w
            loss = (ce * wt).sum() / wt.sum()
            scaler.scale(loss / accum).backward()
            losses.append(loss.detach())
            if (i + 1) % accum == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if time.time() - last_note > 300:  # one plain line every 5 minutes, for `tail -f`
                done = (i + 1) / len(loader)
                with progress.open("a") as f:
                    f.write(f"{time.strftime('%Y-%m-%d %H:%M')}  epoch {epoch + 1}/{MAX_EPOCHS}  {100 * done:.0f} %  "
                            f"loss {float(torch.stack(losses[-200:]).mean()):.4f}  epoch ends in "
                            f"~{(time.time() - t0) * (1 - done) / max(done, 1e-9) / 3600:.1f} h\n")
                last_note = time.time()
        ev = evaluate(model, val_loader)
        row = {"epoch": epoch + 1, "train_loss": float(torch.stack(losses).float().mean()), "val": ev,
               "hours": round((time.time() - t0) / 3600, 2), "windows": len(items), "class_weights": cw.round(3).tolist()}
        state["history"].append(row)
        improved = ev["metric"] > state["best_metric"]
        if improved:
            state["best_metric"], state["best_epoch"] = ev["metric"], epoch
            torch.save({"backbone": backbone, "model": model.state_dict(), "epoch": epoch + 1, "val": ev},
                       best_path.with_suffix(".tmp"))
            best_path.with_suffix(".tmp").replace(best_path)
        state["epoch"] = epoch
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "torch_rng": torch.get_rng_state(), "state": state},
                   ckpt_path.with_suffix(".tmp"))
        ckpt_path.with_suffix(".tmp").replace(ckpt_path)          # a shutdown during the write keeps the old one
        state_path.write_text(json.dumps(state, indent=1))
        mlflow.log_metrics({"train_loss": row["train_loss"], "val_metric": ev["metric"], "epoch_hours": row["hours"],
                            "lr_backbone": opt.param_groups[0]["lr"]}
                           | {f"val_ap_{c}": v for c, v in ev["ap"].items()}, step=epoch + 1)
        progress_log.update("actions_large", "running", f"{epoch + 1}/{MAX_EPOCHS}",
                            latest=f"val mean AP {ev['metric']:.4f} " + json.dumps({c: round(v, 3) for c, v in ev['ap'].items()}),
                            best=f"{state['best_metric']:.4f} @ ep {state['best_epoch'] + 1}",
                            notes=f"VideoMAE-{backbone}, batch {batch}x{accum}, {row['hours']} h/epoch (GPU shared)")
        log.info("epoch %d: %s", epoch + 1, json.dumps(row))
    state["finished"] = datetime.now().isoformat(timespec="seconds")
    state_path.write_text(json.dumps(state, indent=1))
    mlflow.log_dict(state, "state.json")
    mlflow.end_run()
    progress_log.update("actions_large", "done", f"{state['epoch'] + 1}/{MAX_EPOCHS}",
                        best=f"val mean AP {state['best_metric']:.4f} @ ep {state['best_epoch'] + 1}",
                        notes=f"VideoMAE-{backbone}; stopped: {'patience' if state['epoch'] + 1 < MAX_EPOCHS else 'all epochs'}")


def cmd_register() -> None:
    """Make the best epoch scorable by training/video_score.py (model name 'actions_large')."""
    reg_file = RUN / "models.json"
    reg = json.loads(reg_file.read_text()) if reg_file.exists() else {}
    reg["actions_large"] = {"weights": str(RUN / "best.pt"), "classes": CLASSES}
    reg_file.write_text(json.dumps(reg, indent=1))
    print(reg)


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["index", "prep", "probe", "train", "register"])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    {"index": cmd_index, "prep": lambda: cmd_prep(args.workers), "probe": cmd_probe,
     "train": lambda: cmd_train(args.workers), "register": cmd_register}[args.cmd]()


if __name__ == "__main__":
    main()
