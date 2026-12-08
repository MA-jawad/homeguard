"""Score video action models on the held-out sets of batch 2026-12 (configs/eval/batch_2026_12.yaml).

    uv run --no-sync python training/video_score.py score --model fall_base --sets ucf_normal_test street_scene_train meva_seen gmdcsa24
    uv run --no-sync python training/video_score.py report --model fall_base fall_hn

What it does: every clip of a set is cut into 2 s windows (16 frames at 8 fps, whole frame -> 224x224) ending every
0.5 s, exactly as the pipeline feeds its video models, and every class probability of every window is saved:
<data>/runs/video_scores/<model>/<set>/<clip>.npz (t = window end times, p = [windows, classes]). A restart skips the
saved clips. `report` then counts alarms from those files with the pipeline's own firing rule (two consecutive
windows >= 0.5, training/video_actions.py alarm_times), so counting needs no GPU and two models are compared on
exactly the same windows.

Why not cache the windows themselves: 15 h of footage at 2 windows a second is ~100k windows of 2.4 MB (~260 GB).
Decoding again for the second model costs CPU time only, and 36 CPU threads decode in parallel (DataLoader workers).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from homeguard.config import CONFIG_DIR, data_dir
from homeguard.logging_setup import setup_logging

sys.path.insert(0, str(Path(__file__).parent))
from video_actions import alarm_times, fall_clip_fired, fall_clips, meva_clips, windows  # noqa: E402

log = logging.getLogger("video_score")
OUT = data_dir() / "runs" / "video_scores"
STRIDE_S = 0.5          # the pipeline scores a window every 0.5 s (src/homeguard/vision/video_actions.py)
THRESHOLD = 0.5
WEIGHTS = data_dir() / "weights" / "actions"

# name -> (kind, weights file, class names). "binary": the 1-logit VideoClassifier of training/video_finetune.py.
# "multi": the 4-way classifier of training/train_actions_large.py (added by that script's registry below).
MODELS: dict[str, tuple[str, Path, list[str]]] = {
    "fall_base": ("binary", WEIGHTS / "video_fall_videomae_hmdb.pt", ["fall"]),
    "fall_hn": ("binary", WEIGHTS / "video_fall_videomae_hmdb_hn.pt", ["fall"]),
    "fight_base": ("binary", WEIGHTS / "video_fight_videomae_hmdb.pt", ["fight"]),
}
MULTI_REGISTRY = data_dir() / "runs" / "actions_large" / "models.json"  # written by train_actions_large.py


def all_models() -> dict:
    models = dict(MODELS)
    if MULTI_REGISTRY.exists():
        for name, item in json.loads(MULTI_REGISTRY.read_text()).items():
            models[name] = ("multi", Path(item["weights"]), item["classes"])
    return models


# ------------------------------------------------------------------------------------------------- held-out sets
def _ucf_test_lines() -> list[list[str]]:
    path = data_dir() / "datasets" / "ucf_crime" / "downloads" / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"
    return [f for f in (line.split() for line in path.read_text().splitlines()) if len(f) >= 6]


def _ucf_videos() -> dict[str, Path]:
    return {p.name: p for p in (data_dir() / "datasets" / "ucf_crime" / "videos").rglob("*.mp4")}


def set_items(name: str) -> list[dict]:
    """Items {id, path, ...} of one held-out set. Ids are file / folder names (unique within a set)."""
    if name == "ucf_normal_test":
        videos = _ucf_videos()
        return [{"id": f[0], "path": videos[f[0]]} for f in _ucf_test_lines() if f[1] == "Normal"]
    if name == "ucf_fight_test":  # task 2: official test Fighting + Assault with the annotated windows (frames)
        import cv2

        videos, items = _ucf_videos(), []
        for f in _ucf_test_lines():
            if f[1] in ("Fighting", "Assault"):
                fps = cv2.VideoCapture(str(videos[f[0]])).get(cv2.CAP_PROP_FPS) or 30.0
                wins = [(int(a) / fps - 2.0, int(b) / fps + 5.0) for a, b in ((f[2], f[3]), (f[4], f[5])) if int(a) >= 0]
                items.append({"id": f[0], "path": videos[f[0]], "category": f[1], "windows": wins})
        return items
    if name == "street_scene_train":
        root = data_dir() / "datasets" / "street_scene" / "StreetScene" / "Train"
        return [{"id": d.name, "path": d} for d in sorted(root.glob("Train*")) if d.is_dir()]
    if name == "meva_seen":
        return [{"id": p.stem, "path": p} for s in ("test_unseen", "test_seen_cameras", "fresh") for p in meva_clips(s)]
    if name == "gmdcsa24":
        return [{"id": f"{c['actor']}/{c['path'].parent.name}/{c['path'].name}", "path": c["path"],
                 "positive": c["positive"], "onset": c["onset"], "subject": c["actor"]} for c in fall_clips(test=True)]
    if name == "hmdb_climb_test":  # task 2: HMDB-51 split-1 TEST (label 2) of climb and its look-alikes
        cfg = yaml.safe_load((CONFIG_DIR / "eval" / "real_video_splits.yaml").read_text())["climbing_hmdb51"]
        root = data_dir() / "datasets" / "hmdb51" / "raw"
        items = []
        for cls in [cfg["events"]] + list(cfg["look_alikes"]):
            for line in (root / "testTrainMulti_7030_splits" / f"{cls}_test_split1.txt").read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == "2":
                    items.append({"id": f"{cls}/{parts[0]}", "path": root / cls / parts[0], "group": cls})
        return items
    raise SystemExit(f"unknown set {name}")


def _file_name(item_id: str) -> str:
    """A flat, safe file name for a clip id (ids may contain '/' and spaces)."""
    return hashlib.sha1(item_id.encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------- scoring
class _Windows(torch.utils.data.IterableDataset):
    """Yields (item index, t, window) for each clip, then (item index, -1.0, None) when the clip is finished.
    Each DataLoader worker takes every n-th clip, so clips are decoded in parallel."""

    def __init__(self, items: list[dict]) -> None:
        self.items = items

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, n = (info.id, info.num_workers) if info else (0, 1)
        for i in range(wid, len(self.items), n):
            try:
                for t, w in windows(Path(self.items[i]["path"]), STRIDE_S):
                    yield i, float(t), w
            except Exception as exc:  # a broken video must not stop a multi-hour scoring job
                log.warning("decode failed for %s: %s", self.items[i]["id"], exc)
            yield i, -1.0, None


def load_model(name: str):
    """Returns a function uint8 [B, 16, 224, 224, 3] -> probabilities [B, classes]."""
    kind, weights, classes = all_models()[name]
    if kind == "binary":
        from video_finetune import VideoClassifier

        m = VideoClassifier("videomae")
        m.load_state_dict(torch.load(weights, map_location="cuda"))
        m.eval()

        @torch.no_grad()
        def run(x):
            with torch.autocast("cuda", dtype=torch.float16):
                return torch.sigmoid(m(x.cuda()).float()).cpu().numpy()[:, None]
        return run, classes
    from train_actions_large import load_multi

    return load_multi(weights), classes


def score(model: str, sets: list[str], workers: int = 12, batch: int = 16) -> None:
    run, classes = load_model(model)
    for s in sets:
        out = OUT / model / s
        out.mkdir(parents=True, exist_ok=True)
        items = [it for it in set_items(s) if not (out / f"{_file_name(it['id'])}.npz").exists()]
        log.info("%s %s: %d clips to score", model, s, len(items))
        if not items:
            continue
        loader = torch.utils.data.DataLoader(_Windows(items), batch_size=None, num_workers=min(workers, len(items)),
                                             prefetch_factor=8)
        buf: list[tuple[int, float, np.ndarray]] = []
        got: dict[int, list] = {}
        done = 0

        def flush():
            if buf:
                p = run(torch.from_numpy(np.stack([w for _, _, w in buf])))
                for (i, t, _), pi in zip(buf, p):
                    got.setdefault(i, []).append((t, pi))
                buf.clear()

        for i, t, w in loader:
            if w is not None:
                buf.append((i, t, np.asarray(w)))
                if len(buf) >= batch:
                    flush()
                continue
            flush()  # clip i is complete: every window of it has been scored
            rows = sorted(got.pop(i, []), key=lambda r: r[0])
            tt = np.array([r[0] for r in rows])
            pp = np.stack([r[1] for r in rows]) if rows else np.zeros((0, len(classes)))
            f = out / f"{_file_name(items[i]['id'])}.npz"
            np.savez(f.with_suffix(".part.npz"), t=tt, p=pp, classes=np.array(classes), id=items[i]["id"])
            f.with_suffix(".part.npz").rename(f)
            done += 1
            if done % 20 == 0:
                log.info("%s %s: %d / %d clips", model, s, done, len(items))
        log.info("%s %s: complete", model, s)


# ------------------------------------------------------------------------------------------------- counting
def load_scores(model: str, s: str) -> dict[str, dict]:
    out = {}
    for it in set_items(s):
        f = OUT / model / s / f"{_file_name(it['id'])}.npz"
        if not f.exists():
            raise SystemExit(f"{model} {s}: {it['id']} not scored yet")
        d = np.load(f)
        out[it["id"]] = {"t": d["t"], "p": d["p"], "classes": [str(c) for c in d["classes"]], "item": it}
    return out


def alarms_per_hour(model: str, s: str, cls: str) -> dict:
    """Model-level alarms of one class on a normal set. Hours = sum of the last window end time per clip (the time
    covered by the scored windows, i.e. the clip length to within 0.5 s)."""
    n, seconds, where = 0, 0.0, []
    for cid, d in load_scores(model, s).items():
        if not len(d["t"]):
            continue
        a = alarm_times(d["t"], d["p"][:, d["classes"].index(cls)], THRESHOLD, max_gap=STRIDE_S + 0.05)
        n += len(a)
        where += [(cid, round(x, 1)) for x in a]
        seconds += float(d["t"][-1])
    return {"alarms": n, "hours": round(seconds / 3600, 3), "per_hour": round(n / max(seconds / 3600, 1e-9), 2),
            "where": where}


def gmdcsa_result(model: str, subjects: set[str] | None = None) -> dict:
    found = flagged = n_pos = n_neg = 0
    for d in load_scores(model, "gmdcsa24").values():
        it = d["item"]
        if subjects and it["subject"] not in subjects:
            continue
        p = d["p"][:, d["classes"].index("fall")]
        fired = bool(len(d["t"])) and bool(fall_clip_fired(it, d["t"], p, THRESHOLD))
        if it["positive"]:
            n_pos += 1
            found += fired
        else:
            n_neg += 1
            flagged += fired
    return {"falls_found": found, "falls": n_pos, "adl_flagged": flagged, "adl": n_neg}


def report(models: list[str], sets: list[str], cls: str) -> dict:
    res = {"date": datetime.now().isoformat(timespec="seconds"), "class": cls, "threshold": THRESHOLD,
           "stride_s": STRIDE_S}
    for m in models:
        r = {}
        for s in sets:
            if s == "gmdcsa24":
                r[s] = gmdcsa_result(m)
            else:
                r[s] = alarms_per_hour(m, s, cls)
        res[m] = r
        log.info("%s: %s", m, json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "where"} for k, v in r.items()}))
    return res


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["score", "report"])
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=["ucf_normal_test", "street_scene_train", "meva_seen", "gmdcsa24"])
    ap.add_argument("--cls", default="fall")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if args.cmd == "score":
        for m in args.model:
            score(m, args.sets, args.workers)
    else:
        res = report(args.model, args.sets, args.cls)
        out = data_dir() / "logs" / f"video_score_{'_'.join(args.model)}_{args.cls}_{datetime.now():%Y%m%d_%H%M%S}.json"
        out.write_text(json.dumps(res, indent=1, default=str))
        print(out)


if __name__ == "__main__":
    main()
