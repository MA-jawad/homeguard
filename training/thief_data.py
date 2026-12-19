"""Scenes, splits and crops for the still-image lock / break-in cues, exactly as pre-registered in
configs/eval/still_image_thief.yaml (read that first: scenes, splits, negatives).

    uv run --no-sync python training/thief_data.py scenes   # DINOv2 embeddings, clusters and their contact sheets
    (look at the sheets; the cluster -> scene table goes into configs/eval/still_image_thief.yaml)
    uv run --no-sync python training/thief_data.py split    # splits, crops, manifest

Data: ~/hg-data/datasets/kaggle_thief/data/{train,valid,test}/{images,labels} (the Kaggle zip, unpacked; the Kaggle
split is ignored: its train / valid / test mix frames of the same clips). Downloaded with
    uv run --isolated --no-project --with kaggle --with six kaggle datasets download janstylewis7/thief-detection-dataset
(kaggle is not a project dependency, like roboflow; it reads the owner's token from ~/.kaggle/kaggle.json itself).

Outputs (never in the repo, except the split list, which holds file names only):
    ~/hg-data/runs/still_thief/embeddings.npz, clusters.json, clusters_*.jpg
    ~/hg-data/datasets/still_thief_cls/{train,val}/{lock,breakin,other}/*.jpg   (Ultralytics classification layout)
    configs/eval/still_image_thief_split.json                                   (every file's scene and split, committed)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from homeguard.config import CONFIG_DIR, data_dir, load_yaml

import sys
sys.path.insert(0, str(Path(__file__).parent))
from still_climb_data import letterbox_crop  # noqa: E402  (same crop as the climbing classifier)

ROOT = data_dir() / "datasets" / "kaggle_thief" / "data"
RUN = data_dir() / "runs" / "still_thief"
OUT = data_dir() / "datasets" / "still_thief_cls"
RULE = CONFIG_DIR / "eval" / "still_image_thief.yaml"
SPLIT_FILE = CONFIG_DIR / "eval" / "still_image_thief_split.json"

# Kaggle class index -> our class (None = ignored, owner: gun, weapon, face hiding; car is not a person)
CLASSES = {0: None, 1: None, 2: None, 3: "other", 4: "other", 5: "breakin", 6: "lock", 7: None}
CLUSTER_DISTANCE = 0.2   # average-linkage cosine distance: 55 clusters, each a piece of one scene
RUN_GAP = 10             # frames at most this far apart are one run (bootstrap unit)
NEG_PER_POS = 3
MIN_NEG_HEIGHT = 64
FRAME = re.compile(r"^frame(\d+)_")


def hash_pct(key: str) -> int:
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 100


def frame_number(name: str) -> int | None:
    m = FRAME.match(name)
    return int(m.group(1)) if m else None


def all_files() -> list[str]:
    """Image paths relative to ROOT: video frames in frame order, then the staged photos by name."""
    files = list(ROOT.glob("*/images/*"))
    return [str(p.relative_to(ROOT)) for p in
            sorted(files, key=lambda p: (0, frame_number(p.name)) if frame_number(p.name) is not None else (1, p.name))]


def boxes_of(file: str) -> list[tuple[str, list[float]]]:
    """(our class, [x1, y1, x2, y2] as fractions of the image) for the boxes we use."""
    label = (ROOT / file.replace("/images/", "/labels/")).with_suffix(".txt")
    out = []
    for line in label.read_text().split("\n"):
        if not line.strip():
            continue
        c, x, y, w, h = line.split()[:5]
        cls = CLASSES[int(c)]
        if cls:
            x, y, w, h = map(float, (x, y, w, h))
            out.append((cls, [x - w / 2, y - h / 2, x + w / 2, y + h / 2]))
    return out


def embed(files: list[str]) -> np.ndarray:
    """DINOv2-small CLS embeddings, L2-normalised (same as still_climb_data.embed)."""
    import torch
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    model = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    vecs = []
    with torch.no_grad():
        for i in range(0, len(files), 64):
            ims = [Image.open(ROOT / f).convert("RGB") for f in files[i:i + 64]]
            vecs.append(model(**proc(images=ims, return_tensors="pt").to(device)).last_hidden_state[:, 0].float().cpu().numpy())
    v = np.concatenate(vecs)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def clusters(files: list[str]) -> list[int]:
    """Cluster id per file. Embeddings are computed once and kept: the scene table refers to these ids."""
    from scipy.cluster.hierarchy import fcluster, linkage
    saved = RUN / "embeddings.npz"
    if saved.exists():
        d = np.load(saved)
        assert list(d["files"]) == files, "files changed since the embeddings were made"
        v = d["v"]
    else:
        v = embed(files)
        RUN.mkdir(parents=True, exist_ok=True)
        np.savez(saved, v=v, files=np.array(files))
    return [int(c) for c in fcluster(linkage(v, "average", metric="cosine"), CLUSTER_DISTANCE, "distance")]


def stage_scenes() -> None:
    """Three frames of every cluster on contact sheets, with its positive counts: the scenes are found on these."""
    files = all_files()
    cl = clusters(files)
    info = defaultdict(lambda: {"files": [], "breakin": 0, "lock": 0})
    for f, c in zip(files, cl):
        info[c]["files"].append(f)
        kinds = {k for k, _ in boxes_of(f)}
        info[c]["breakin"] += "breakin" in kinds
        info[c]["lock"] += "lock" in kinds
    (RUN / "clusters.json").write_text(json.dumps({str(k): v for k, v in sorted(info.items())}, indent=1))
    tiles = []
    for c, it in sorted(info.items()):
        fs = it["files"]
        row = Image.new("RGB", (600, 200))
        for j, i in enumerate(np.linspace(0, len(fs) - 1, 3).astype(int)):
            row.paste(Image.open(ROOT / fs[i]).convert("RGB").resize((200, 200)), (200 * j, 0))
        ImageDraw.Draw(row).text((4, 4), f"c{c} n{len(fs)} B{it['breakin']} L{it['lock']}", fill="yellow")
        tiles.append(row)
    for s in range(0, len(tiles), 16):
        sheet = Image.new("RGB", (1200, 200 * ((len(tiles[s:s + 16]) + 1) // 2)))
        for j, t in enumerate(tiles[s:s + 16]):
            sheet.paste(t, (600 * (j % 2), 200 * (j // 2)))
        sheet.save(RUN / f"clusters_{s // 16}.jpg", quality=85)
    print(f"{len(info)} clusters; sheets in {RUN}")


def runs_of(files: list[dict]) -> None:
    """Give each file a run id: same scene, frame numbers chained at most RUN_GAP apart (staged photos: one run each)."""
    by_scene = defaultdict(list)
    for f in files:
        by_scene[f["scene"]].append(f)
    for scene, fs in by_scene.items():
        n, last = 0, None
        for f in sorted(fs, key=lambda f: (f["frame"] is None, f["frame"] or 0, f["file"])):
            if f["frame"] is None or last is None or f["frame"] - last > RUN_GAP:
                n += 1
            f["run"] = f"{scene}#{n}"
            last = f["frame"]


def stage_split() -> None:
    rule = load_yaml(RULE)
    scene_of_cluster = {c: s for s, cs in rule["scenes"].items() for c in cs}
    test_scenes = {"blue_door", "detroit_ir_news", "porch_night", "doorbell_man_baby", "porch_bench"}
    assert set(rule["splits"]["train_scenes"]) | test_scenes == set(rule["scenes"]), "scene table and splits disagree"
    names = all_files()
    files = []
    for f, c in zip(names, clusters(names)):
        scene = scene_of_cluster[c]
        if scene in test_scenes:
            split = "test"
        else:
            split = "train" if hash_pct(f"{scene}/{c}") < 80 else "val"
        files.append({"file": f, "cluster": c, "scene": scene, "split": split, "frame": frame_number(Path(f).name)})
    runs_of(files)

    counts = defaultdict(int)
    for split in ("train", "val"):
        for cls in ("lock", "breakin", "other"):
            d = OUT / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for old in d.glob("*.jpg"):
                old.unlink()
    negatives = defaultdict(list)
    for f in files:
        if f["split"] not in ("train", "val"):
            continue
        img = None
        for k, (cls, b) in enumerate(boxes_of(f["file"])):
            if cls == "other":
                if (b[3] - b[1]) * 640 >= MIN_NEG_HEIGHT:
                    negatives[f["split"]].append((f["file"], k, b))
                continue
            if img is None:
                img = Image.open(ROOT / f["file"]).convert("RGB")
            px = [b[0] * img.width, b[1] * img.height, b[2] * img.width, b[3] * img.height]
            letterbox_crop(img, px).save(OUT / f["split"] / cls / f"{Path(f['file']).stem}_{k}.jpg", quality=92)
            counts[f"{f['split']}_{cls}"] += 1
    for split in ("train", "val"):
        cap = NEG_PER_POS * (counts[f"{split}_lock"] + counts[f"{split}_breakin"])
        chosen = sorted(negatives[split], key=lambda t: hashlib.sha1(f"{t[0]}-{t[1]}".encode()).hexdigest())[:cap]
        for file, k, b in chosen:
            img = Image.open(ROOT / file).convert("RGB")
            px = [b[0] * img.width, b[1] * img.height, b[2] * img.width, b[3] * img.height]
            letterbox_crop(img, px).save(OUT / split / "other" / f"{Path(file).stem}_{k}.jpg", quality=92)
            counts[f"{split}_other"] += 1

    summary = defaultdict(lambda: {"files": 0, "scenes": set(), "runs": set(), "lock_boxes": 0, "breakin_boxes": 0})
    for f in files:
        s = summary[f["split"]]
        s["files"] += 1
        s["scenes"].add(f["scene"])
        s["runs"].add(f["run"])
        for cls, _ in boxes_of(f["file"]):
            if cls != "other":
                s[f"{cls}_boxes"] += 1
    out = {k: {**v, "scenes": sorted(v["scenes"]), "runs": len(v["runs"])} for k, v in sorted(summary.items())}
    out["crops"] = dict(counts)
    SPLIT_FILE.write_text(json.dumps({"rule": "configs/eval/still_image_thief.yaml", "summary": out,
                                      "files": [{k: f[k] for k in ("file", "scene", "cluster", "run", "split")}
                                                for f in files]}, indent=1))
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["scenes", "split"])
    args = ap.parse_args()
    stage_scenes() if args.stage == "scenes" else stage_split()


if __name__ == "__main__":
    main()
