"""Splits and crops for the still-image climbing-posture classifier, exactly as pre-registered in
configs/eval/still_image_climb.yaml (read that first: units, groups, splits, negatives).

Two stages, because one step needs eyes:
    uv run --no-sync python training/still_climb_data.py pairs   # embeddings + a contact sheet of borderline pairs
    (look at the sheet; same-photo pairs go into configs/eval/still_image_climb_merges.yaml)
    uv run --no-sync python training/still_climb_data.py split   # groups, splits, crops, manifest

Outputs (never in the repo, except the split list, which holds file names only):
    ~/hg-data/runs/still_climb/embeddings.npz, pairs_sheet_*.jpg
    ~/hg-data/datasets/still_climb_cls/{train,val}/{climbing,other}/*.jpg   (Ultralytics classification layout)
    configs/eval/still_image_climb_split.json                               (every file's split, committed)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from homeguard.config import REPO_ROOT, data_dir

ROOT = data_dir() / "datasets" / "roboflow_climb"
RUN = data_dir() / "runs" / "still_climb"
OUT = data_dir() / "datasets" / "still_climb_cls"
SPLIT_FILE = REPO_ROOT / "configs" / "eval" / "still_image_climb_split.json"
MERGES_FILE = REPO_ROOT / "configs" / "eval" / "still_image_climb_merges.yaml"

# dataset name -> (folder, {class index in that export: "positive" | "ignored"})
DATASETS = {
    "climbing_detection": ("min-tang-ugcdi__climbing-detection/v1", {0: "positive"}),
    "climbing_fence": ("osborne-rowland-r4w5m__climbing-fence/v1", {0: "ignored", 1: "positive", 2: "positive"}),
    "pandeng": ("project-gheje__-jprtu/v2", {0: "positive"}),
}
SAME = 0.92            # cosine: same photo (pre-registered)
LOOK_FROM = 0.80       # 0.80-0.92: shown on a sheet, joined by eye
COPY = re.compile(r"_(jpg|jpeg|png|PNG|JPG|webp)\.rf\.[0-9a-f]+$")
CCTV_ANGLE = ("2_mp4-", "3_mp4-")
PAD = 0.10
CROP = 256             # crops are saved at 256 x 256; the model trains at 224
NEG_PER_POS = 3
MIN_NEG_HEIGHT = 64


def hash_pct(key: str) -> int:
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 100


def all_files() -> list[dict]:
    """Every image of the three sets with its dataset, source photo and (later) split."""
    out = []
    for name, (folder, _) in DATASETS.items():
        for img in sorted((ROOT / folder).glob("*/images/*.jpg")):
            out.append({"file": str(img.relative_to(ROOT)), "dataset": name,
                        "source": f"{name}:{COPY.sub('', img.stem)}"})
    return out


def boxes_of(entry: dict) -> list[tuple[str, list[float]]]:
    """(kind, [x1, y1, x2, y2] as fractions) for each label line; polygons become their bounding box."""
    img = ROOT / entry["file"]
    label = img.parent.parent / "labels" / (img.stem + ".txt")
    kinds = DATASETS[entry["dataset"]][1]
    out = []
    for line in label.read_text().splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        kind = kinds.get(int(v[0]), "ignored")
        nums = list(map(float, v[1:]))
        if len(nums) == 4:
            x, y, w, h = nums
            box = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
        else:
            xs, ys = nums[0::2], nums[1::2]
            box = [min(xs), min(ys), max(xs), max(ys)]
        out.append((kind, [max(0.0, b) if i < 2 else min(1.0, b) for i, b in enumerate(box)]))
    return out


def embed(files: list[dict]) -> np.ndarray:
    """DINOv2-small CLS embeddings, L2-normalised: near-identical photos (also rotated / noised copies) are close."""
    import torch
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    model = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    vecs = []
    with torch.no_grad():
        for i in range(0, len(files), 64):
            ims = [Image.open(ROOT / f["file"]).convert("RGB") for f in files[i:i + 64]]
            out = model(**proc(images=ims, return_tensors="pt").to(device))
            vecs.append(out.last_hidden_state[:, 0].float().cpu().numpy())
    v = np.concatenate(vecs)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def source_similarity(files: list[dict], emb: np.ndarray) -> dict[tuple[str, str], float]:
    """Highest file-to-file cosine between every two different source photos."""
    sims = emb @ emb.T
    best: dict[tuple[str, str], float] = {}
    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            a, b = files[i]["source"], files[j]["source"]
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            if sims[i, j] > best.get(key, -1.0):
                best[key] = float(sims[i, j])
    return best


def stage_pairs() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    files = all_files()
    emb = embed(files)
    np.savez(RUN / "embeddings.npz", emb=emb, files=np.array([f["file"] for f in files]))
    best = source_similarity(files, emb)
    border = sorted(((s, k) for k, s in best.items() if LOOK_FROM <= s < SAME), reverse=True)
    same = sum(1 for s in best.values() if s >= SAME)
    print(f"{len(files)} files, {len({f['source'] for f in files})} source photos; "
          f"{same} source pairs >= {SAME} (joined); {len(border)} pairs {LOOK_FROM}-{SAME} to look at")
    first = {}
    for f in files:
        first.setdefault(f["source"], f["file"])
    # sheets: one row per pair (left | right), numbered, so the merges file can name them
    T, per = 220, 20
    lines = []
    for s0 in range(0, len(border), per):
        chunk = border[s0:s0 + per]
        sheet = Image.new("RGB", (4 * T, ((len(chunk) + 1) // 2) * (T + 14)), "white")
        d = ImageDraw.Draw(sheet)
        for i, (sim, (a, b)) in enumerate(chunk):
            r, c = divmod(i, 2)
            for k, src in enumerate((a, b)):
                im = Image.open(ROOT / first[src]).convert("RGB")
                im.thumbnail((T, T))
                sheet.paste(im, (c * 2 * T + k * T, r * (T + 14)))
            d.text((c * 2 * T + 2, r * (T + 14) + T), f"#{s0 + i} {sim:.3f}", fill="black")
            lines.append(f"#{s0 + i}\t{sim:.3f}\t{a}\t{b}")
        sheet.save(RUN / f"pairs_sheet_{s0 // per:02d}.jpg", quality=85)
    (RUN / "pairs.tsv").write_text("\n".join(lines) + "\n")
    print(f"sheets: {RUN}/pairs_sheet_*.jpg, list: {RUN}/pairs.tsv")


class Groups:
    """Union-find over source photos."""

    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def letterbox_crop(img: Image.Image, box_px: list[float]) -> Image.Image:
    """The box padded by PAD on each side, pasted centred on a grey square (no centre crop loses head or feet)."""
    x1, y1, x2, y2 = box_px
    w, h = x2 - x1, y2 - y1
    x1, y1, x2, y2 = x1 - PAD * w, y1 - PAD * h, x2 + PAD * w, y2 + PAD * h
    crop = img.crop((int(max(0, x1)), int(max(0, y1)), int(min(img.width, x2)), int(min(img.height, y2))))
    side = max(crop.size)
    square = Image.new("RGB", (side, side), (114, 114, 114))
    square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return square.resize((CROP, CROP))


def coco_negatives() -> dict[str, list[tuple[int, int, list[float]]]]:
    """COCO person boxes in the local train2017 subset, split by image id: {split: [(image_id, ann_id, xyxy)]}."""
    subset = data_dir() / "datasets" / "coco_train2017_subset"
    ids = {int(p.stem) for p in subset.glob("*.jpg")}
    ann = json.loads((data_dir() / "datasets" / "coco_train2017" / "annotations" / "instances_train2017.json").read_text())
    out = defaultdict(list)
    for a in ann["annotations"]:
        if a["category_id"] != 1 or a["iscrowd"] or a["image_id"] not in ids or a["bbox"][3] < MIN_NEG_HEIGHT:
            continue
        x, y, w, h = a["bbox"]
        split = "train" if hash_pct(str(a["image_id"])) < 80 else "val"
        out[split].append((a["image_id"], a["id"], [x, y, x + w, y + h]))
    for split in out:
        out[split].sort(key=lambda t: hashlib.sha1(f"{t[0]}-{t[1]}".encode()).hexdigest())
    return out


def stage_split() -> None:
    files = all_files()
    saved = np.load(RUN / "embeddings.npz")
    assert list(saved["files"]) == [f["file"] for f in files], "files changed since the pairs stage"
    best = source_similarity(files, saved["emb"])
    groups = Groups({f["source"] for f in files})
    for (a, b), s in best.items():
        if s >= SAME:
            groups.join(a, b)
    merges = yaml.safe_load(MERGES_FILE.read_text()) if MERGES_FILE.exists() else {}
    for a, b in merges.get("same_photo", []) or []:
        groups.join(a, b)
    members = defaultdict(list)
    for f in files:
        members[groups.find(f["source"])].append(f)
    for f in files:
        f["group"] = min(m["file"] for m in members[groups.find(f["source"])])
        if f["dataset"] == "climbing_fence":
            f["split"] = "test_heldout_dataset"
        elif Path(f["file"]).stem.startswith(CCTV_ANGLE):
            f["split"] = "test_cctv_angle"
    tainted = {f["group"] for f in files if "split" in f}
    for f in files:
        if "split" not in f:
            f["split"] = ("removed_same_as_test" if f["group"] in tainted
                          else "train" if hash_pct(f["group"]) < 80 else "val")

    # crops: positives from the training sets, negatives from COCO
    counts = defaultdict(int)
    for split in ("train", "val"):
        for cls in ("climbing", "other"):
            d = OUT / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for old in d.glob("*.jpg"):
                old.unlink()
    for f in files:
        if f["split"] not in ("train", "val"):
            continue
        img = Image.open(ROOT / f["file"]).convert("RGB")
        for k, (kind, b) in enumerate(boxes_of(f)):
            if kind != "positive":
                continue
            px = [b[0] * img.width, b[1] * img.height, b[2] * img.width, b[3] * img.height]
            letterbox_crop(img, px).save(OUT / f["split"] / "climbing" / f"{Path(f['file']).stem}_{k}.jpg", quality=92)
            counts[f"{f['split']}_positive"] += 1
    negs = coco_negatives()
    subset = data_dir() / "datasets" / "coco_train2017_subset"
    for split in ("train", "val"):
        for image_id, ann_id, px in negs[split][: NEG_PER_POS * counts[f"{split}_positive"]]:
            img = Image.open(subset / f"{image_id:012d}.jpg").convert("RGB")
            letterbox_crop(img, px).save(OUT / split / "other" / f"coco_{image_id}_{ann_id}.jpg", quality=92)
            counts[f"{split}_negative"] += 1
    by_split = defaultdict(lambda: {"files": 0, "sources": set(), "groups": set()})
    for f in files:
        s = by_split[f["split"]]
        s["files"] += 1
        s["sources"].add(f["source"])
        s["groups"].add(f["group"])
    summary = {k: {"files": v["files"], "source_photos": len(v["sources"]), "groups": len(v["groups"])}
               for k, v in sorted(by_split.items())}
    summary["crops"] = dict(counts)
    summary["joined_by_similarity"] = sum(1 for s in best.values() if s >= SAME)
    summary["joined_by_eye"] = len(merges.get("same_photo", []) or [])
    SPLIT_FILE.write_text(json.dumps({"rule": "configs/eval/still_image_climb.yaml", "summary": summary,
                                      "files": [{k: f[k] for k in ("file", "dataset", "source", "group", "split")}
                                                for f in files]}, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["pairs", "split"])
    args = ap.parse_args()
    stage_pairs() if args.stage == "pairs" else stage_split()


if __name__ == "__main__":
    main()
