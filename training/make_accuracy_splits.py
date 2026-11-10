"""Build the detector_day train / val / test lists of configs/eval/accuracy_splits.yaml (pre-registered 2026-11-10).

Sources (all under ~/hg-data/datasets, none in the repo):
- COCO train2017: all 80 classes (so the seat map and every other class keep working), crowd boxes skipped like
  Ultralytics' own converter. 4 % of image ids (sha1 hash) are held out as val.
- CrowdHuman: person = the VISIBLE box (vbox), which is how COCO boxes are drawn; "ignore" and "mask" regions are
  dropped. Official val is split in two by hash: even -> val, odd -> test.
- MOT20: fixed, elevated cameras (the CCTV angle). Train sequences every 5th frame, MOT20-02 every 10th as val.
  MOT boxes cover the whole body even where it is hidden; they are a small share of the data (see decisions.md).

Ultralytics finds a label by swapping /images/ for /labels/ in the image path, so CrowdHuman and MOT20 images get
symlinks under <set>/yolo/images/ and their labels go to <set>/yolo/labels/. COCO labels go next to its images.

    uv run python training/make_accuracy_splits.py day
"""

from __future__ import annotations

import argparse
import configparser
import hashlib
import json
import logging
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
from prepare_coco_val import COCO80_NAMES

log = logging.getLogger("make_accuracy_splits")

DS = data_dir() / "datasets"
OUT = DS / "accuracy_det"
COCO_CAT_TO_80: dict[int, int] = {}  # filled from the annotation file (sparse ids 1..90 -> 0..79)


def hash_pct(key: str) -> int:
    """Deterministic 0..99 from a string; the split rules in accuracy_splits.yaml are written with it."""
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 100


def yolo_line(cls: int, x0: float, y0: float, x1: float, y1: float, w: int, h: int) -> str | None:
    x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1)
    if x1 - x0 < 2 or y1 - y0 < 2:  # boxes outside the image, or a sliver after clipping
        return None
    return f"{cls} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"


def coco_train() -> tuple[list[str], list[str]]:
    root = DS / "coco_train2017"
    ann_path = root / "annotations" / "instances_train2017.json"
    if not ann_path.exists():
        with zipfile.ZipFile(DS / "coco_val2017" / "downloads" / "annotations_trainval2017.zip") as zf:
            zf.extract("annotations/instances_train2017.json", root)
    data = json.loads(ann_path.read_text())
    for i, cat in enumerate(sorted(data["categories"], key=lambda c: c["id"])):
        COCO_CAT_TO_80[cat["id"]] = i
    assert [c["name"] for c in sorted(data["categories"], key=lambda c: c["id"])] == COCO80_NAMES
    boxes: dict[int, list[str]] = defaultdict(list)
    images = {im["id"]: im for im in data["images"]}
    for a in data["annotations"]:
        if a.get("iscrowd"):
            continue
        im = images[a["image_id"]]
        x, y, bw, bh = a["bbox"]
        line = yolo_line(COCO_CAT_TO_80[a["category_id"]], x, y, x + bw, y + bh, im["width"], im["height"])
        if line:
            boxes[a["image_id"]].append(line)
    train, val = [], []
    labels_dir = root / "labels" / "train2017"
    labels_dir.mkdir(parents=True, exist_ok=True)
    for image_id, im in images.items():
        img = root / "images" / "train2017" / im["file_name"]
        if not img.exists():
            raise SystemExit(f"COCO image missing: {img} (download not finished?)")
        (labels_dir / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(boxes.get(image_id, [])) + "\n")
        (val if hash_pct(str(image_id)) < 4 else train).append(str(img))
    log.info("COCO train2017: %d train, %d val (%d images without boxes kept as negatives)",
             len(train), len(val), sum(1 for i in images if i not in boxes))
    return sorted(train), sorted(val)


def crowdhuman() -> tuple[list[str], list[str], list[str]]:
    root = DS / "crowdhuman"
    raw = root / "images_raw" / "Images"
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    n_boxes = n_ignored = 0
    for odgt, part in (("annotation_train.odgt", "train"), ("annotation_val.odgt", "val")):
        for line in (root / "downloads" / odgt).read_text().splitlines():
            rec = json.loads(line)
            src = raw / f"{rec['ID']}.jpg"
            with Image.open(src) as im:
                w, h = im.size
            lines = []
            for box in rec["gtboxes"]:
                if box["tag"] != "person" or box.get("extra", {}).get("ignore", 0) == 1:
                    n_ignored += 1
                    continue
                x, y, bw, bh = box["vbox"]
                yl = yolo_line(0, x, y, x + bw, y + bh, w, h)
                if yl:
                    lines.append(yl)
            n_boxes += len(lines)
            split = part if part == "train" else ("val" if hash_pct(rec["ID"]) % 2 == 0 else "test")
            img = root / "yolo" / "images" / split / src.name
            img.parent.mkdir(parents=True, exist_ok=True)
            if not img.is_symlink():
                img.symlink_to(src)
            lab = root / "yolo" / "labels" / split / (src.stem + ".txt")
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text("\n".join(lines) + "\n")
            out[split].append(str(img))
    log.info("CrowdHuman: %s images, %d person boxes, %d ignore/mask boxes dropped",
             {k: len(v) for k, v in out.items()}, n_boxes, n_ignored)
    return out["train"], out["val"], out["test"]


def mot20() -> tuple[list[str], list[str]]:
    root = DS / "mot20" / "MOT20" / "train"
    out: dict[str, list[str]] = {"train": [], "val": []}
    for seq, split, step in (("MOT20-01", "train", 5), ("MOT20-03", "train", 5), ("MOT20-05", "train", 5),
                             ("MOT20-02", "val", 10)):
        info = configparser.ConfigParser()
        info.read(root / seq / "seqinfo.ini")
        w, h, n = (int(info["Sequence"][k]) for k in ("imWidth", "imHeight", "seqLength"))
        boxes: dict[int, list[str]] = defaultdict(list)
        for line in (root / seq / "gt" / "gt.txt").read_text().splitlines():
            frame, _tid, x, y, bw, bh, _c, cls, _vis = line.split(",")[:9]
            if int(cls) in (1, 2, 7):  # pedestrian, person on vehicle, static person
                yl = yolo_line(0, float(x), float(y), float(x) + float(bw), float(y) + float(bh), w, h)
                if yl:
                    boxes[int(frame)].append(yl)
        for frame in range(1, n + 1, step):
            img = DS / "mot20" / "yolo" / "images" / split / f"{seq}_{frame:06d}.jpg"
            img.parent.mkdir(parents=True, exist_ok=True)
            if not img.is_symlink():
                img.symlink_to(root / seq / "img1" / f"{frame:06d}.jpg")
            lab = DS / "mot20" / "yolo" / "labels" / split / f"{seq}_{frame:06d}.txt"
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text("\n".join(boxes.get(frame, [])) + "\n")
            out[split].append(str(img))
    log.info("MOT20: %d train, %d val frames", len(out["train"]), len(out["val"]))
    return out["train"], out["val"]


def write_lists(lists: dict[str, list[str]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(COCO80_NAMES))
    for name, files in lists.items():
        (OUT / f"{name}.txt").write_text("\n".join(files) + "\n")
        (OUT / f"{name}.yaml").write_text(f"path: {OUT}\ntrain: {name}.txt\nval: {name}.txt\nnames:\n{names}\n")
        log.info("%s: %d images", name, len(files))
    # The training yaml: train list for training, combined val list for early stopping.
    (OUT / "day.yaml").write_text(f"path: {OUT}\ntrain: train.txt\nval: val.txt\nnames:\n{names}\n")


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["day"])
    ap.parse_args()
    c_train, c_val = coco_train()
    h_train, h_val, h_test = crowdhuman()
    m_train, m_val = mot20()
    write_lists({
        "train": c_train + h_train + m_train,
        "val": c_val + h_val + m_val,
        "val_coco": c_val, "val_crowdhuman": h_val, "val_mot20": m_val,
        "val_person": h_val + m_val,  # part (b) of the ship rule
        "test_crowdhuman": h_test,
    })


if __name__ == "__main__":
    main()
