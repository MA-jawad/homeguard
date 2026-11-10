"""Prepare ExDark (7,363 low-light images) as a YOLO dataset with our 4 classes and the OFFICIAL split.

    uv run python training/prepare_exdark.py

Source and terms (2026-11-03):
- Official: github.com/cs-chan/Exclusively-Dark-Image-Dataset. Images and ground truth are Google Drive
  files, which were blocked ("quota exceeded") when we tried. The repo's DATASET_TERMS.md: annotations
  for NON-COMMERCIAL academic research only; the images keep their own third-party rights.
- Used here: the Hugging Face copy `fuhao7i/ExDark` (original images and original file names, boxes in
  COCO json), downloaded to ~/hg-data/datasets/exdark/mirror. Its "apache-2.0" tag is not the dataset's
  real licence; ExDark's terms above apply. The OFFICIAL split comes from the GitHub repo
  (Groundtruth/imageclasslist.txt: 3,000 train / 1,800 val / 2,563 test).
Classes -> COCO ids (so labels work with the original 80-class model): People 0, Bicycle 1, Car 2,
Motorbike 3. Other ExDark classes are dropped (background). Output: ~/hg-data/datasets/exdark/yolo.
"""

from __future__ import annotations

import json
import logging
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics.utils import YAML

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

log = logging.getLogger("prepare_exdark")
SPLIT_URL = "https://raw.githubusercontent.com/cs-chan/Exclusively-Dark-Image-Dataset/master/Groundtruth/imageclasslist.txt"
OURS = {"People": 0, "Bicycle": 1, "Car": 2, "Motorbike": 3}
# --all-classes (accuracy batch, night models): every ExDark class at its COCO id, so a night model is not taught that
# chairs, tables or buses are background. Images are symlinks to the 4-class folder; only the labels differ.
ALL = {**OURS, "Boat": 8, "Bus": 5, "Bottle": 39, "Cat": 15, "Chair": 56, "Cup": 41, "Dog": 16, "Table": 60}


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--all-classes", action="store_true", help="write exdark/yolo12 with all 12 classes (COCO ids)")
    all_classes = ap.parse_args().all_classes
    mapping = ALL if all_classes else OURS
    setup_logging()
    root = data_dir() / "datasets" / "exdark"
    mirror = root / "mirror" / "JPEGImages"
    split_file = root / "imageclasslist.txt"
    if not split_file.exists():
        urllib.request.urlretrieve(SPLIT_URL, split_file)
    split = {}
    for line in split_file.read_text().splitlines()[1:]:
        parts = line.split()
        if len(parts) == 5:
            split[parts[0]] = {"1": "train", "2": "val", "3": "test"}[parts[4]]

    boxes: dict[str, list] = defaultdict(list)
    sizes: dict[str, tuple[int, int]] = {}
    for part in ("train.json", "test.json"):
        coco = json.loads((mirror / part).read_text())
        names = {c["id"]: c["name"] for c in coco["categories"]}
        files = {im["id"]: im for im in coco["images"]}
        for im in coco["images"]:
            sizes[im["file_name"]] = (im["width"], im["height"])
        for a in coco["annotations"]:
            name = names[a["category_id"]]
            if name in mapping:
                boxes[files[a["image_id"]]["file_name"]].append((mapping[name], a["bbox"]))

    out = root / ("yolo12" if all_classes else "yolo")
    counts = defaultdict(int)
    n_boxes = defaultdict(int)
    missing = 0
    for name, s in split.items():
        src = mirror / "IMGS" / name
        if not src.exists() or name not in sizes:
            missing += 1
            continue
        stem = Path(name).stem
        dst = out / "images" / s / f"{stem}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if all_classes:  # same jpgs as the 4-class folder (run that first), linked
            if not dst.is_symlink():
                dst.symlink_to(root / "yolo" / "images" / s / f"{stem}.jpg")
        elif not dst.exists():
            im = cv2.imread(str(src))
            if im is None:
                missing += 1
                continue
            cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 95])  # one format (some are png/bmp)
        w, h = sizes[name]
        lines = []
        for cls, (x, y, bw, bh) in boxes.get(name, []):
            if bw > 1 and bh > 1:
                lines.append(f"{cls} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
        lab = out / "labels" / s / f"{stem}.txt"
        lab.parent.mkdir(parents=True, exist_ok=True)
        lab.write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[s] += 1
        n_boxes[s] += len(lines)
    coco80 = YAML.load(Path(__import__("ultralytics").__file__).parent / "cfg" / "datasets" / "coco.yaml")["names"]
    for tag, names in (("80", coco80), ("4", {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle"})):
        body = "\n".join(f"  {i}: {n}" for i, n in names.items())
        (out / f"exdark_{tag}.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\n"
                                               f"test: images/test\nnames:\n{body}\n")
    log.info("images per split %s, boxes %s, missing %d -> %s", dict(counts), dict(n_boxes), missing, out)
    return 0 if missing < 50 else 1


if __name__ == "__main__":
    sys.exit(main())
