"""Download COCO val2017 and build a YOLO-format copy that only labels our 4 classes.

Stored in ~/hg-data/datasets/coco_val2017 (override with HG_DATA_DIR), never in the repo.

Why our own converter instead of Ultralytics' coco.yaml: that yaml downloads the 19 GB train
set too. We only need the 5000 val images (~0.8 GB) + annotations (~0.25 GB) to measure mAP.

We keep COCO's original 80-class ids (person=0, bicycle=1, car=2, motorcycle=3) so the
pretrained model's outputs line up with the labels without any remapping. Only boxes of the 4
classes are written; all 5000 images are kept, so false alarms on images without those
classes still count against the model, as they would at home.

    uv run python training/prepare_coco_val.py
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

log = logging.getLogger("prepare_coco_val")

IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

# COCO category_id (sparse, 1..90) -> contiguous 80-class id used by YOLO models.
KEEP_CATEGORIES = {1: 0, 2: 1, 3: 2, 4: 3}  # person, bicycle, car, motorcycle

COCO80_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]


def download(url: str, dest: Path) -> None:
    if dest.exists():
        log.info("already downloaded: %s", dest.name)
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("downloading %s", url)
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        done, next_report = 0, 0.0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total and done / total >= next_report:
                log.info("  %s: %3.0f%% of %.0f MB", dest.name, 100 * done / total, total / 1e6)
                next_report += 0.1
    tmp.rename(dest)  # rename only when complete, so a crash never leaves a "finished" half file


def convert_labels(annotations: Path, labels_dir: Path) -> dict[str, int]:
    data = json.loads(annotations.read_text())
    images = {img["id"]: img for img in data["images"]}
    lines: dict[int, list[str]] = defaultdict(list)
    counts: dict[str, int] = defaultdict(int)
    for ann in data["annotations"]:
        if ann["category_id"] not in KEEP_CATEGORIES or ann.get("iscrowd", 0):
            continue  # crowd boxes are "ignore" regions in COCO, not single objects
        img = images[ann["image_id"]]
        x, y, w, h = ann["bbox"]  # COCO: top-left x, y, width, height in pixels
        if w <= 0 or h <= 0:
            continue
        cls = KEEP_CATEGORIES[ann["category_id"]]
        # YOLO: class cx cy w h, all normalised to 0..1
        cx, cy = (x + w / 2) / img["width"], (y + h / 2) / img["height"]
        lines[img["id"]].append(f"{cls} {cx:.6f} {cy:.6f} {w / img['width']:.6f} {h / img['height']:.6f}")
        counts[COCO80_NAMES[cls]] += 1

    labels_dir.mkdir(parents=True, exist_ok=True)
    for img_id, img in images.items():
        # Write an (empty) file for every image: it marks the image as "checked, no objects".
        (labels_dir / Path(img["file_name"]).with_suffix(".txt")).write_text("\n".join(lines[img_id]))
    return dict(counts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=data_dir() / "datasets" / "coco_val2017")
    args = parser.parse_args()
    setup_logging()

    root: Path = args.root
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    try:
        download(IMAGES_URL, downloads / "val2017.zip")
        download(ANNOTATIONS_URL, downloads / "annotations_trainval2017.zip")
    except Exception as e:
        log.error("download failed: %s", e)
        return 1

    images_dir = root / "images" / "val2017"
    if not images_dir.exists():
        log.info("extracting images")
        with zipfile.ZipFile(downloads / "val2017.zip") as z:
            z.extractall(root / "images")
    ann_json = root / "annotations" / "instances_val2017.json"
    if not ann_json.exists():
        log.info("extracting annotations")
        with zipfile.ZipFile(downloads / "annotations_trainval2017.zip") as z:
            with z.open("annotations/instances_val2017.json") as src, \
                    (ann_json.parent.mkdir(parents=True, exist_ok=True) or ann_json.open("wb")) as dst:
                shutil.copyfileobj(src, dst)

    counts = convert_labels(ann_json, root / "labels" / "val2017")
    n_images = len(list(images_dir.glob("*.jpg")))
    log.info("images: %d, boxes per class: %s", n_images, counts)

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(COCO80_NAMES))
    yaml_path = root / "coco_val_4cls.yaml"
    yaml_path.write_text(f"path: {root}\ntrain: images/val2017\nval: images/val2017\nnames:\n{names}\n")
    log.info("dataset yaml: %s", yaml_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
