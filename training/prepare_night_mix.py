"""Prepare a day + night training mix for the second night fine-tune (training/finetune_night_mix.py).

    uv run python training/prepare_exdark.py       # first (images + official split)
    uv run python training/prepare_night_mix.py

Why a mix: the first try (ExDark only) gained +0.06 night mAP but lost 0.30 day mAP (catastrophic
forgetting, docs/metrics.md). Two causes are fixed here:
1. **Day images are kept in training**: COCO train2017 images (never val2017, which is the day TEST
   set), with ALL 80 COCO labels, so the model keeps seeing daylight and keeps its other classes.
2. **ExDark's other 8 classes are labelled** too (boat, bottle, bus, cat, chair, cup, dog, table ->
   their COCO ids). Before, they were dropped, so buses and dogs in the dark were taught as background.

Selection (seed 0, fixed before training): from the COCO train2017 images that contain at least one
non-crowd person / bicycle / car / motorcycle, 3,000 random images for training (about as many as
ExDark train) and 500 others as a DAY VALIDATION set for checkpoint selection. ExDark val (1,800) is
the night validation set. ExDark test and COCO val2017 are never touched here.

Output: ~/hg-data/datasets/night_mix/ (symlinks to the images, new label files) + night_mix.yaml.
COCO images are downloaded one by one from images.cocodataset.org (about 0.5 GB), not the 18 GB zip.
"""

from __future__ import annotations

import json
import logging
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

log = logging.getLogger("prepare_night_mix")

N_TRAIN, N_VAL, SEED = 3000, 500, 0
OURS = {1, 2, 3, 4}  # COCO category ids of person, bicycle, car, motorcycle
# ExDark class -> COCO class index (0..79, the order of the 80-class model).
EXDARK_TO_COCO = {"People": 0, "Bicycle": 1, "Car": 2, "Motorbike": 3, "Boat": 8, "Bottle": 39, "Bus": 5,
                  "Cat": 15, "Chair": 56, "Cup": 41, "Dog": 16, "Table": 60}


def yolo_line(cls: int, bbox, w: int, h: int) -> str | None:
    x, y, bw, bh = bbox
    if bw <= 1 or bh <= 1:
        return None
    return f"{cls} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"


def exdark_part(out: Path) -> dict[str, int]:
    """ExDark train/val images (official split, from prepare_exdark.py) with all 12 classes labelled."""
    root = data_dir() / "datasets" / "exdark"
    mirror = root / "mirror" / "JPEGImages"
    boxes: dict[str, list[str]] = {}
    for part in ("train.json", "test.json"):
        coco = json.loads((mirror / part).read_text())
        names = {c["id"]: c["name"] for c in coco["categories"]}
        images = {im["id"]: im for im in coco["images"]}
        for a in coco["annotations"]:
            im = images[a["image_id"]]
            line = yolo_line(EXDARK_TO_COCO[names[a["category_id"]]], a["bbox"], im["width"], im["height"])
            if line:
                boxes.setdefault(Path(im["file_name"]).stem, []).append(line)
    counts = {}
    for split in ("train", "val"):
        images = sorted((root / "yolo" / "images" / split).glob("*.jpg"))
        for src in images:
            link(src, out / "images" / split / f"exd_{src.name}")
            (out / "labels" / split / f"exd_{src.stem}.txt").write_text("\n".join(boxes.get(src.stem, [])) + "\n")
        counts[f"exdark_{split}"] = len(images)
    return counts


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.symlink_to(src)


def coco_part(out: Path) -> dict[str, int]:
    """Random COCO train2017 images with our classes, all 80 classes labelled."""
    zip_path = data_dir() / "datasets" / "coco_val2017" / "downloads" / "annotations_trainval2017.zip"
    with zipfile.ZipFile(zip_path) as z:
        coco = json.loads(z.read("annotations/instances_train2017.json"))
    cat_index = {c["id"]: i for i, c in enumerate(sorted(coco["categories"], key=lambda c: c["id"]))}
    images = {im["id"]: im for im in coco["images"]}
    per_image: dict[int, list] = {}
    has_ours = set()
    for a in coco["annotations"]:
        if a.get("iscrowd"):
            continue
        per_image.setdefault(a["image_id"], []).append(a)
        if a["category_id"] in OURS:
            has_ours.add(a["image_id"])
    pool = sorted(has_ours)
    random.Random(SEED).shuffle(pool)
    chosen = {"train": pool[:N_TRAIN], "val": pool[N_TRAIN:N_TRAIN + N_VAL]}
    cache = data_dir() / "datasets" / "coco_train2017_subset"
    cache.mkdir(parents=True, exist_ok=True)

    def fetch(image_id: int) -> Path:
        name = images[image_id]["file_name"]
        path = cache / name
        if not path.exists():
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(f"http://images.cocodataset.org/train2017/{name}", tmp)
            tmp.rename(path)
        return path

    with ThreadPoolExecutor(8) as pool_ex:
        paths = dict(zip(chosen["train"] + chosen["val"], pool_ex.map(fetch, chosen["train"] + chosen["val"])))
    for split, ids in chosen.items():
        for image_id in ids:
            im = images[image_id]
            src = paths[image_id]
            link(src, out / "images" / split / f"coco_{src.name}")
            lines = [yolo_line(cat_index[a["category_id"]], a["bbox"], im["width"], im["height"])
                     for a in per_image.get(image_id, [])]
            (out / "labels" / split / f"coco_{src.stem}.txt").write_text("\n".join(l for l in lines if l) + "\n")
    (out / "coco_ids.json").write_text(json.dumps(chosen))
    return {f"coco_{k}": len(v) for k, v in chosen.items()}


def main() -> None:
    setup_logging()
    out = data_dir() / "datasets" / "night_mix"
    for split in ("train", "val"):
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    counts = exdark_part(out) | coco_part(out)
    names = (data_dir() / "datasets" / "exdark" / "yolo" / "exdark_80.yaml").read_text().split("names:", 1)[1]
    (out / "night_mix.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:{names}")
    log.info("night mix ready: %s -> %s", counts, out)


if __name__ == "__main__":
    main()
