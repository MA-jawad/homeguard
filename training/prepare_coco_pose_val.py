"""COCO val2017 person keypoints as a YOLO pose dataset, to compare pose models by OKS mAP (accuracy batch).

Images: every val2017 image with at least one non-crowd person that has keypoints (Ultralytics' coco-pose does the
same), symlinked from ~/hg-data/datasets/coco_val2017 so nothing is copied. Labels: class 0, box, then 17 x (x, y, v)
normalised, v = COCO visibility (0 not labelled, 1 hidden, 2 visible).

    uv run python training/prepare_coco_pose_val.py
"""

from __future__ import annotations

import json
import logging
import zipfile
from collections import defaultdict

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

log = logging.getLogger("prepare_coco_pose_val")

# Left/right swap for horizontal flips (Ultralytics needs it in the yaml even for val).
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def main() -> None:
    setup_logging()
    coco = data_dir() / "datasets" / "coco_val2017"
    out = data_dir() / "datasets" / "coco_pose_val"
    ann = coco / "annotations" / "person_keypoints_val2017.json"
    if not ann.exists():
        with zipfile.ZipFile(coco / "downloads" / "annotations_trainval2017.zip") as zf:
            zf.extract("annotations/person_keypoints_val2017.json", coco)
    data = json.loads(ann.read_text())
    images = {im["id"]: im for im in data["images"]}
    rows: dict[int, list[str]] = defaultdict(list)
    for a in data["annotations"]:
        if a.get("iscrowd") or a["num_keypoints"] == 0:
            continue
        im = images[a["image_id"]]
        w, h = im["width"], im["height"]
        x, y, bw, bh = a["bbox"]
        kp = a["keypoints"]
        pts = " ".join(f"{kp[i] / w:.6f} {kp[i + 1] / h:.6f} {kp[i + 2]}" for i in range(0, 51, 3))
        rows[a["image_id"]].append(f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f} {pts}")
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    for image_id, lines in rows.items():
        name = images[image_id]["file_name"]
        link = out / "images" / name
        if not link.is_symlink():
            link.symlink_to(coco / "images" / "val2017" / name)
        (out / "labels" / name.replace(".jpg", ".txt")).write_text("\n".join(lines) + "\n")
    (out / "coco_pose_val.yaml").write_text(
        f"path: {out}\ntrain: images\nval: images\nkpt_shape: [17, 3]\nflip_idx: {FLIP_IDX}\nnames:\n  0: person\n")
    log.info("%d images, %d people with keypoints", len(rows), sum(len(v) for v in rows.values()))


if __name__ == "__main__":
    main()
