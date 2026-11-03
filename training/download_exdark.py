"""Download ExDark (Exclusively Dark: 7,363 low-light images, 12 classes) and convert it for YOLO.

    uv run python training/download_exdark.py

Source: github.com/cs-chan/Exclusively-Dark-Image-Dataset (Loh & Chan, CVIU 2019). The images and the
ground truth are Google Drive files linked from that repo's README. TERMS: ExDark annotations are for
NON-COMMERCIAL academic research only (DATASET_TERMS.md, v1.0, 2026-10-01); the underlying images keep
their own third-party rights. Weights fine-tuned on it inherit that restriction (docs/licenses.md).

Stored in ~/hg-data/datasets/exdark, never in the repo. We keep the official split (imageclasslist.txt:
1 train, 2 val, 3 test) and our 4 classes with COCO ids, so the same label files work for the original
COCO model and a 4-class fine-tuned one: People -> 0 person, Bicycle -> 1, Car -> 2, Motorbike -> 3.
"""

from __future__ import annotations

import logging
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

log = logging.getLogger("download_exdark")

IMAGES_ID = "1BHmPgu8EsHoFDDkMGLVoXIlCth2dW6Yx"      # ExDark.zip (~1.5 GB), Dataset/README.md
GT_ID = "1P3iO3UYn7KoBi5jiUkogJq96N6maZS1i"          # ground truth (~4 MB), Groundtruth/README.md
SPLIT_URL = "https://raw.githubusercontent.com/cs-chan/Exclusively-Dark-Image-Dataset/master/Groundtruth/imageclasslist.txt"
OURS = {"people": 0, "bicycle": 1, "car": 2, "motorbike": 3}
COCO_NAMES_4 = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle"}


def gdrive(file_id: str, dest: Path) -> None:
    if dest.exists():
        return
    import gdown  # installed with torchreid
    dest.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(id=file_id, output=str(dest), quiet=False)


def safe_extract(archive: Path, target: Path) -> None:
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            if m.filename.startswith("/") or ".." in Path(m.filename).parts:
                continue
            z.extract(m, target)


def main() -> int:
    setup_logging(log_file=data_dir() / "logs" / "download_exdark.log")
    root = data_dir() / "datasets" / "exdark"
    raw = root / "raw"
    try:
        gdrive(IMAGES_ID, root / "downloads" / "ExDark.zip")
        gdrive(GT_ID, root / "downloads" / "ExDark_Annno.zip")
        split_file = root / "imageclasslist.txt"
        if not split_file.exists():
            urllib.request.urlretrieve(SPLIT_URL, split_file)
    except Exception as e:
        log.error("download failed: %s", e)
        return 1
    if not raw.exists():
        for z in (root / "downloads").glob("*.zip"):
            safe_extract(z, raw)
    images = {p.name.lower(): p for p in raw.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")}
    annos = {p.name.lower(): p for p in raw.rglob("*.txt") if p.name.lower() != "readme.txt"}
    log.info("found %d images, %d annotation files", len(images), len(annos))

    split = {}
    for line in split_file.read_text().splitlines()[1:]:
        parts = line.split()
        if len(parts) == 5:
            split[parts[0].lower()] = {"1": "train", "2": "val", "3": "test"}[parts[4]]
    out = root / "yolo"
    counts = {"train": 0, "val": 0, "test": 0}
    boxes = {"train": 0, "val": 0, "test": 0}
    for name, s in split.items():
        img = images.get(name)
        if img is None:
            continue
        im = cv2.imread(str(img))
        if im is None:
            log.warning("unreadable image %s", img.name)
            continue
        h, w = im.shape[:2]
        stem = Path(name).stem
        dst = out / "images" / s / f"{stem}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            cv2.imwrite(str(dst), im)  # one format (some originals are png/bmp)
        lines = []
        anno = annos.get(name + ".txt")
        if anno is not None:
            for row in anno.read_text(errors="replace").splitlines()[1:]:  # first line: tool header
                parts = row.split()
                if len(parts) < 5 or parts[0].lower() not in OURS:
                    continue
                l, t, bw, bh = (float(v) for v in parts[1:5])
                if bw <= 1 or bh <= 1:
                    continue
                cx, cy = (l + bw / 2) / w, (t + bh / 2) / h
                lines.append(f"{OURS[parts[0].lower()]} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
        lab = out / "labels" / s / f"{stem}.txt"
        lab.parent.mkdir(parents=True, exist_ok=True)
        lab.write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[s] += 1
        boxes[s] += len(lines)
    names80 = "\n".join(f"  {i}: {n}" for i, n in enumerate(__import__("ultralytics").utils.YAML.load(
        Path(__import__("ultralytics").__file__).parent / "cfg" / "datasets" / "coco.yaml")["names"].values()))
    for tag, names in (("4", "\n".join(f"  {i}: {n}" for i, n in COCO_NAMES_4.items())), ("80", names80)):
        (out / f"exdark_{tag}.yaml").write_text(
            f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")
    log.info("split images %s, boxes of our 4 classes %s -> %s", counts, boxes, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
