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
    uv run python training/make_accuracy_splits.py night     # after prepare_nightowls.py and prepare_exdark.py --all-classes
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
    skipped_empty = 0
    for image_id, im in images.items():
        img = root / "images" / "train2017" / im["file_name"]
        if not img.exists():
            # The Hugging Face copy left out COCO's 1,021 train images that have no annotations at all. Missing is only
            # accepted for images without a usable box (no annotation, or crowd regions only).
            if image_id not in boxes:
                skipped_empty += 1
                continue
            raise SystemExit(f"COCO image missing: {img} (download not finished?)")
        (labels_dir / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(boxes.get(image_id, [])) + "\n")
        (val if hash_pct(str(image_id)) < 4 else train).append(str(img))
    log.info("COCO train2017: %d train, %d val; %d images without boxes kept as negatives, %d without any "
             "annotation not in the copy (skipped)", len(train), len(val),
             sum(1 for i in images if i not in boxes) - skipped_empty, skipped_empty)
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


def pseudo_label(images: list[str], label_dir_of, conf: float = 0.5) -> None:
    """Add stock-model boxes for every class except person (pre-registered amendment 2026-11-10 14:40).

    The person-only datasets' cars, bikes, chairs etc. would otherwise be learned as background. Safe to re-run (a
    crash or shutdown half-way just means running it again): these datasets have human labels for PEOPLE only, so any
    non-person line already in a label file is an earlier pseudo-label and is replaced, never added twice."""
    from ultralytics import YOLO

    model = YOLO(str(data_dir() / "weights" / "yolo26x.pt"))
    todo = list(images)
    log.info("pseudo-labelling %d images (yolo26x@960, conf >= %.2f, non-person classes)", len(todo), conf)
    for i in range(0, len(todo), 16):
        batch = todo[i:i + 16]
        for im, r in zip(batch, model.predict(batch, imgsz=960, conf=conf, half=True, verbose=False, device=0)):
            extra = [f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                     for c, (x, y, w, h) in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist()) if int(c) != 0]
            lab = label_dir_of(im)
            lab.write_text(merge_pseudo(lab.read_text().splitlines(), extra))


def merge_pseudo(lines: list[str], extra: list[str]) -> str:
    """Human person lines (class 0) + the new pseudo-label lines; older pseudo-labels (any other class) are dropped."""
    people = [ln for ln in lines if ln.strip() and ln.split()[0] == "0"]
    return "\n".join(people + extra) + "\n"


def label_of(img: str) -> Path:
    """Ultralytics' rule: swap the last /images/ for /labels/ and the suffix for .txt."""
    head, tail = img.rsplit("/images/", 1)
    return Path(head) / "labels" / (Path(tail).with_suffix(".txt"))


def cache_view(name: str, files: list[str]) -> list[str]:
    """Same images and labels, seen through a per-list folder of links, so each list gets its own label cache.
    Why: Ultralytics SORTS a list's image paths and names the label cache after the folder of the first one
    (<labels folder>.cache). train.txt and val.txt both sort to a COCO train2017 image first, so they wrote the SAME
    cache file: each restart of the detector re-scanned all 129k training labels (~1 h on the HDD, 2026-12-09).
    Seen through <OUT>/views/<name>/<dataset>/images/<sub> (a link to the real images folder, next to a link to the real
    labels folder), the list's first path is unique and its cache is written inside the view. Neither training nor mAP
    changes: the bytes read are the same. Without links (e.g. Windows without the privilege) the real paths are kept."""
    out = []
    for f in files:
        parts = Path(f).parts
        if "images" not in parts:
            out.append(f)
            continue
        k = len(parts) - 1 - parts[::-1].index("images")  # the LAST "images" folder, as Ultralytics maps it
        real_root, sub = Path(*parts[:k]), Path(*parts[k + 1:-1])
        try:
            rel = real_root.relative_to(DS)
        except ValueError:
            rel = Path(*real_root.parts[1:])  # outside the datasets folder: keep its absolute layout under the view
        view_root = OUT / "views" / name / rel
        for kind in ("images", "labels"):
            link = view_root / kind / sub
            if not link.is_symlink():
                link.parent.mkdir(parents=True, exist_ok=True)
                try:
                    link.symlink_to(real_root / kind / sub, target_is_directory=True)
                except OSError as exc:
                    log.warning("no link for %s (%s): %s keeps its real paths", link, exc, name)
                    return files
        out.append(str(view_root / "images" / sub / parts[-1]))
    return out


DAY_LISTS = ("train", "val", "val_coco", "val_crowdhuman", "val_mot20", "val_person", "test_crowdhuman")


def views() -> None:
    """Re-point the existing day lists (all but train.txt) through their views; idempotent."""
    for name in DAY_LISTS[1:]:
        f = OUT / f"{name}.txt"
        files = [ln for ln in f.read_text().splitlines() if ln]
        inside = str(OUT / "views") + "/"
        real = [str(Path(x).resolve()) if x.startswith(inside) else x for x in files]  # undo an earlier view
        new = cache_view(name, real)
        f.write_text("\n".join(new) + "\n")
        log.info("%s: %d images through %s", name, len(new), OUT / "views" / name)


def write_lists(lists: dict[str, list[str]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(COCO80_NAMES))
    for name, files in lists.items():
        files = files if name == "train" else cache_view(name, files)
        (OUT / f"{name}.txt").write_text("\n".join(files) + "\n")
        (OUT / f"{name}.yaml").write_text(f"path: {OUT}\ntrain: {name}.txt\nval: {name}.txt\nnames:\n{names}\n")
        log.info("%s: %d images", name, len(files))
    # The training yaml: train list for training, combined val list for early stopping.
    (OUT / "day.yaml").write_text(f"path: {OUT}\ntrain: train.txt\nval: val.txt\nnames:\n{names}\n")


def night() -> None:
    """detector_night lists (accuracy_splits.yaml): ExDark (all 12 classes) + NightOwls, and the mixed day+night list."""
    ex = DS / "exdark" / "yolo12" / "images"
    no = DS / "nightowls" / "yolo"
    for part in ("train", "val", "test"):
        if not (no / f"{part}.txt").exists():
            raise SystemExit(f"NightOwls {part} list missing: training/prepare_nightowls.py has not finished")
    no_lists = {p: [ln for ln in (no / f"{p}.txt").read_text().splitlines() if ln] for p in ("train", "val", "test")}
    pseudo_label(no_lists["train"] + no_lists["val"] + no_lists["test"], label_of)
    ex_lists = {p: sorted(str(f) for f in (ex / p).glob("*.jpg")) for p in ("train", "val", "test")}
    night_train = ex_lists["train"] + no_lists["train"]
    day_train = [ln for ln in (OUT / "train.txt").read_text().splitlines() if ln]
    # A fixed draw of day images, as many as night ones: the first N in hash order (no randomness to re-seed).
    day_draw = sorted(day_train, key=lambda f: hashlib.sha1(Path(f).name.encode()).hexdigest())[:len(night_train)]
    lists = {"night_train": night_train, "night_val": ex_lists["val"] + no_lists["val"],
             "mixed_train": night_train + day_draw,
             "test_night_nightowls": no_lists["test"], "test_night_exdark_seen": ex_lists["test"],
             "val_night_exdark": ex_lists["val"], "val_night_nightowls": no_lists["val"]}
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(COCO80_NAMES))
    for name, files in lists.items():
        (OUT / f"{name}.txt").write_text("\n".join(files) + "\n")
        (OUT / f"{name}.yaml").write_text(f"path: {OUT}\ntrain: {name}.txt\nval: {name}.txt\nnames:\n{names}\n")
        log.info("%s: %d images", name, len(files))
    # Training yamls: the night model stops early on night val; the mixed one on night val + the COCO part of day val.
    (OUT / "night.yaml").write_text(f"path: {OUT}\ntrain: night_train.txt\nval: night_val.txt\nnames:\n{names}\n")
    (OUT / "mixed_val.txt").write_text("\n".join(lists["night_val"] + (OUT / "val_coco.txt").read_text().split()) + "\n")
    (OUT / "mixed.yaml").write_text(f"path: {OUT}\ntrain: mixed_train.txt\nval: mixed_val.txt\nnames:\n{names}\n")


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["day", "night", "views"])
    which = ap.parse_args().which
    if which == "night":
        night()
        return
    if which == "views":
        views()
        return
    c_train, c_val = coco_train()
    h_train, h_val, h_test = crowdhuman()
    m_train, m_val = mot20()
    pseudo_label(h_train + h_val + h_test + m_train + m_val, label_of)
    write_lists({
        "train": c_train + h_train + m_train,
        "val": c_val + h_val + m_val,
        "val_coco": c_val, "val_crowdhuman": h_val, "val_mot20": m_val,
        "val_person": h_val + m_val,  # part (b) of the ship rule
        "test_crowdhuman": h_test,
    })


if __name__ == "__main__":
    main()
