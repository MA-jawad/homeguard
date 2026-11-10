"""Build a person-detection test set from MOT17 train (every 10th frame of all 7 sequences) for Ultralytics val.

Why: COCO val has few CCTV-angle crowds. MOT17 is the closest public data to a street or gate camera, and Phase 3
showed that the detector, not the tracker, limits tracking there. mAP on these frames is the "CCTV" detection number.

Labels (MOT17 gt.txt classes): pedestrian (1), person on a vehicle (2) and static person (7) are all real people, so
they are labelled `person`. Distractors (8, mannequins/posters) and reflections (12) are NOT labelled: a detection on
them counts as a false positive. MOT17 does not label cars or bikes, so this set is scored on `person` only.
MOT's own benchmark ignores classes 2/7/8/12 instead (Ultralytics val cannot ignore regions); numbers here are
therefore not comparable to MOTChallenge detection scores, only between our models.

Every 10th frame: neighbouring frames are near-copies, so 1 in 10 keeps the variety (533 images) at 1/10 the time.
Images are symlinks to the MOT17 files; nothing is copied.

    uv run python training/prepare_mot17_det.py
"""

from __future__ import annotations

import configparser
import logging
from collections import defaultdict
from pathlib import Path

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
from prepare_coco_val import COCO80_NAMES

log = logging.getLogger("prepare_mot17_det")

PERSON_CLASSES = {1, 2, 7}
FRAME_STEP = 10
SEQUENCES = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13"]
STATIC = {"MOT17-02", "MOT17-04", "MOT17-09"}


def main() -> None:
    setup_logging()
    mot = data_dir() / "datasets" / "MOT17" / "train"
    out = data_dir() / "datasets" / "mot17_det"
    lists: dict[str, list[str]] = {"all": [], "static": []}
    for seq in SEQUENCES:
        info = configparser.ConfigParser()
        info.read(mot / seq / "seqinfo.ini")
        w, h = int(info["Sequence"]["imWidth"]), int(info["Sequence"]["imHeight"])
        boxes: dict[int, list[str]] = defaultdict(list)
        for line in (mot / seq / "gt" / "gt.txt").read_text().splitlines():
            frame, _tid, x, y, bw, bh, _consider, cls, _vis = line.split(",")[:9]
            if int(cls) not in PERSON_CLASSES:
                continue
            # Clip to the image: MOT boxes may extend past the border for people walking out of view.
            x0, y0 = max(0.0, float(x)), max(0.0, float(y))
            x1, y1 = min(w, float(x) + float(bw)), min(h, float(y) + float(bh))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            boxes[int(frame)].append(
                f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
        n_frames = int(info["Sequence"]["seqLength"])
        for frame in range(1, n_frames + 1, FRAME_STEP):
            name = f"{seq}_{frame:06d}"
            img = out / "images" / f"{name}.jpg"
            img.parent.mkdir(parents=True, exist_ok=True)
            if not img.exists():
                img.symlink_to(mot / seq / "img1" / f"{frame:06d}.jpg")
            label = out / "labels" / f"{name}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("\n".join(boxes.get(frame, [])) + "\n")
            lists["all"].append(str(img))
            if seq in STATIC:
                lists["static"].append(str(img))
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(COCO80_NAMES))
    for split, files in lists.items():
        (out / f"{split}.txt").write_text("\n".join(files) + "\n")
        # All 80 COCO names (only person has labels): Ultralytics refuses a model whose class count differs.
        (out / f"mot17_det_{split}.yaml").write_text(
            f"path: {out}\ntrain: {split}.txt\nval: {split}.txt\nnames:\n{names}\n")
        log.info("%s: %d images", split, len(files))


if __name__ == "__main__":
    main()
