"""LLVIP (visible-light half) -> YOLO person labels, with the split pre-registered in configs/eval/batch_2026_12.yaml.

    uv run --no-sync python training/prepare_llvip.py            # after training/watch_incoming.py unpacked it

LLVIP (Jia et al., ICCV 2021 workshop; non-commercial, form-gated: docs/data_requests.md) is street surveillance at
night: 15,488 aligned visible / infrared pairs, persons boxed (VOC XML in Annotations/). We use the VISIBLE images:
a home camera at night without IR sees what they show. The authors' train / test folders are kept; TEST is used once.
Their TRAIN is split again for model selection by scene: val = scenes with hash_pct(scene id) < 15, where the scene id
is the first two digits of the file name. That reading of the names was stated before the data arrived and is
checked here: if the names do not look like that, the script stops instead of guessing.

Writes <data>/datasets/llvip_yolo/{images,labels}/{train,val,test} (images are links, not copies) and
night_llvip.yaml (LLVIP train + the ExDark / NightOwls night training list, val = LLVIP val) for training/train_detector.py.
"""

from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

from homeguard.config import data_dir

SRC = data_dir() / "datasets" / "llvip"
OUT = data_dir() / "datasets" / "llvip_yolo"
NAME = re.compile(r"^(\d{2})\d{4}\.jpg$")   # e.g. 010001.jpg: scene 01, frame 0001


def hash_pct(key: str) -> int:
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 100


def find(root: Path, name: str) -> Path:
    hits = [p for p in root.rglob(name) if p.is_dir()]
    if not hits:
        raise SystemExit(f"no '{name}' folder under {root}: is LLVIP unpacked there?")
    return sorted(hits, key=lambda p: len(p.parts))[0]


def yolo_lines(xml_file: Path) -> list[str]:
    root = ET.parse(xml_file).getroot()
    w, h = float(root.findtext("size/width")), float(root.findtext("size/height"))
    lines = []
    for obj in root.iter("object"):
        if (obj.findtext("name") or "").strip().lower() != "person":
            continue
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def main() -> None:
    visible, notes = find(SRC, "visible"), find(SRC, "Annotations")
    counts: dict[str, int] = {}
    for part in ("train", "test"):
        for img in sorted((visible / part).glob("*.jpg")):
            m = NAME.match(img.name)
            if not m:
                raise SystemExit(f"unexpected LLVIP file name {img.name}: the pre-registered scene rule does not apply; "
                                 "write an amendment before going on")
            split = part if part == "test" else ("val" if hash_pct(m.group(1)) < 15 else "train")
            (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
            link = OUT / "images" / split / img.name
            if not link.exists():
                link.symlink_to(img)
            (OUT / "labels" / split / f"{img.stem}.txt").write_text("\n".join(yolo_lines(notes / f"{img.stem}.xml")))
            counts[split] = counts.get(split, 0) + 1
    scenes = {s: sorted({p.name[:2] for p in (OUT / "images" / s).glob("*.jpg")}) for s in counts}
    # Training = LLVIP train + the existing night training list (ExDark + NightOwls, accuracy batch); class ids are
    # COCO's (person = 0), so the 80 names of that list's yaml are reused.
    acc = data_dir() / "datasets" / "accuracy_det"
    names = yaml.safe_load((acc / "night.yaml").read_text())["names"]
    cfg = {"path": str(OUT), "train": [str(OUT / "images" / "train"), str(acc / "night_train.txt")],
           "val": str(OUT / "images" / "val"), "test": str(OUT / "images" / "test"), "names": names}
    (OUT / "night_llvip.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (OUT / "split.json").write_text(json.dumps({"images": counts, "scenes": scenes}, indent=1))
    print(json.dumps({"images": counts, "scenes": scenes}))


if __name__ == "__main__":
    main()
