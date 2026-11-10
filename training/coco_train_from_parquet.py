"""COCO train2017 images from the Hugging Face copy `detection-datasets/coco`, written as the original file names.

Why: on 2026-11-10 images.cocodataset.org throttled us to ~20-30 KB/s (18 GB would take a week). The Hugging Face
copy stores the original JPEG bytes in parquet files: all 2,476 images of its first val shard were checked
BYTE-IDENTICAL (SHA-256) to our official val2017 download. Only the image bytes are used; the labels come from the
official instances_train2017.json (training/make_accuracy_splits.py). Shards are checked against the repo's LFS
SHA-256. COCO is open data (no access process): annotations CC BY 4.0, images under their Flickr licences.

    uv run --no-sync python training/coco_train_from_parquet.py
"""

from __future__ import annotations

import json
import logging
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
from fetch import download

log = logging.getLogger("coco_train_from_parquet")
REPO = "https://huggingface.co/api/datasets/detection-datasets/coco/tree/main/data"
RESOLVE = "https://huggingface.co/datasets/detection-datasets/coco/resolve/main/"


def main() -> None:
    setup_logging()
    root = data_dir() / "datasets" / "coco_train2017"
    images = root / "images" / "train2017"
    images.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(REPO, timeout=60) as resp:
        shards = [f for f in json.load(resp) if Path(f["path"]).name.startswith("train-")]
    log.info("%d train shards, %.1f GB", len(shards), sum(f["size"] for f in shards) / 1e9)
    total = 0
    for f in sorted(shards, key=lambda f: f["path"]):
        name = Path(f["path"]).name
        done = root / "hf_parquet" / f"{name}.extracted"
        if done.exists():
            total += int(done.read_text())
            continue
        shard = download(RESOLVE + f["path"], root / "hf_parquet" / name, expected_sha256=f["lfs"]["oid"])
        n = 0
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=256, columns=["image_id", "image"]):
            for row in batch.to_pylist():
                out = images / f"{row['image_id']:012d}.jpg"
                if not out.exists():
                    tmp = out.with_suffix(".part")
                    tmp.write_bytes(row["image"]["bytes"])
                    tmp.rename(out)  # never leave a half-written jpg with a final name
                n += 1
        done.write_text(str(n))
        shard.unlink()  # the bytes now live as jpgs; the shard's SHA-256 stays in <name>.sha256
        total += n
        log.info("%s: %d images (total %d)", name, n, total)
    log.info("done: %d train images", total)


if __name__ == "__main__":
    main()
