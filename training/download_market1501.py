"""Download Market-1501 (public person re-identification dataset) and check it.

Stored in ~/hg-data/datasets/market1501 (override with HG_DATA_DIR), never in the repo.
Market-1501 (Zheng et al., ICCV 2015): 32,668 boxes of 1,501 people seen by 6 cameras outside a
supermarket at Tsinghua University. Standard split: 751 people for training, 750 for testing
(3,368 query images, 19,732 gallery images including distractors and "junk").

The original host (and torchreid's link) is offline, so we download the unchanged v15.09.15 zip from
a Hugging Face mirror and verify it: the expected SHA-256 below, plus the published image counts.
DukeMTMC-reID is NOT used: it was withdrawn by its authors over privacy concerns.

    uv run python training/download_market1501.py
"""

from __future__ import annotations

import argparse
import logging
import sys
import zipfile
from pathlib import Path

from homeguard.config import data_dir
from homeguard.download import download, sha256
from homeguard.logging_setup import setup_logging

log = logging.getLogger("download_market1501")

URL = "https://huggingface.co/datasets/aveocr/Market-1501-v15.09.15.zip/resolve/main/Market-1501-v15.09.15.zip"
SHA256 = "416bb77b5a2449b32e936f623cbee58becf1a9e7e936f36380cb8f9ab928fe96"  # as listed by the mirror (Git LFS oid)
EXPECTED = {"bounding_box_train": 12936, "bounding_box_test": 19732, "query": 3368}  # from the dataset paper/readme


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=data_dir() / "datasets" / "market1501")
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args()
    setup_logging(log_file=data_dir() / "logs" / "download_market1501.log")

    archive = args.root / "downloads" / "Market-1501-v15.09.15.zip"
    target = args.root / "Market-1501-v15.09.15"
    if not target.is_dir():
        try:
            download(URL, archive)
        except Exception as e:
            log.error("download failed: %s", e)
            return 1
        digest = sha256(archive)
        if digest != SHA256:
            log.error("sha256 mismatch: got %s, expected %s", digest, SHA256)
            return 1
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                # Never trust archive paths: skip absolute paths and "..".
                if member.filename.startswith("/") or ".." in Path(member.filename).parts:
                    continue
                z.extract(member, args.root)
    ok = True
    for folder, expected in EXPECTED.items():
        n = len(list((target / folder).glob("*.jpg")))
        log.info("  %s: %d images (expected %d)", folder, n, expected)
        ok &= n == expected
    if not ok:
        log.error("image counts do not match the published split")
        return 1
    if archive.exists() and not args.keep_zip:
        archive.unlink()
    log.info("done: %s", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
