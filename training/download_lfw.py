"""Download LFW (Labeled Faces in the Wild) and its standard verification pairs.

Stored in ~/hg-data/datasets/lfw (override with HG_DATA_DIR), never in the repo.
LFW is a PUBLIC face dataset of 13,233 photos of 5,749 public figures from news photos.
We use it to measure face verification (same person or not) before touching any real face.

pairs.txt is the official "View 2" protocol: 10 folds x (300 same-person + 300 different-person)
= 6000 pairs. The originals at vis-www.cs.umass.edu are often offline, so we use the figshare
copies that scikit-learn also uses.

    uv run python training/download_lfw.py
"""

from __future__ import annotations

import argparse
import logging
import sys
import tarfile
from pathlib import Path

from homeguard.config import data_dir
from homeguard.download import download, sha256
from homeguard.logging_setup import setup_logging

log = logging.getLogger("download_lfw")

FILES = {
    "lfw.tgz": "https://ndownloader.figshare.com/files/5976018",    # original 250x250 colour images
    "pairs.txt": "https://ndownloader.figshare.com/files/5976006",  # 10-fold verification pairs
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=data_dir() / "datasets" / "lfw")
    parser.add_argument("--keep-tgz", action="store_true")
    args = parser.parse_args()
    setup_logging(log_file=data_dir() / "logs" / "download_lfw.log")

    images = args.root / "lfw"
    archive = args.root / "downloads" / "lfw.tgz"
    try:
        download(FILES["pairs.txt"], args.root / "pairs.txt")
        if not images.is_dir():
            download(FILES["lfw.tgz"], archive)
            log.info("lfw.tgz sha256 %s", sha256(archive))
            # filter="data" refuses absolute paths, ".." and links: never trust an archive's paths.
            with tarfile.open(archive) as tar:
                tar.extractall(args.root, filter="data")
    except Exception as e:
        log.error("download failed: %s", e)
        return 1
    if archive.exists() and not args.keep_tgz:
        archive.unlink()

    people = [p for p in images.iterdir() if p.is_dir()]
    n_images = sum(1 for _ in images.glob("*/*.jpg"))
    log.info("done: %d people, %d images in %s; pairs file %s", len(people), n_images, images, args.root / "pairs.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
