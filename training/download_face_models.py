"""Download InsightFace's pretrained face models (SCRFD detector + ArcFace recogniser).

Stored in ~/hg-data/weights/insightface/<pack>/ (override with HG_DATA_DIR), never in the repo.
Each "model pack" zip holds several ONNX files; we keep only the two we use:
  * det_*.onnx  SCRFD face detector (boxes + 5 landmarks: eyes, nose, mouth corners)
  * w600k_*.onnx ArcFace recogniser trained on WebFace600K (512-d embedding)
The pack also has age/gender and 68/106-landmark models, which we do not need.

Licence: InsightFace's pretrained models are for non-commercial research use only.
HomeGuard is a personal, non-commercial project; a commercial product would need other weights.

    uv run python training/download_face_models.py                 # buffalo_l (default)
    uv run python training/download_face_models.py --pack buffalo_s
    uv run python training/download_face_models.py --pack antelopev2   # SCRFD-10G + ArcFace R100 (Glint360K)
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

log = logging.getLogger("download_face_models")

URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/{pack}.zip"
KEEP_PREFIXES = ("det_", "w600k_", "scrfd_", "glintr")  # antelopev2: scrfd_10g_bnkps + glintr100


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pack", default="buffalo_l", choices=["buffalo_l", "buffalo_s", "antelopev2"])
    args = parser.parse_args()
    setup_logging(log_file=data_dir() / "logs" / "download_face_models.log")

    target = data_dir() / "weights" / "insightface" / args.pack
    archive = data_dir() / "weights" / "insightface" / "downloads" / f"{args.pack}.zip"
    try:
        download(URL.format(pack=args.pack), archive)
    except Exception as e:
        log.error("download failed: %s", e)
        return 1
    log.info("%s sha256 %s", archive.name, sha256(archive))

    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            name = Path(member.filename).name  # flatten: some packs have a sub-folder, some not
            if name.endswith(".onnx") and name.startswith(KEEP_PREFIXES):
                (target / name).write_bytes(z.read(member))
                log.info("  kept %s (%.1f MB)", name, member.file_size / 1e6)
    archive.unlink()
    log.info("done: %s", sorted(p.name for p in target.glob("*.onnx")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
