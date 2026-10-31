"""Enrol one person from a folder of photos into the face gallery (HOME MACHINE ONLY).

    HG_PRIVATE_MACHINE=1 uv run python scripts/enrol_face.py --name "Jawad" --photos ~/private/jawad/
    HG_PRIVATE_MACHINE=1 uv run python scripts/enrol_face.py --remove "Jawad"

Refuses to run without HG_PRIVATE_MACHINE=1: the lab PC is shared and must never hold face
photos or embeddings. The gallery is saved to face.yaml's enrol.gallery_path (outside the repo).
Use 3-10 clear, front-facing photos with only that person in each.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from homeguard.logging_setup import setup_logging
from homeguard.vision.face import FaceAnalyzer, load_face_config
from homeguard.vision.face_gallery import FaceGallery, PrivacyError, enrol_person, require_private_machine


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--name")
    group.add_argument("--remove", metavar="NAME")
    parser.add_argument("--photos", type=Path, help="folder with .jpg/.png photos of this one person")
    args = parser.parse_args()
    setup_logging()
    try:
        require_private_machine()
    except PrivacyError as e:
        print(e, file=sys.stderr)
        return 2

    cfg = load_face_config()
    gallery = FaceGallery.load(cfg.enrol.gallery_path)
    if args.remove:
        gallery.remove(args.remove)
        gallery.save(cfg.enrol.gallery_path)
        print(f"removed {args.remove}; {len(gallery)} people enrolled")
        return 0

    if args.photos is None or not args.photos.is_dir():
        parser.error("--photos must be a folder")
    images = {p.name: cv2.imread(str(p)) for p in sorted(args.photos.iterdir())
              if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    result = enrol_person(FaceAnalyzer(cfg), args.name, images, cfg)
    for label, reason in result.rejected.items():
        print(f"  rejected {label}: {reason}")
    if not result.ok:
        print(f"NOT enrolled: {args.name}")
        return 1
    gallery.add(args.name, result.embeddings)
    gallery.save(cfg.enrol.gallery_path)
    print(f"enrolled {args.name} from {result.used} photos; {len(gallery)} people enrolled")
    return 0


if __name__ == "__main__":
    sys.exit(main())
