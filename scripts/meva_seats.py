"""Seat map per MEVA clip: chairs, benches and couches found by the detector every 30 s, as the live pipeline does.

    uv run python scripts/meva_seats.py dev_seen dev_labelled

Restartable. Output: ~/hg-data/cache/meva/<clip>.seats.json, a list of [time, x1, y1, x2, y2].
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from homeguard import eval_models
from homeguard.config import CONFIG_DIR, data_dir, load_yaml
from homeguard.logging_setup import setup_logging
from homeguard.storage import atomic
from homeguard.vision.detect import Detector, load_detector_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("splits", nargs="+")
    parser.add_argument("--every-s", type=float, default=30.0)
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--tiles", type=int, default=2, help="crops per axis on top of the whole frame (0 = whole frame only)")
    parser.add_argument("--suffix", default=".seats.json", help="output file suffix, to compare scan settings")
    args = parser.parse_args()
    setup_logging(level="WARNING")
    detector = Detector(load_detector_config(**eval_models.detector_overrides()))
    defaults = (args.every_s, args.conf, args.tiles, args.suffix) == (30.0, 0.10, 2, ".seats.json")
    splits = load_yaml(CONFIG_DIR / "eval" / "meva_splits.yaml")
    for split in args.splits:
        for c in splits[split]:
            # Held-out splits only with the frozen scan settings (another model set may scan them, unchanged).
            if (split.startswith("test") or split.startswith("fresh")) and not (defaults and eval_models.name() != "baseline"):
                raise SystemExit("seat scans are compared on dev only; run held-out splits with the frozen settings")
            out = eval_models.cache_dir("meva") / f"{c['stem']}{args.suffix}"
            if out.exists():
                continue
            cap = cv2.VideoCapture(str(data_dir() / "datasets" / "meva" / Path(c["key"]).name))
            fps, n = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            seats = []
            for frame_no in range(0, n, int(args.every_s * fps)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
                ok, frame = cap.read()
                if ok:
                    seats += [[frame_no / fps, *map(float, b)] for b in detector.detect_seats(frame, args.conf, args.tiles)]
            cap.release()
            atomic.write_text(out, json.dumps(seats))
            print(split, c["stem"], len(seats), flush=True)


if __name__ == "__main__":
    main()
