"""Camera-motion times per MEVA clip, for replaying caches with the camera-motion veto (homeguard/replay.py).

    uv run --no-sync python scripts/meva_motion.py dev_seen dev_labelled test_unseen test_seen_cameras fresh

For every clip it runs the same measurement as the live pipeline (vision/camera_motion.py) on the frames the cache
was built from (10 per second) and writes ~/hg-data/cache/meva/<clip>.motion.json: the times, in seconds from the
start of the clip, at which the camera counted as moving. The file does not depend on the detector or pose model,
so every model set reads it from the same folder. CPU only, several clips in parallel; restartable.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from camera_motion_scan import scan
from homeguard.config import CONFIG_DIR, data_dir, load_yaml
from homeguard.storage import atomic
from homeguard.vision.camera_motion import veto_times


def motion_file(stem: str) -> Path:
    return data_dir() / "cache" / "meva" / f"{stem}.motion.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("splits", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    splits = load_yaml(CONFIG_DIR / "eval" / "meva_splits.yaml")
    todo = {c["stem"]: data_dir() / "datasets" / "meva" / Path(c["key"]).name
            for split in args.splits for c in splits[split] if not motion_file(c["stem"]).exists()}
    with ProcessPoolExecutor(args.workers) as pool:
        for stem, (_, rows) in zip(todo, pool.map(scan, [(str(v), 10.0) for v in todo.values()])):
            times = veto_times([tuple(r) for r in rows])
            atomic.write_text(motion_file(stem), json.dumps(times))
            print(stem, len(times), "moving samples", flush=True)


if __name__ == "__main__":
    main()
