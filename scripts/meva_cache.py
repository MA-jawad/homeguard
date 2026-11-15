"""Run detector + tracker + pose once per MEVA clip of a split and cache the result (homeguard/replay.py).

    uv run python scripts/meva_cache.py dev_seen dev_labelled
    uv run python scripts/meva_cache.py test_unseen test_seen_cameras    # only after the rules are frozen

Restartable: clips already cached are skipped. Output: ~/hg-data/cache/meva/<clip>.pkl.gz.
The cache is built with the camera-motion veto OFF: it stores what the detector, tracker and pose model saw. The
veto is applied when the cache is replayed, from <clip>.motion.json (scripts/meva_motion.py), so one cache serves
runs with and without it. `--redo .G339` rebuilds the clips whose name contains that text.
Other models (configs/eval/model_sets.yaml): HG_EVAL_MODELS=pose_x uv run python scripts/meva_cache.py ... -> cache/meva_pose_x.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from homeguard import eval_models
from homeguard.config import CONFIG_DIR, data_dir, load_yaml
from homeguard.logging_setup import setup_logging
from homeguard.pipeline import Pipeline, load_pipeline_config
from homeguard.replay import build_cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("splits", nargs="+")
    parser.add_argument("--profile-backend", default="torch", help="detector / pose backend; torch = same as the 2026-11-03 run")
    parser.add_argument("--redo", help="rebuild the caches of clips whose name contains this text")
    args = parser.parse_args()
    setup_logging(level="WARNING")
    splits = load_yaml(CONFIG_DIR / "eval" / "meva_splits.yaml")
    folder, cache = data_dir() / "datasets" / "meva", eval_models.cache_dir("meva")
    redone = cache / "redone.txt"  # a --redo that is interrupted and re-run must not rebuild a clip twice
    already = set(redone.read_text().split()) if redone.exists() else set()
    for split in args.splits:
        for c in splits[split]:
            video = folder / Path(c["key"]).name
            out = cache / f"{c['stem']}.pkl.gz"
            redo = bool(args.redo) and args.redo in c["stem"] and c["stem"] not in already
            if out.exists() and not redo:
                continue
            camera = c["stem"].split(".")[-1]
            cfg = load_pipeline_config(cameras=[camera], snapshots=False, pose_scope="all", motion_veto=False,
                                       event_dir=str(data_dir() / "tmp" / "meva_cache"), pose_model=eval_models.pose_model())
            pipe = Pipeline(cfg, with_face=False, with_reid=False, with_actions=True,
                            detector_overrides={**eval_models.detector_overrides(), "backend": args.profile_backend})
            t0 = time.monotonic()
            build_cache(pipe, camera, video, out)  # atomic: it replaces an old file only when the new one is complete
            if redo:
                with redone.open("a") as f:
                    f.write(c["stem"] + "\n")
            print(split, c["stem"], round(time.monotonic() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
