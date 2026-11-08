"""Multi-camera benchmark: one process with shared models vs one process per camera.

Needs the fake cameras running (public clips):
    uv run python scripts/fake_camera.py --streams mot02=~/hg-data/videos/MOT17-02.mp4 \\
        mot04=~/hg-data/videos/MOT17-04.mp4 mot09=~/hg-data/videos/MOT17-09.mp4 cam1=~/hg-data/videos/coco_loop.mp4
    uv run python scripts/bench_multicam.py --seconds 120

Each run is `python -m homeguard.main` under scripts/vram_watch.py (nvidia-smi per process tree).
Per camera: processed fps, grab->done latency, events; per process: CPU %, VRAM. mot09 plays the
door camera (face recognition on). Results: ~/hg-data/logs/bench_multicam_<stamp>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from homeguard.config import REPO_ROOT, data_dir

CAMERAS = ["mot02", "mot04", "mot09", "replay"]
FACE = "mot09"


def command(cameras: list[str], seconds: float, stats: Path, batch: bool = True, extra: list[str] | None = None,
            profile: str = "nvidia_cuda", rules: str = "configs/eval/mot17_rules.yaml",
            recognition: bool = True, storage: bool = False) -> list[str]:
    face = [FACE] if FACE in cameras and recognition else []
    return [sys.executable, str(REPO_ROOT / "scripts" / "vram_watch.py"), "--",
            sys.executable, "-m", "homeguard.main", "--cameras", *cameras, "--face-cameras", *face, *(["--recognition"] if recognition else []),
            "--profile", profile,
            "--seconds", str(seconds), "--stats-json", str(stats), "--no-snapshots", *([] if storage else ["--no-storage"]),
            "--rules", str(REPO_ROOT / rules),
            "--zones", str(REPO_ROOT / "configs/eval/mot17_zones.yaml")] + ([] if batch else ["--no-batch"]) + (extra or [])


def vram_of(output: str) -> float | None:
    m = re.search(r"peak (\d+) MB", output)
    return float(m.group(1)) if m else None


def gpu_busy() -> str:
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    return f"{out}; apps: {apps or 'none'}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--shared-only", action="store_true", help="only the one-process run, batched and not")
    parser.add_argument("--sequential-only", action="store_true",
                        help="only the one-process run with camera-by-camera detection (the default setup)")
    parser.add_argument("--profile", default="nvidia_cuda")
    parser.add_argument("--label", default="", help="added to the results file name")
    parser.add_argument("--rules", default="configs/eval/mot17_rules.yaml",
                        help="relative to the repo; configs/eval/bench_rules*.yaml include the pose-based rules")
    parser.add_argument("--no-recognition", action="store_true", help="faces + body ReID off (CPU profiles)")
    parser.add_argument("--storage", action="store_true",
                        help="database, clips and frame spool ON, in a private data folder (the cost of durable writes)")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                        help="passed on to homeguard.main (e.g. --extra --pipeline-config x.yaml)")
    args = parser.parse_args()
    tmp = data_dir() / "tmp" / "bench_multicam"
    tmp.mkdir(parents=True, exist_ok=True)
    result = {"date": datetime.now().isoformat(timespec="seconds"), "seconds": args.seconds,
              "gpu_before": gpu_busy()}

    # A) one process, all cameras, shared models: camera by camera, then batched detection
    result["profile"], result["extra"], result["rules"] = args.profile, args.extra, args.rules
    runs = (("shared_sequential", False),) if args.sequential_only else (("shared_sequential", False), ("shared_batched", True))
    for key, batch in runs:
        stats = tmp / f"{key}.json"
        env = None
        if args.storage:  # never the real database: a fresh folder that only borrows the model weights
            root = tmp / "storage_root"
            shutil.rmtree(root, ignore_errors=True)
            root.mkdir(parents=True)
            (root / "weights").symlink_to(data_dir() / "weights")
            env = dict(os.environ, HG_DATA_DIR=str(root))
        out = subprocess.run(command(CAMERAS, args.seconds, stats, batch, args.extra, args.profile, args.rules,
                                     not args.no_recognition, args.storage),
                             capture_output=True, text=True, env=env).stdout
        result[key] = {"vram_mb": vram_of(out), **json.loads(stats.read_text())}
        print(key, json.dumps(result[key], indent=1))
    if args.shared_only or args.sequential_only:
        out_path = data_dir() / "logs" / f"bench_multicam_{datetime.now():%Y%m%d_%H%M%S}{args.label}.json"
        out_path.write_text(json.dumps(result, indent=1))
        print(f"results -> {out_path}")
        return

    # B) one process per camera, all at the same time
    result["gpu_between"] = gpu_busy()
    procs = {}
    for cam in CAMERAS:
        procs[cam] = subprocess.Popen(command([cam], args.seconds, tmp / f"{cam}.json"),
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    result["per_camera"] = {}
    for cam, proc in procs.items():
        out, _ = proc.communicate()
        result["per_camera"][cam] = {"vram_mb": vram_of(out), **json.loads((tmp / f"{cam}.json").read_text())}
    result["per_camera_total_vram_mb"] = sum(v["vram_mb"] or 0 for v in result["per_camera"].values())
    result["per_camera_total_cpu_percent"] = sum(v["process_cpu_percent"] for v in result["per_camera"].values())
    print("per camera:", json.dumps(result["per_camera"], indent=1))

    out_path = data_dir() / "logs" / f"bench_multicam_{datetime.now():%Y%m%d_%H%M%S}.json"
    out_path.write_text(json.dumps(result, indent=1))
    print(f"results -> {out_path}")


if __name__ == "__main__":
    main()
