"""Benchmark YOLO26 pose models: OKS keypoint mAP on COCO val2017 people, speed and VRAM (accuracy batch).

    uv run python training/prepare_coco_pose_val.py
    uv run python scripts/benchmark_pose.py --models yolo26s-pose yolo26m-pose yolo26l-pose yolo26x-pose

Speed: batch 1, FP16, imgsz 640, frames of the synthetic COCO video (as in benchmark_detect.py), 50 warm-up + 300
timed. Accuracy: Ultralytics pose val (conf 0.001) on the 2,346 COCO val2017 images with labelled keypoints. Each
model runs in its own process so VRAM numbers do not leak between runs.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

sys.path.insert(0, str(Path(__file__).parent))
from benchmark_detect import gpu_process_memory_mb, load_frames  # noqa: E402


def run_single(model_name: str, args) -> dict:
    import torch
    from ultralytics import YOLO

    model = YOLO(str(data_dir() / "weights" / f"{model_name}.pt"))
    frames = load_frames(args.video, 350, 5)
    for f in frames[:50]:
        model.predict(f, imgsz=640, half=True, conf=0.25, verbose=False, device=0)
    times = []
    for f in frames[50:]:
        t = time.perf_counter()
        model.predict(f, imgsz=640, half=True, conf=0.25, verbose=False, device=0)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000)
    vram = gpu_process_memory_mb()
    m = model.val(data=str(args.data), imgsz=640, batch=16, conf=0.001, half=True, device=0, plots=False,
                  verbose=False, project=str(data_dir() / "runs" / "val"), name=f"{model_name}_pose", exist_ok=True)
    return {"model": model_name, "pose_map50_95": float(m.pose.map), "pose_map50": float(m.pose.map50),
            "box_map50_95": float(m.box.map), "ms_p50": float(np.percentile(times, 50)),
            "ms_p95": float(np.percentile(times, 95)), "process_vram_mb": vram}


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["yolo26s-pose", "yolo26m-pose", "yolo26l-pose", "yolo26x-pose"])
    ap.add_argument("--video", type=Path, default=data_dir() / "videos" / "coco_loop.mp4")
    ap.add_argument("--data", type=Path, default=data_dir() / "datasets" / "coco_pose_val" / "coco_pose_val.yaml")
    ap.add_argument("--single", help=argparse.SUPPRESS)
    ap.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.single:
        args.out.write_text(json.dumps(run_single(args.single, args)))
        return
    results = []
    for name in args.models:
        out = data_dir() / "tmp" / f"bench_pose_{name}.json"
        subprocess.run([sys.executable, __file__, "--single", name, "--out", str(out), "--video", str(args.video),
                        "--data", str(args.data)], check=True)
        results.append(json.loads(out.read_text()))
        out.unlink()
    import torch

    machine = {"host": platform.node(), "gpu": torch.cuda.get_device_name(0), "date": datetime.now().isoformat(timespec="seconds"),
               "command": " ".join(["uv run python scripts/benchmark_pose.py", *sys.argv[1:]])}
    report = data_dir() / "logs" / f"benchmark_pose_{datetime.now():%Y%m%d_%H%M%S}.json"
    report.write_text(json.dumps({"machine": machine, "results": results}, indent=2))
    print(machine)
    print("| Model | OKS mAP50-95 | OKS mAP50 | box mAP50-95 (person) | ms p50 / p95 (batch 1, FP16, 640) | process VRAM MB |")
    print("|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['model']} | {r['pose_map50_95']:.3f} | {r['pose_map50']:.3f} | {r['box_map50_95']:.3f} "
              f"| {r['ms_p50']:.1f} / {r['ms_p95']:.1f} | {r['process_vram_mb']} |")
    print("full results:", report)


if __name__ == "__main__":
    main()
