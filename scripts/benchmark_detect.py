"""Benchmark YOLO26 n/s/m in FP32 and FP16: speed, per-stage latency, peak VRAM, and mAP.

Speed: frames from the synthetic COCO video (~/hg-data/videos/coco_loop.mp4), one at a time
(batch 1, like the live pipeline), 50 warm-up frames then 300 timed frames.
Accuracy: Ultralytics val on the prepared COCO val2017 (5000 images, labels for our 4 classes).

Each model/precision runs in its OWN subprocess. Otherwise memory kept by PyTorch's caching
allocator from one run would leak into the next run's "peak VRAM".

    uv run python scripts/benchmark_detect.py                   # all 6 runs, speed + mAP
    uv run python scripts/benchmark_detect.py --models yolo26n --no-map
    # accuracy batch: sizes x input sizes, FP16, COCO 4-class + MOT17 person mAP
    uv run python scripts/benchmark_detect.py --models yolo26m yolo26l yolo26x --precisions fp16 \
        --imgsz 640 960 1280 --mot17
Results: ~/hg-data/logs/benchmark_detect_<timestamp>.json and a markdown table on stdout.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

log = logging.getLogger("benchmark_detect")

RUNTIME_VRAM_BUDGET_MB = 5 * 1024  # the laptop must run everything in under 5 GB


def load_frames(video: Path, count: int, step: int) -> list[np.ndarray]:
    """Every `step`-th frame, so the frames cover many different COCO images, not one slide."""
    cap = cv2.VideoCapture(str(video))
    frames: list[np.ndarray] = []
    index = 0
    while len(frames) < count:
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop the video if it is short
            index = 0
            continue
        if index % step == 0:
            frames.append(frame)
        index += 1
    cap.release()
    return frames


def gpu_process_memory_mb() -> float | None:
    """Memory nvidia-smi charges to this process: CUDA context + PyTorch pool + cuDNN workspace.

    This is the honest number for "does it fit on the laptop", bigger than what PyTorch reports.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.strip().splitlines():
        pid, used = (x.strip() for x in line.split(","))
        if int(pid) == os.getpid():
            return float(used)
    return None


def percentiles(values: list[float]) -> dict[str, float]:
    arr = np.array(values)
    return {"p50": float(np.percentile(arr, 50)), "p95": float(np.percentile(arr, 95)), "mean": float(arr.mean())}


def run_single(model: str, half: bool, imgsz: int, args: argparse.Namespace) -> dict:
    """One model + precision. Runs inside a fresh subprocess."""
    import torch

    from homeguard.vision.detect import Detector, load_detector_config

    frames = load_frames(args.video, args.warmup + args.frames, args.frame_step)
    cfg = load_detector_config(model=f"{model}.pt", half=half, imgsz=imgsz)
    torch.cuda.reset_peak_memory_stats()
    det = Detector(cfg)

    for frame in frames[: args.warmup]:
        det.detect(frame)

    stages: dict[str, list[float]] = {k: [] for k in ("preprocess", "inference", "postprocess", "convert", "total")}
    boxes = 0
    start = time.perf_counter()
    for frame in frames[args.warmup:]:
        detections, t = det.detect_timed(frame)
        boxes += len(detections)
        for k in stages:
            stages[k].append(getattr(t, k))
    elapsed = time.perf_counter() - start

    result = {
        "model": model,
        "precision": "FP16" if half else "FP32",
        "imgsz": cfg.imgsz,
        "conf": cfg.conf,
        "timed_frames": len(frames) - args.warmup,
        "fps": (len(frames) - args.warmup) / elapsed,
        "stages_ms": {k: percentiles(v) for k, v in stages.items()},
        "boxes_per_frame": boxes / (len(frames) - args.warmup),
        # PyTorch's view: tensors (allocated) and the pool it holds (reserved).
        "torch_peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
        "torch_peak_reserved_mb": torch.cuda.max_memory_reserved() / 2**20,
        # Whole process as the driver sees it, read right after the timed loop.
        "process_vram_mb": gpu_process_memory_mb(),
    }

    if args.map:
        # conf=0.001 is the standard for mAP: the curve needs low-score boxes too.
        # Our 4 classes keep their COCO ids, and only they have labels, so the mean over
        # classes-with-labels is exactly the 4-class mAP.
        metrics = det.model.val(
            data=str(args.data), imgsz=cfg.imgsz, batch=args.val_batch, conf=0.001,
            quantize=16 if half else 32, device=cfg.device, plots=False, verbose=False,
            project=str(data_dir() / "runs" / "val"), name=f"{model}_{result['precision']}", exist_ok=True,
        )
        names = det.model.names
        result["map50_95"] = float(metrics.box.map)
        result["map50"] = float(metrics.box.map50)
        result["per_class_map50_95"] = {
            names[int(c)]: float(metrics.box.maps[int(c)]) for c in metrics.box.ap_class_index
        }
    if args.mot17:
        # MOT17 frames (training/prepare_mot17_det.py) only label people, so score the person class only.
        mot = det.model.val(
            data=str(args.mot17_data), imgsz=cfg.imgsz, batch=args.val_batch, conf=0.001, classes=[0],
            quantize=16 if half else 32, device=cfg.device, plots=False, verbose=False,
            project=str(data_dir() / "runs" / "val"), name=f"{model}_{cfg.imgsz}_mot17", exist_ok=True,
        )
        result["mot17_person_map50_95"] = float(mot.box.map)
        result["mot17_person_map50"] = float(mot.box.map50)
        result["mot17_person_recall"] = float(mot.box.mr)
    return result


def markdown_table(results: list[dict]) -> str:
    lines = [
        "| Model | Prec. | imgsz | FPS | total p50 / p95 ms | pre p50 | infer p50 / p95 ms | post p50 | process VRAM MB | torch peak alloc MB | mAP50-95 | mAP50 | MOT17 person mAP50-95 / mAP50 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        s = r["stages_ms"]
        vram = f"{r['process_vram_mb']:.0f}" if r["process_vram_mb"] is not None else "n/a"
        lines.append(
            f"| {r['model']} | {r['precision']} | {r['imgsz']} | {r['fps']:.1f} "
            f"| {s['total']['p50']:.1f} / {s['total']['p95']:.1f} | {s['preprocess']['p50']:.1f} "
            f"| {s['inference']['p50']:.1f} / {s['inference']['p95']:.1f} | {s['postprocess']['p50']:.1f} "
            f"| {vram} | {r['torch_peak_allocated_mb']:.0f} "
            f"| {r.get('map50_95', float('nan')):.3f} | {r.get('map50', float('nan')):.3f} "
            f"| {r.get('mot17_person_map50_95', float('nan')):.3f} / {r.get('mot17_person_map50', float('nan')):.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["yolo26n", "yolo26s", "yolo26m"])
    parser.add_argument("--precisions", nargs="+", default=["fp32", "fp16"], choices=["fp32", "fp16"])
    parser.add_argument("--video", type=Path, default=data_dir() / "videos" / "coco_loop.mp4")
    parser.add_argument("--data", type=Path, default=data_dir() / "datasets" / "coco_val2017" / "coco_val_4cls.yaml")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--frame-step", type=int, default=5, help="take every Nth video frame")
    parser.add_argument("--val-batch", type=int, default=16)
    parser.add_argument("--imgsz", nargs="+", type=int, default=[640])
    parser.add_argument("--mot17", action="store_true", help="also person mAP on MOT17 frames")
    parser.add_argument("--mot17-data", type=Path,
                        default=data_dir() / "datasets" / "mot17_det" / "mot17_det_all.yaml")
    parser.add_argument("--no-map", dest="map", action="store_false", help="skip the COCO mAP (speed only)")
    parser.add_argument("--single", nargs=3, metavar=("MODEL", "PRECISION", "IMGSZ"), help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    setup_logging()

    if args.single:  # child process: run one config, write JSON, exit
        model, precision, imgsz = args.single
        args.out.write_text(json.dumps(run_single(model, precision == "fp16", int(imgsz), args)), encoding="utf-8")
        return

    import torch  # parent only needs it for the machine description

    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    tmp_dir = data_dir() / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    results = []
    runs = [(m, p, s) for m in args.models for s in args.imgsz for p in args.precisions]
    for model, precision, imgsz in runs:
        if True:  # one fresh process per run (see module docstring)
            out = tmp_dir / f"bench_{model}_{precision}_{imgsz}_{stamp}.json"
            cmd = [sys.executable, __file__, "--single", model, precision, str(imgsz), "--out", str(out),
                   "--video", str(args.video), "--data", str(args.data), "--warmup", str(args.warmup),
                   "--frames", str(args.frames), "--frame-step", str(args.frame_step),
                   "--val-batch", str(args.val_batch), "--mot17-data", str(args.mot17_data)]
            cmd += ([] if args.map else ["--no-map"]) + (["--mot17"] if args.mot17 else [])
            log.info("running %s %s imgsz %d", model, precision, imgsz)
            subprocess.run(cmd, check=True)
            results.append(json.loads(out.read_text(encoding="utf-8")))
            out.unlink()

    machine = {
        "host": platform.node(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "date": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(["uv run python scripts/benchmark_detect.py", *sys.argv[1:]]),
        "video": str(args.video),
    }
    report = data_dir() / "logs" / f"benchmark_detect_{stamp}.json"
    report.write_text(json.dumps({"machine": machine, "results": results}, indent=2), encoding="utf-8")

    print(f"\n{machine}\n")
    print(markdown_table(results))
    for r in results:
        over = r["process_vram_mb"] is not None and r["process_vram_mb"] > RUNTIME_VRAM_BUDGET_MB
        print(f"{r['model']} {r['precision']} {r['imgsz']}: process VRAM {r['process_vram_mb']} MB "
              f"{'OVER' if over else 'within'} the {RUNTIME_VRAM_BUDGET_MB} MB budget")
        if "per_class_map50_95" in r:
            print("   per-class mAP50-95:", {k: round(v, 3) for k, v in r["per_class_map50_95"].items()})
    print(f"\nfull results: {report}")


if __name__ == "__main__":
    main()
