"""Benchmark the detector on every backend and precision this machine supports (Phase 8 profiles).

    uv run python scripts/bench_profiles.py                     # all configs below
    uv run python scripts/bench_profiles.py --only cpu_openvino_s_int8

Each config runs in its OWN subprocess (memory of one run must not leak into the next). CPU configs
hide the GPU (CUDA_VISIBLE_DEVICES="") and run twice: with all CPU threads, and pinned to 4 cores
(taskset), which is closer to a typical home mini-PC.

Per config: export time (first run), latency per frame (batch 1, 300 frames from the COCO loop
video, after 30 warm-up), mAP50-95 / mAP50 for our 4 classes on a FIXED 1000-image subset of COCO
val2017 (the same images for every config), and nvidia-smi VRAM for GPU configs.
Results: ~/hg-data/logs/bench_profiles_<stamp>.json + a markdown table.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from homeguard.config import data_dir

COCO = data_dir() / "datasets" / "coco_val2017"
SUBSET_YAML = COCO / "coco_val_4cls_1k.yaml"
FULL_YAML = COCO / "coco_val_4cls.yaml"

# name: (model, backend, half, int8, device)
CONFIGS = {
    "gpu_torch_n_fp16": ("yolo26n.pt", "torch", True, False, "cuda:0"),
    "gpu_torch_s_fp16": ("yolo26s.pt", "torch", True, False, "cuda:0"),
    "gpu_torch_m_fp16": ("yolo26m.pt", "torch", True, False, "cuda:0"),
    "gpu_trt_n_fp16": ("yolo26n.pt", "tensorrt", True, False, "cuda:0"),
    "gpu_trt_s_fp16": ("yolo26s.pt", "tensorrt", True, False, "cuda:0"),
    "gpu_trt_m_fp16": ("yolo26m.pt", "tensorrt", True, False, "cuda:0"),
    "gpu_trt_m_int8": ("yolo26m.pt", "tensorrt", False, True, "cuda:0"),
    "cpu_torch_n": ("yolo26n.pt", "torch", False, False, "cpu"),
    "cpu_onnx_n": ("yolo26n.pt", "onnx", False, False, "cpu"),
    "cpu_onnx_s": ("yolo26s.pt", "onnx", False, False, "cpu"),
    "cpu_openvino_n": ("yolo26n.pt", "openvino", False, False, "cpu"),
    "cpu_openvino_s": ("yolo26s.pt", "openvino", False, False, "cpu"),
    "cpu_openvino_m": ("yolo26m.pt", "openvino", False, False, "cpu"),
    "cpu_openvino_n_int8": ("yolo26n.pt", "openvino", False, True, "cpu"),
    "cpu_openvino_s_int8": ("yolo26s.pt", "openvino", False, True, "cpu"),
    "cpu_openvino_m_int8": ("yolo26m.pt", "openvino", False, True, "cpu"),
}


def make_subset(n: int = 1000) -> None:
    """A fixed list of the first n val images (sorted names), as an Ultralytics dataset yaml."""
    if SUBSET_YAML.exists():
        return
    images = sorted((COCO / "images" / "val2017").glob("*.jpg"))[:n]
    listing = COCO / "val_1k.txt"
    listing.write_text("\n".join(str(p) for p in images) + "\n")
    text = FULL_YAML.read_text().replace("train: images/val2017", "train: val_1k.txt").replace(
        "val: images/val2017", "val: val_1k.txt")
    SUBSET_YAML.write_text(text)


def gpu_mb() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except OSError:
        return None
    for line in out.strip().splitlines():
        pid, used = (x.strip() for x in line.split(","))
        if int(pid) == os.getpid():
            return float(used)
    return None


def run_one(name: str) -> dict:
    """Runs inside the subprocess."""
    from homeguard.vision.detect import Detector, load_detector_config
    sys.path.insert(0, str(Path(__file__).parent))
    from benchmark_detect import load_frames

    model, backend, half, int8, device = CONFIGS[name]
    t0 = time.perf_counter()
    det = Detector(load_detector_config(model=model, backend=backend, half=half, int8=int8, device=device,
                                        calibration_data=str(FULL_YAML)))
    load_s = time.perf_counter() - t0
    frames = load_frames(data_dir() / "videos" / "coco_loop.mp4", 330, 6)
    for f in frames[:30]:
        det.detect(f)
    ms = []
    for f in frames[30:]:
        t = time.perf_counter()
        det.detect(f)
        ms.append((time.perf_counter() - t) * 1000)
    vram = gpu_mb() if device.startswith("cuda") else None
    metrics = det.model.val(data=str(SUBSET_YAML), imgsz=det.cfg.imgsz, batch=1, conf=0.001,
                            classes=det.cfg.class_ids, device=device, verbose=False, plots=False,
                            **({"half": half} if backend == "torch" else {}))
    return {"name": name, "model": model, "backend": backend, "precision": "int8" if int8 else ("fp16" if half else "fp32"),
            "device": device, "load_or_export_s": round(load_s, 1),
            "ms_p50": round(float(np.percentile(ms, 50)), 2), "ms_p95": round(float(np.percentile(ms, 95)), 2),
            "fps": round(1000 / float(np.mean(ms)), 1), "vram_mb": vram,
            "map50_95": round(float(metrics.box.map), 4), "map50": round(float(metrics.box.map50), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", help="config names")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--threads", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        print("RESULT " + json.dumps(run_one(args.child)))
        return
    make_subset()
    results = []
    for name in args.only or CONFIGS:
        cpu = CONFIGS[name][4] == "cpu"
        for threads in ((0, 4) if cpu else (0,)):
            env = dict(os.environ, YOLO_AUTOINSTALL="false")
            cmd = [sys.executable, __file__, "--child", name]
            if cpu:
                env["CUDA_VISIBLE_DEVICES"] = ""  # really no GPU in this process
            if threads:
                cmd = ["taskset", "-c", ",".join(str(i) for i in range(threads))] + cmd
                env.update(OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads))
            out = subprocess.run(cmd, env=env, capture_output=True, text=True)
            line = next((l for l in out.stdout.splitlines() if l.startswith("RESULT ")), None)
            if line is None:
                print(f"{name}: FAILED\n{out.stderr[-2000:]}")
                results.append({"name": name, "threads": threads or "all", "error": out.stderr[-500:]})
                continue
            r = json.loads(line[7:]) | {"cpu_threads": threads or "all"}
            results.append(r)
            print(json.dumps(r))
    out = data_dir() / "logs" / f"bench_profiles_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
