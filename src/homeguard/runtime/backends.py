"""Turn the PyTorch weights into the format the chosen backend runs, once per machine.

Ultralytics can export a .pt model to TensorRT (.engine), ONNX (.onnx) and OpenVINO (a folder),
and load any of them back with the same YOLO(...) API. So the "backend layer" is: export once into
<weights_dir>/exports/<backend>/..., then load the export. Exports depend on the machine (a
TensorRT engine only runs on the GPU and TensorRT version it was built for), so they are never
shared or committed.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

log = logging.getLogger(__name__)

BACKENDS = ("torch", "tensorrt", "onnx", "openvino")

# Ultralytics would otherwise pip-install missing export packages at runtime. HomeGuard declares
# its dependencies explicitly (uv extras), so a missing one must be an error, not a silent install.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def export_path(weights: Path, backend: str, imgsz: int, half: bool, int8: bool, dynamic_batch: int = 0) -> Path:
    precision = "int8" if int8 else ("fp16" if half else "fp32")
    stem = f"{weights.stem}_{imgsz}_{precision}" + (f"_dyn{dynamic_batch}" if dynamic_batch else "")
    folder = weights.parent / "exports" / backend
    if backend == "tensorrt":
        return folder / f"{stem}.engine"
    if backend == "onnx":
        return folder / f"{stem}.onnx"
    if backend == "openvino":
        return folder / f"{stem}_openvino_model"
    raise ValueError(f"unknown backend {backend!r}; use one of {BACKENDS}")


def prepare(weights: Path, backend: str, imgsz: int, half: bool, int8: bool = False,
            calibration_data: Path | None = None, dynamic_batch: int = 0) -> Path:
    """Path of the model file to load for this backend, exporting it first if needed.

    dynamic_batch > 0 exports a model that takes 1..dynamic_batch images per call (pose crops of several
    people and cameras at once); 0 = a fixed batch of 1 (the detector: one frame per call)."""
    if backend == "torch":
        return weights
    target = export_path(weights, backend, imgsz, half, int8, dynamic_batch)
    if target.exists():
        return target
    from ultralytics import YOLO

    target.parent.mkdir(parents=True, exist_ok=True)
    fmt = {"tensorrt": "engine", "onnx": "onnx", "openvino": "openvino"}[backend]
    kwargs = dict(format=fmt, imgsz=imgsz, batch=dynamic_batch or 1, verbose=False)
    if dynamic_batch:
        kwargs["dynamic"] = True  # TensorRT: an optimisation profile for batch 1..dynamic_batch
    if backend == "tensorrt":
        kwargs.update(half=half and not int8, int8=int8, device=0)
    elif backend == "openvino":
        kwargs.update(half=half and not int8, int8=int8)
    else:
        kwargs.update(simplify=True)  # ONNX: fold constants, smaller graph; FP32 for the CPU provider
    if int8:
        if calibration_data is None:
            raise ValueError("INT8 export needs calibration images (a dataset yaml)")
        kwargs["data"] = str(calibration_data)
        kwargs["fraction"] = 0.1  # 10 % of the dataset's images is plenty for calibration
    log.info("exporting %s for %s (%s) - first run on this machine, this can take minutes", weights.name, backend, kwargs)
    # Export next to the .pt (Ultralytics' choice), then move into our exports folder.
    produced = Path(YOLO(str(weights)).export(**kwargs))
    shutil.move(str(produced), str(target))
    for leftover in (weights.with_suffix(".onnx"),):  # TensorRT export leaves its intermediate ONNX
        if leftover.exists() and backend != "onnx":
            leftover.unlink()
    log.info("exported -> %s", target)
    return target
