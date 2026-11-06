"""YOLO26 object detector that returns supervision.Detections for our 4 classes.

Why a wrapper around Ultralytics instead of calling it everywhere:
- one place reads configs/detector.yaml (model, FP16, threshold, classes);
- the rest of the pipeline (tracker, zones, rules) only sees supervision.Detections, so the
  detector could be swapped (ONNX/TensorRT in phase 9) without touching anything else;
- it reports per-stage timings, which the benchmark and the live overlay need.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import supervision as sv
import torch
from ultralytics import YOLO

from homeguard.config import CONFIG_DIR, ConfigError, data_dir, load_yaml
from homeguard.runtime.backends import BACKENDS, prepare

log = logging.getLogger(__name__)

SEAT_CLASSES = (13, 56, 57)  # COCO: bench, chair, couch


@dataclass(frozen=True)
class DetectorConfig:
    model: str
    weights_dir: Path
    device: str = "cuda:0"
    half: bool = True
    imgsz: int = 640
    conf: float = 0.35
    max_det: int = 100
    classes: dict[str, int] | None = None  # name -> model class id
    backend: str = "torch"   # torch | tensorrt | onnx | openvino (runtime/backends.py); usually set by the profile
    int8: bool = False       # INT8 export (tensorrt/openvino) calibrated on calibration_data
    calibration_data: str | None = None

    @property
    def weights_path(self) -> Path:
        return self.weights_dir / self.model

    @property
    def class_ids(self) -> list[int]:
        return sorted((self.classes or {}).values())


def load_detector_config(path: Path | None = None, **overrides: object) -> DetectorConfig:
    """Read configs/detector.yaml. Keyword overrides (e.g. model=..., half=False) win over the file."""
    data = load_yaml(path or CONFIG_DIR / "detector.yaml")
    data.update({k: v for k, v in overrides.items() if v is not None})
    weights_dir = data.pop("weights_dir", None)
    data["weights_dir"] = Path(weights_dir).expanduser() if weights_dir else data_dir() / "weights"
    if "model" not in data:
        raise ConfigError("detector.yaml needs a 'model' entry")
    if data.get("backend", "torch") not in BACKENDS:
        raise ConfigError(f"detector backend must be one of {BACKENDS}")
    try:
        return DetectorConfig(**data)
    except TypeError as e:
        raise ConfigError(f"bad detector config: {e}") from e


@dataclass(frozen=True)
class StageTimes:
    """Milliseconds per stage for one frame.

    preprocess / inference / postprocess come from Ultralytics' own timers (they synchronise
    the GPU, so inference is real GPU time, not just the time to queue the work).
    convert is our step from Ultralytics results to supervision.Detections.
    """

    preprocess: float
    inference: float
    postprocess: float
    convert: float
    total: float  # wall time of the whole call, measured around everything


class Detector:
    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        if cfg.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("detector.yaml asks for CUDA but torch sees no GPU")
        # FP16 only makes sense on GPU; on CPU Ultralytics would ignore it anyway.
        self.half = cfg.half and (cfg.device.startswith("cuda") or cfg.backend == "tensorrt")
        cfg.weights_dir.mkdir(parents=True, exist_ok=True)
        if cfg.backend == "torch":
            # Passing a full path makes Ultralytics download official weights into weights_dir
            # instead of the current folder (which would be the repo).
            self.model = YOLO(str(cfg.weights_path))
        else:
            if not cfg.weights_path.exists():
                YOLO(str(cfg.weights_path))  # first run: download the .pt, then export it
            calib = Path(cfg.calibration_data).expanduser() if cfg.calibration_data else None
            path = prepare(cfg.weights_path, cfg.backend, cfg.imgsz, self.half, cfg.int8, calib)
            self.model = YOLO(str(path), task="detect")
        self.names: dict[int, str] = self.model.names
        precision = "INT8" if cfg.int8 else ("FP16" if self.half else "FP32")
        log.info("detector %s via %s on %s (%s, imgsz %d), classes %s", cfg.model, cfg.backend, cfg.device,
                 precision, cfg.imgsz, cfg.classes)

    def warmup(self, frame: np.ndarray, n: int = 10) -> None:
        """First calls are slow (CUDA kernels compiled and picked, memory allocated): run them early."""
        for _ in range(n):
            self.detect(frame)

    def detect(self, frame: np.ndarray) -> sv.Detections:
        return self.detect_timed(frame)[0]

    def detect_batch(self, frames: list[np.ndarray]) -> tuple[list[sv.Detections], float]:
        """Several frames (one per camera) in ONE model call; returns detections and total ms.

        One call keeps the GPU busy with one bigger job instead of several small ones, each with its own
        launch and synchronisation overhead. Exported engines here have a fixed batch of 1, so they
        fall back to one call per frame."""
        start = time.perf_counter()
        if self.cfg.backend != "torch" or len(frames) == 1:
            out = [self.detect(f) for f in frames]
        else:
            results = self.model.predict(frames, imgsz=self.cfg.imgsz, conf=self.cfg.conf,
                                         classes=self.cfg.class_ids or None, max_det=self.cfg.max_det,
                                         device=self.cfg.device, verbose=False,
                                         quantize=16 if self.half else 32)
            out = [sv.Detections.from_ultralytics(r) for r in results]
        return out, (time.perf_counter() - start) * 1000

    def detect_seats(self, frame: np.ndarray, conf: float = 0.25) -> np.ndarray:
        """Chairs, benches and couches, (N, 4) xyxy. Called rarely (a seat does not move), to tell someone
        sitting from someone crouching: the model already knows these classes, so it costs one extra call."""
        kwargs = {"quantize": 16 if self.half else 32} if self.cfg.backend == "torch" else {}
        r = self.model.predict(frame, imgsz=self.cfg.imgsz, conf=conf, classes=list(SEAT_CLASSES), max_det=50,
                               device=self.cfg.device, verbose=False, **kwargs)[0]
        return r.boxes.xyxy.cpu().numpy()

    def detect_timed(self, frame: np.ndarray) -> tuple[sv.Detections, StageTimes]:
        """Detect on one BGR frame (as OpenCV gives it). Boxes are in the frame's own pixels."""
        start = time.perf_counter()
        result = self.model.predict(
            frame,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf,
            classes=self.cfg.class_ids or None,  # filter inside Ultralytics, before NMS/top-k
            max_det=self.cfg.max_det,
            device=self.cfg.device,
            verbose=False,
            # Precision of an exported model is fixed at export; only PyTorch takes it per call.
            **({"quantize": 16 if self.half else 32} if self.cfg.backend == "torch" else {}),
        )[0]
        t_convert = time.perf_counter()
        detections = sv.Detections.from_ultralytics(result)  # also fills data["class_name"]
        end = time.perf_counter()
        speed = result.speed  # ms per stage, measured by Ultralytics
        times = StageTimes(
            preprocess=speed["preprocess"],
            inference=speed["inference"],
            postprocess=speed["postprocess"],
            convert=(end - t_convert) * 1000,
            total=(end - start) * 1000,
        )
        return detections, times
