"""Body re-identification: person crop -> 512-number appearance embedding (OSNet).

A face is only visible at the door. To know that the person now in the garden is the same one who
was recognised at the door ten minutes ago, we compare their whole-body appearance instead:
clothes, colours, build, bag. OSNet turns a person crop into a vector so that crops of the same
person (from any camera) are close and crops of different people are far apart. Like faces, the
vectors are L2-normalised, so cosine similarity is a dot product.

Appearance changes when clothes change, so these embeddings are only trusted within one day
(see identity.py).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torchreid import models
from torchreid.utils import load_pretrained_weights

from homeguard.config import CONFIG_DIR, ConfigError, data_dir, load_yaml

log = logging.getLogger(__name__)

# OSNet was trained on ImageNet-normalised RGB images.
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass(frozen=True)
class ReidConfig:
    model: str = "osnet_ain_x1_0"
    weights_dir: Path = data_dir() / "weights"
    device: str = "cuda:0"
    half: bool = True
    height: int = 256
    width: int = 128
    batch_size: int = 32
    flip: bool = False
    backend: str = "auto"   # auto = follow the detector's backend (hardware profile) | torch | tensorrt | onnx | openvino
    weights: str | None = None  # file in <weights_dir>/osnet/; None = the public <model>_msmt17.pth

    @property
    def weights_path(self) -> Path:
        return self.weights_dir / "osnet" / (self.weights or f"{self.model}_msmt17.pth")

    def export_path(self, backend: str) -> Path:
        """Per-machine export (never committed), next to the weights like the YOLO exports."""
        folder = self.weights_dir / "osnet" / "exports"
        # The weights file is part of the name, so an export of the public weights is never reused for fine-tuned ones.
        name = self.model if self.weights is None else Path(self.weights).stem  # default keeps the old export names
        stem = f"{name}_{self.height}x{self.width}_dyn{self.batch_size}"
        if backend == "tensorrt":
            return folder / "tensorrt" / f"{stem}_{'fp16' if self.half else 'fp32'}.engine"
        return folder / "onnx" / f"{stem}.onnx"  # ONNX Runtime and OpenVINO both read the ONNX file


def load_reid_config(path: Path | None = None, **overrides: object) -> ReidConfig:
    """Read configs/reid.yaml. Keyword overrides (not None) win over the file."""
    data = load_yaml(path or CONFIG_DIR / "reid.yaml")
    data.update({k: v for k, v in overrides.items() if v is not None})
    weights_dir = data.pop("weights_dir", None)
    data["weights_dir"] = Path(weights_dir).expanduser() if weights_dir else data_dir() / "weights"
    try:
        return ReidConfig(**data)
    except TypeError as e:
        raise ConfigError(f"bad reid config: {e}") from e


class ReidEncoder:
    def __init__(self, cfg: ReidConfig) -> None:
        self.cfg = cfg
        if cfg.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("reid.yaml asks for CUDA but torch sees no GPU")
        if not cfg.weights_path.is_file():
            raise FileNotFoundError(f"{cfg.weights_path} missing; run training/download_reid_models.py")
        self.device = torch.device(cfg.device)
        self.half = cfg.half and self.device.type == "cuda"
        # num_classes only sizes the training classifier head, which eval mode never uses.
        self.model = models.build_model(cfg.model, num_classes=1, pretrained=False)
        load_pretrained_weights(self.model, str(cfg.weights_path))  # skips the mismatched classifier
        self.backend = "torch" if cfg.backend == "auto" else cfg.backend
        self.runner = None
        if self.backend != "torch":
            self.runner = self._exported_runner()
            self.half = self.backend == "tensorrt" and cfg.half  # inputs stay FP32; TensorRT runs FP16 inside
        else:
            self.model.eval().to(self.device)
            if self.half:
                self.model.half()
        log.info("reid %s via %s on %s (%s)", cfg.model, self.backend, cfg.device, "FP16" if self.half else "FP32")

    def _exported_runner(self):
        from homeguard.runtime import onnx_models as om

        cfg = self.cfg
        onnx_path = self.cfg.export_path("onnx")
        if not onnx_path.exists():
            om.export_onnx(self.model, onnx_path, cfg.height, cfg.width)
        if self.backend == "onnx":
            return om.OnnxRuntimeRunner(onnx_path)
        if self.backend == "openvino":
            return om.OpenVINORunner(onnx_path)
        if self.backend == "tensorrt":
            engine = cfg.export_path("tensorrt")
            if not engine.exists():
                om.build_tensorrt_engine(onnx_path, engine, cfg.height, cfg.width, cfg.batch_size, cfg.half)
            return om.TensorRTRunner(engine, cfg.device)
        raise ValueError(f"unknown reid backend {self.backend!r}")

    def preprocess(self, crops: list[np.ndarray]) -> torch.Tensor | np.ndarray:
        """BGR crops of any size -> normalised (N, 3, H, W) tensor. Plain resize, no letterbox:
        the training crops were stretched to 256x128 the same way."""
        batch = np.stack([cv2.resize(c, (self.cfg.width, self.cfg.height)) for c in crops])
        batch = (batch[..., ::-1].astype(np.float32) / 255.0 - MEAN) / STD  # BGR -> RGB, normalise
        if self.runner is not None:
            return np.ascontiguousarray(batch.transpose(0, 3, 1, 2))  # exported runners take numpy
        tensor = torch.from_numpy(np.ascontiguousarray(batch.transpose(0, 3, 1, 2))).to(self.device)
        return tensor.half() if self.half else tensor

    @torch.inference_mode()
    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        """(N, 512) unit-length float32 embeddings, computed in batches of cfg.batch_size."""
        if not crops:
            return np.zeros((0, 512), np.float32)
        out = []
        for start in range(0, len(crops), self.cfg.batch_size):
            x = self.preprocess(crops[start:start + self.cfg.batch_size])
            if self.runner is not None:
                feats = self.runner(x)
                if self.cfg.flip:
                    feats = feats + self.runner(np.ascontiguousarray(x[..., ::-1]))
                out.append(feats / np.linalg.norm(feats, axis=1, keepdims=True))
                continue
            feats = self.model(x)
            if self.cfg.flip:  # average with the mirror image: left/right should not matter
                feats = feats + self.model(torch.flip(x, dims=[3]))
            out.append(torch.nn.functional.normalize(feats.float(), dim=1).cpu().numpy())
        return np.concatenate(out)

    def embed_boxes(self, frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Crop each xyxy box from a frame (clipped to the image) and embed them."""
        h, w = frame.shape[:2]
        crops = []
        for x1, y1, x2, y2 in np.asarray(boxes).round().astype(int):
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
            crops.append(frame[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)])
        return self.embed(crops)
