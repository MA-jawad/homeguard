"""Body keypoints for chosen people only: square crops around their tracks -> YOLO26-pose in one batch.

Before (Phase 9), the pose model ran on every whole frame, on every camera, for everybody. Two
things make that wasteful:
- the rules that use skeletons only care about some people (in a zone, near a parked bike), and
- the fight model and rules sample at 10 fps (actions.FPS), so extra pose runs are thrown away.

So the pipeline picks the people that need a skeleton (and skips a camera with nobody to look at).
Two ways to get those skeletons, chosen by `mode`:
- "frame" (default): pose on the whole frame of each camera that has someone to look at, at 640 px,
  exactly like Phase 9; skeletons are then given only to the chosen tracks.
- "crops": a square crop around each chosen person, all crops of all cameras in ONE model call.
  Measured on the lab PC (docs/metrics.md): about 1 ms PER CROP even with TensorRT, because the
  per-crop work (cutting, resizing, Ultralytics' per-image results) dominates, while one whole
  frame costs about 5 ms for everybody in it. Crops only win with one or two people, so they are
  an option, not the default.

Each crop / frame can contain other people; the skeleton whose box overlaps the track's box most
(IoU >= min_iou) is kept, in frame pixels.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from homeguard.runtime.backends import prepare

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PoseRequest:
    """One person whose skeleton we want: which frame, and the track's box (x1, y1, x2, y2)."""
    frame_index: int
    box: np.ndarray


@dataclass(frozen=True)
class PoseResult:
    box: np.ndarray   # the POSE model's box, frame pixels (the fight model was trained on these)
    kps: np.ndarray   # (17, 3): x, y (frame pixels), confidence


def square_crop_box(box: np.ndarray, pad: float) -> tuple[int, int, int]:
    """A square around the box: side = longest side x (1 + 2 * pad), same centre.
    Square, so every crop resizes to the same input without distortion and they batch together."""
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return int(round(cx - side / 2)), int(round(cy - side / 2)), max(int(round(side)), 2)


def cut_square(frame: np.ndarray, x0: int, y0: int, side: int, size: int) -> np.ndarray:
    """The square [x0, x0+side) x [y0, y0+side) resized to size x size. Parts outside the frame are
    grey (114, Ultralytics' own padding colour), so the person keeps their place in the crop."""
    h, w = frame.shape[:2]
    out = np.full((side, side, 3), 114, np.uint8)
    sx1, sy1, sx2, sy2 = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    if sx2 > sx1 and sy2 > sy1:
        out[sy1 - y0:sy2 - y0, sx1 - x0:sx2 - x0] = frame[sy1:sy2, sx1:sx2]
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)


class PoseEstimator:
    def __init__(self, weights: Path, device: str, backend: str = "torch", imgsz: int = 320,
                 half: bool = True, pad: float = 0.15, conf: float = 0.25, min_iou: float = 0.5,
                 max_batch: int = 16, mode: str = "frame", frame_imgsz: int = 640) -> None:
        from ultralytics import YOLO

        if mode not in ("frame", "crops"):
            raise ValueError(f"pose mode must be frame or crops, not {mode!r}")
        self.mode, self.frame_imgsz = mode, frame_imgsz
        if mode == "frame":
            imgsz, max_batch = frame_imgsz, 1  # one frame per call, like the detector
        self.imgsz, self.pad, self.conf, self.min_iou = imgsz, pad, conf, min_iou
        self.device, self.backend = device, backend
        self.half = half and (device.startswith("cuda") or backend == "tensorrt")
        self.max_batch = max_batch if backend in ("torch", "tensorrt", "openvino") else 1
        if not weights.exists():
            YOLO(str(weights))  # first run: download the official .pt into weights_dir
        if backend == "torch":
            self.model = YOLO(str(weights))
        else:
            # Exported per machine, with a dynamic batch so all crops of a round go in one call.
            path = prepare(weights, backend, imgsz, self.half, dynamic_batch=self.max_batch if mode == "crops" else 0)
            self.model = YOLO(str(path), task="pose")
        log.info("pose %s via %s on %s (%s, %s, %d px)", weights.name, backend, device,
                 "FP16" if self.half else "FP32", mode, imgsz)

    def warmup(self) -> None:
        """First calls compile kernels / pick algorithms; do it before timing starts."""
        dummy = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        for n in sorted({1, min(4, self.max_batch)}):
            self._predict([dummy] * n)

    def _predict(self, crops: list[np.ndarray]):
        kwargs = {"quantize": 16 if self.half else 32} if self.backend == "torch" else {}
        results = []
        for start in range(0, len(crops), self.max_batch):
            results += self.model.predict(crops[start:start + self.max_batch], imgsz=self.imgsz, conf=self.conf,
                                          device=self.device, verbose=False, **kwargs)
        return results

    def estimate(self, frames: list[np.ndarray], requests: list[PoseRequest]) -> tuple[list[PoseResult | None], float]:
        """One skeleton (or None) per request, plus the milliseconds the whole call took."""
        start = time.perf_counter()
        if not requests:
            return [], 0.0
        if self.mode == "frame":
            return self._estimate_frames(frames, requests), (time.perf_counter() - start) * 1000
        squares, crops = [], []
        for r in requests:
            x0, y0, side = square_crop_box(r.box, self.pad)
            squares.append((x0, y0, side))
            crops.append(cut_square(frames[r.frame_index], x0, y0, side, self.imgsz))
        out: list[PoseResult | None] = []
        for r, (x0, y0, side), res in zip(requests, squares, self._predict(crops)):
            if res.keypoints is None or not len(res.boxes):
                out.append(None)
                continue
            scale = side / self.imgsz  # crop pixels -> frame pixels
            boxes = res.boxes.xyxy.cpu().numpy() * scale + [x0, y0, x0, y0]
            ious = sv.box_iou_batch(np.asarray(r.box, float)[None], boxes)[0]
            j = int(np.argmax(ious))
            if ious[j] < self.min_iou:
                out.append(None)
                continue
            kps = res.keypoints.data[j].cpu().numpy().copy()
            kps[:, 0] = kps[:, 0] * scale + x0
            kps[:, 1] = kps[:, 1] * scale + y0
            out.append(PoseResult(boxes[j], kps))
        return out, (time.perf_counter() - start) * 1000

    def _estimate_frames(self, frames: list[np.ndarray], requests: list[PoseRequest]) -> list[PoseResult | None]:
        """Whole-frame mode: one pose call per frame that has at least one request."""
        out: list[PoseResult | None] = [None] * len(requests)
        for n in sorted({r.frame_index for r in requests}):
            res = self._predict([frames[n]])[0]
            if res.keypoints is None or not len(res.boxes):
                continue
            boxes = res.boxes.xyxy.cpu().numpy()
            kps = res.keypoints.data.cpu().numpy()
            for k, r in enumerate(requests):
                if r.frame_index != n:
                    continue
                ious = sv.box_iou_batch(np.asarray(r.box, float)[None], boxes)[0]
                j = int(np.argmax(ious))
                if ious[j] >= self.min_iou:
                    out[k] = PoseResult(boxes[j], kps[j])
        return out
