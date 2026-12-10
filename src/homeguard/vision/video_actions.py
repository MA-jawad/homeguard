"""Whole-frame video action models (fight, fall, climb) at run time: the VideoMAE models of the accuracy batches.

How it was evaluated (training/video_finetune.py), and so how it runs here:
- frames are sampled at 8 fps and resized to 224x224; every 0.5 s the last 2 s (16 frames) are scored by each model;
- a model FIRES when two consecutive windows score >= 0.5.
The rule engine's fight/fall rules wait for an observation that lasts (debounce 2 s), so a firing is held for
`hold_s` seconds, like the fall GRU's hold in ActionMonitor. The observation names the people in view (fight: the two
largest, fall: the lowest box, i.e. the most likely person on the floor), so zones, known-person checks and the
event snapshot still work. The models are trained by us on non-commercial data and are never distributed: without
their weight files this class is not used and the explainable rules / GRUs run instead (profiles.resolve_models).

Two kinds of weight file: a one-class model (video_finetune.py: "is this a fight?") and the 4-class model of batch
2026-12 (train_actions_large.py: none / fall / fight / climb, softmax). Several kinds may point at the same 4-class
file: it is loaded once and run once per window, and each kind reads its own class column (same as video_score.py).
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from homeguard.vision.actions import ActionObs

log = logging.getLogger(__name__)

FPS = 8
T = 16
SIZE = 224
STRIDE_S = 0.5
THRESHOLD = 0.5


@dataclass
class _CameraState:
    frames: deque = field(default_factory=lambda: deque(maxlen=T))
    next_sample: float = -np.inf
    next_score: float = -np.inf
    last_hit: dict = field(default_factory=dict)      # kind -> time of the last window >= threshold
    firing_until: dict = field(default_factory=dict)  # kind -> held until this time
    last_prob: dict = field(default_factory=dict)


class VideoActionDetector:
    """kind -> model; each model maps a uint8 batch [B, 16, 224, 224, 3] to probabilities [B]."""

    def __init__(self, models: dict[str, object], hold_s: float = 3.0) -> None:
        self.models = models
        self.hold_s = hold_s
        self.cams: dict[str, _CameraState] = {}

    @classmethod
    def from_weights(cls, weights: dict[str, Path]) -> "VideoActionDetector":
        """Load the fine-tuned VideoMAE classifiers (needs the `train` dependency group: transformers)."""
        import sys

        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "training"))
        from video_finetune import VideoClassifier, predict  # noqa: E402

        models, multi = {}, {}
        for kind, path in weights.items():
            state = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "backbone" in state:  # the 4-class model (train_actions_large.py)
                from train_actions_large import CLASSES, load_multi  # noqa: E402

                if path not in multi:  # load_multi takes a torch tensor (as video_score.py feeds it)
                    run4 = load_multi(Path(path))
                    multi[path] = _OncePerBatch(lambda batch, run4=run4: run4(torch.from_numpy(np.ascontiguousarray(batch))))
                models[kind] = (lambda batch, run=multi[path], col=CLASSES.index(kind): run(batch)[:, col])
            else:                                                 # a one-class model (video_finetune.py)
                m = VideoClassifier("videomae")
                m.load_state_dict(state)
                m.cuda().eval()
                models[kind] = (lambda batch, m=m: predict(m, batch))
            log.info("video %s model: %s", kind, Path(path).name)
        return cls(models)

    def kinds(self) -> set[str]:
        return set(self.models)

    def reset(self, camera: str) -> None:
        """Drop this camera's frame buffer and firings (called while the camera itself is moving): a window that
        contains a swinging picture must never be scored."""
        self.cams.pop(camera, None)

    def update(self, camera: str, t: float, frame: np.ndarray, people: list) -> list[ActionObs]:
        """Feed every processed frame (BGR); returns the observations of the kinds that are firing now.
        people: objects with .track_id and .box (x1, y1, x2, y2), e.g. Person or TrackObs."""
        cam = self.cams.setdefault(camera, _CameraState())
        if t >= cam.next_sample:
            cam.frames.append(cv2.cvtColor(cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA),
                                           cv2.COLOR_BGR2RGB))
            cam.next_sample = max(cam.next_sample + 1.0 / FPS, t)
        if len(cam.frames) == T and t >= cam.next_score:
            cam.next_score = t + STRIDE_S
            batch = np.stack(cam.frames)[None]
            for kind, model in self.models.items():
                p = float(np.asarray(model(batch)).reshape(-1)[0])
                cam.last_prob[kind] = p
                if p >= THRESHOLD:
                    prev = cam.last_hit.get(kind)
                    if prev is not None and t - prev <= STRIDE_S + 0.1:  # two windows in a row
                        cam.firing_until[kind] = t + self.hold_s
                    cam.last_hit[kind] = t
                else:
                    cam.last_hit.pop(kind, None)
        out = []
        for kind, until in cam.firing_until.items():
            if t <= until and people:
                out.append(self._observation(kind, people, cam.last_prob.get(kind, THRESHOLD)))
        return out

    @staticmethod
    def _observation(kind: str, people: list, prob: float) -> ActionObs:
        def box(p):
            return np.asarray(p.box, np.float32)

        if kind == "fight":    # the two largest people in view
            chosen = sorted(people, key=lambda p: -(box(p)[2] - box(p)[0]) * (box(p)[3] - box(p)[1]))[:2]
        elif kind == "climb":  # the person whose box reaches highest in the frame (up on the wall or gate)
            chosen = [min(people, key=lambda p: box(p)[1])]
        else:                  # fall: the person whose box reaches lowest in the frame (on the floor)
            chosen = [max(people, key=lambda p: box(p)[3])]
        points = tuple(((box(p)[0] + box(p)[2]) / 2, (box(p)[1] + box(p)[3]) / 2) for p in chosen)
        body = points[0] if kind == "fall" else None
        # score 1.0: the model's own rule (two windows >= 0.5) already decided; the rule's min_score was set for the GRU.
        return ActionObs(kind, tuple(int(p.track_id) for p in chosen), 1.0, points, body=body)


class _OncePerBatch:
    """Runs a model once per window batch even when several kinds ask for it (fight and climb share the 4-class
    model): VideoActionDetector.update passes the same array object to every kind of one window."""

    def __init__(self, run) -> None:
        self.run, self.last_batch, self.last_out = run, None, None

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        if batch is not self.last_batch:
            self.last_batch, self.last_out = batch, np.asarray(self.run(batch))
        return self.last_out

