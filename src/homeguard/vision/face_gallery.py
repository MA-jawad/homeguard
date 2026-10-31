"""Enrolment and matching: who is this face?

Enrolment turns a few good photos of one person into a "template": the mean of their
embeddings, normalised. Matching compares a new face's embedding with every template and
returns the best name if its cosine similarity reaches the threshold, otherwise "unknown".

Why a mean template and not every photo: the mean cancels per-photo noise (lighting, small
pose changes), and one comparison per person keeps matching cheap.

PRIVACY: face embeddings are biometric data. The gallery file must never be in the repo or on
the shared lab PC. save() refuses paths inside the repo, and scripts/enrol_face.py refuses to
run unless HG_PRIVATE_MACHINE=1 is set (only on the home laptop).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from homeguard.config import REPO_ROOT
from homeguard.vision.face import Face, FaceConfig

log = logging.getLogger(__name__)

PRIVATE_ENV = "HG_PRIVATE_MACHINE"


class PrivacyError(RuntimeError):
    """Raised when face data would be stored somewhere it must not be."""


def require_private_machine() -> None:
    if os.environ.get(PRIVATE_ENV) != "1":
        raise PrivacyError(f"face enrolment is disabled here: set {PRIVATE_ENV}=1 only on the home machine "
                           "(never on the shared lab PC)")


@dataclass
class Match:
    name: str | None   # None = unknown
    score: float       # cosine with the best template
    best_name: str | None  # closest person even if below threshold (useful for logs/tuning)


class FaceGallery:
    def __init__(self) -> None:
        self.templates: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.templates)

    def add(self, name: str, embeddings: np.ndarray) -> None:
        """Store the normalised mean of one person's embeddings (replaces an older template)."""
        mean = np.asarray(embeddings, np.float32).mean(axis=0)
        self.templates[name] = mean / np.linalg.norm(mean)

    def remove(self, name: str) -> None:
        self.templates.pop(name, None)

    def match(self, embedding: np.ndarray, threshold: float) -> Match:
        if not self.templates:
            return Match(None, -1.0, None)
        names = list(self.templates)
        scores = np.stack([self.templates[n] for n in names]) @ embedding
        best = int(np.argmax(scores))
        score = float(scores[best])
        return Match(names[best] if score >= threshold else None, score, names[best])

    def save(self, path: Path) -> None:
        path = path.expanduser().resolve()
        if path.is_relative_to(REPO_ROOT):
            raise PrivacyError(f"refusing to store face data inside the repo: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        names = list(self.templates)
        np.savez(path, names=np.array(names), templates=np.stack([self.templates[n] for n in names])
                 if names else np.zeros((0, 512), np.float32))
        path.chmod(0o600)  # owner-only: biometric data
        log.info("saved %d templates to %s", len(names), path)

    @classmethod
    def load(cls, path: Path) -> FaceGallery:
        gallery = cls()
        if path.exists():
            z = np.load(path, allow_pickle=False)
            gallery.templates = {str(n): t for n, t in zip(z["names"], z["templates"])}
        return gallery


class Analyzer(Protocol):
    def analyze(self, image: np.ndarray, only_good: bool = True) -> tuple[list[Face], object]: ...


@dataclass
class EnrolResult:
    name: str
    used: int = 0
    rejected: dict[str, str] = field(default_factory=dict)  # image label -> reason
    embeddings: np.ndarray | None = None

    @property
    def ok(self) -> bool:
        return self.embeddings is not None


def enrol_person(analyzer: Analyzer, name: str, images: dict[str, np.ndarray], cfg: FaceConfig) -> EnrolResult:
    """Build one person's embeddings from labelled photos, rejecting anything doubtful.

    Rules (each one prevents a wrong template, which would cause wrong matches for months):
    - exactly one face per photo, otherwise we cannot know which face is the person;
    - the face passes the quality gate;
    - at least cfg.enrol.min_images good photos;
    - every photo agrees with the others (cosine to the mean of the rest >= match threshold),
      which catches a photo of someone else slipped in by mistake.
    """
    result = EnrolResult(name)
    good: dict[str, np.ndarray] = {}
    for label, image in images.items():
        faces, _ = analyzer.analyze(image, only_good=False)
        if len(faces) != 1:
            result.rejected[label] = f"{len(faces)} faces (need exactly 1)"
        elif not faces[0].quality.ok:
            result.rejected[label] = "quality: " + ",".join(faces[0].quality.reasons)
        else:
            good[label] = faces[0].embedding
    if len(good) < cfg.enrol.min_images:
        result.rejected["_total"] = f"only {len(good)} good photos, need {cfg.enrol.min_images}"
        return result

    labels = list(good)
    stack = np.stack([good[label] for label in labels])
    for i, label in enumerate(labels):
        rest = np.delete(stack, i, axis=0).mean(axis=0)
        agreement = float(stack[i] @ (rest / np.linalg.norm(rest)))
        if agreement < cfg.match_threshold:
            result.rejected[label] = f"does not match the other photos (cosine {agreement:.2f})"
            good.pop(label)
    if len(good) < cfg.enrol.min_images:
        result.rejected["_total"] = f"only {len(good)} consistent photos, need {cfg.enrol.min_images}"
        return result
    result.used = len(good)
    result.embeddings = np.stack(list(good.values()))
    return result
