"""Face detection (SCRFD) + recognition (ArcFace) + a quality gate.

Pipeline for one image:
  1. SCRFD finds faces: a box, a score and 5 landmarks (2 eyes, nose, 2 mouth corners).
  2. Alignment: a similarity transform (rotate + scale + shift) moves the 5 landmarks onto
     ArcFace's fixed template and crops 112x112. Every face then looks "straight and centred",
     which is what the recogniser was trained on.
  3. Quality gate: reject faces that are too small, blurry, turned away or low-score. A bad
     face gives a bad embedding, and bad embeddings cause false matches.
  4. ArcFace turns the aligned crop into a 512-number vector (embedding). We L2-normalise it,
     so cosine similarity is just a dot product: about 1 = same face, about 0 = unrelated.

We create the ONNX Runtime sessions ourselves and only reuse InsightFace's SCRFD decoding and
its alignment template. That keeps the provider choice (GPU or CPU) explicit.
"""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from insightface.model_zoo.arcface_onnx import ArcFaceONNX
from insightface.model_zoo.scrfd import SCRFD
from insightface.utils import face_align

from homeguard.config import CONFIG_DIR, ConfigError, data_dir, load_yaml

log = logging.getLogger(__name__)

# insightface's norm_crop calls a scikit-image method that is deprecated (still works). Not our code.
warnings.filterwarnings("ignore", message="`estimate` is deprecated", category=FutureWarning)

ALIGNED_SIZE = 112  # ArcFace input


# ---- config -------------------------------------------------------------------------

@dataclass(frozen=True)
class QualityConfig:
    min_face_px: float = 32
    min_det_score: float = 0.6
    min_sharpness: float = 15.0
    max_yaw: float = 0.45
    max_pitch: float = 0.45


@dataclass(frozen=True)
class EnrolConfig:
    min_images: int = 3
    gallery_path: Path | None = None


@dataclass(frozen=True)
class FaceConfig:
    pack: str = "buffalo_l"
    weights_dir: Path = field(default_factory=lambda: data_dir() / "weights")
    device: str = "cuda"
    det_size: int = 640
    det_thresh: float = 0.5
    match_threshold: float = 0.30
    quality: QualityConfig = field(default_factory=QualityConfig)
    enrol: EnrolConfig = field(default_factory=EnrolConfig)

    @property
    def pack_dir(self) -> Path:
        return self.weights_dir / "insightface" / self.pack


def load_face_config(path: Path | None = None, **overrides: object) -> FaceConfig:
    """Read configs/face.yaml. Keyword overrides (not None) win over the file."""
    data = load_yaml(path or CONFIG_DIR / "face.yaml")
    data.update({k: v for k, v in overrides.items() if v is not None})
    weights_dir = data.pop("weights_dir", None)
    data["weights_dir"] = Path(weights_dir).expanduser() if weights_dir else data_dir() / "weights"
    enrol = dict(data.pop("enrol", None) or {})
    gallery = enrol.pop("gallery_path", None)
    enrol["gallery_path"] = Path(gallery).expanduser() if gallery else data_dir() / "private" / "face_gallery.npz"
    quality = data.pop("quality", None) or {}
    try:
        return FaceConfig(**data, quality=QualityConfig(**quality), enrol=EnrolConfig(**enrol))
    except TypeError as e:
        raise ConfigError(f"bad face config: {e}") from e


# ---- ONNX Runtime sessions ----------------------------------------------------------

_cuda_preloaded = False


def _preload_cuda_libs() -> None:
    """Load the CUDA 13 + cuDNN libraries that come with torch's pip wheels.

    onnxruntime-gpu needs libcublasLt.so.13, libcudnn.so.9 etc. We do not install a system CUDA
    toolkit; torch already ships these under site-packages/nvidia/. ORT's preload_dlls() only
    looks in the CUDA 12 folder layout, so we point it at the CUDA 13 folders ourselves.
    """
    global _cuda_preloaded
    if _cuda_preloaded:
        return
    _cuda_preloaded = True
    try:
        import nvidia  # namespace package installed by the nvidia-* wheels

        base = Path(nvidia.__path__[0])
        ort.preload_dlls(cuda=True, cudnn=False, directory=str(base / "cu13" / "lib"))
        ort.preload_dlls(cuda=False, cudnn=True, directory=str(base / "cudnn" / "lib"))
    except Exception as e:  # missing folders on another machine: ORT will say what it lacks
        log.warning("could not preload CUDA libraries from the nvidia wheels: %s", e)


def make_session(model_path: Path, device: str) -> ort.InferenceSession:
    """An ORT session on CUDA if asked and possible, otherwise CPU (with a warning, never silent)."""
    if not model_path.is_file():
        raise FileNotFoundError(f"{model_path} missing; run training/download_face_models.py")
    providers: list = ["CPUExecutionProvider"]
    if device.startswith("cuda"):
        _preload_cuda_libs()
        device_id = int(device.split(":")[1]) if ":" in device else 0
        # kSameAsRequested: grow GPU memory only by what is needed, instead of doubling chunks.
        providers.insert(0, ("CUDAExecutionProvider",
                             {"device_id": device_id, "arena_extend_strategy": "kSameAsRequested"}))
    session = ort.InferenceSession(str(model_path), providers=providers)
    if device.startswith("cuda") and "CUDAExecutionProvider" not in session.get_providers():
        log.warning("CUDA provider failed for %s; running on CPU (much slower)", model_path.name)
    return session


# ---- quality --------------------------------------------------------------------------

@dataclass(frozen=True)
class Quality:
    face_px: float     # shorter side of the face box
    sharpness: float   # variance of Laplacian on the aligned grey crop
    yaw: float         # 0 frontal .. 1 profile (signed: + = nose towards image right)
    pitch: float       # 0 = nose halfway between eyes and mouth; +/- = looking down/up
    det_score: float
    reasons: tuple[str, ...]  # why it failed; empty = passed

    @property
    def ok(self) -> bool:
        return not self.reasons


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian: edges give large second derivatives; blur removes them."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pose_ratios(kps: np.ndarray) -> tuple[float, float]:
    """Rough yaw and pitch from the 5 landmarks, without a 3D head model.

    Yaw: when the head turns, the nose moves towards one eye. We compare its horizontal
    distance to each eye: (d_left - d_right) / (d_left + d_right) is 0 for a frontal face and
    goes towards +/-1 in profile.
    Pitch: the nose sits about halfway between the eye line and the mouth line on a level face.
    Looking down moves it towards the mouth, looking up towards the eyes. We map "halfway" to 0.
    """
    left_eye, right_eye, nose, mouth_left, mouth_right = kps.astype(float)
    d_left = abs(nose[0] - left_eye[0])
    d_right = abs(right_eye[0] - nose[0])
    yaw = (d_left - d_right) / max(d_left + d_right, 1e-6)
    eye_y = (left_eye[1] + right_eye[1]) / 2
    mouth_y = (mouth_left[1] + mouth_right[1]) / 2
    pitch = (nose[1] - eye_y) / max(mouth_y - eye_y, 1e-6) * 2 - 1  # 0 at halfway, +1 at mouth line
    return float(yaw), float(pitch)


def assess_quality(box: np.ndarray, det_score: float, kps: np.ndarray, aligned: np.ndarray,
                   cfg: QualityConfig) -> Quality:
    face_px = float(min(box[2] - box[0], box[3] - box[1]))
    sharp = sharpness(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY))
    yaw, pitch = pose_ratios(kps)
    reasons = []
    if face_px < cfg.min_face_px:
        reasons.append("small")
    if det_score < cfg.min_det_score:
        reasons.append("low_score")
    if sharp < cfg.min_sharpness:
        reasons.append("blurry")
    if abs(yaw) > cfg.max_yaw:
        reasons.append("turned")
    if abs(pitch) > cfg.max_pitch:
        reasons.append("tilted")
    return Quality(face_px, sharp, yaw, pitch, float(det_score), tuple(reasons))


# ---- the analyser ---------------------------------------------------------------------

@dataclass
class Face:
    box: np.ndarray        # x1, y1, x2, y2 in image pixels
    det_score: float
    kps: np.ndarray        # (5, 2) landmarks: left eye, right eye, nose, mouth left, mouth right
    aligned: np.ndarray    # 112x112 BGR crop
    quality: Quality
    embedding: np.ndarray | None = None  # (512,) unit length, only for faces that were embedded


@dataclass
class FaceTimes:
    detect_ms: float
    embed_ms: float


class FaceAnalyzer:
    def __init__(self, cfg: FaceConfig) -> None:
        self.cfg = cfg
        # buffalo_* packs name them det_*.onnx / w600k_*.onnx; antelopev2 uses scrfd_*.onnx / glintr100.onnx.
        det_file = next((f for pat in ("det_*.onnx", "scrfd_*.onnx") for f in sorted(cfg.pack_dir.glob(pat))), None)
        rec_file = next((f for pat in ("w600k_*.onnx", "glintr*.onnx") for f in sorted(cfg.pack_dir.glob(pat))), None)
        if det_file is None or rec_file is None:
            raise FileNotFoundError(f"face models missing in {cfg.pack_dir}; "
                                    f"run training/download_face_models.py --pack {cfg.pack}")
        self.detector = SCRFD(str(det_file), session=make_session(det_file, cfg.device))
        self.detector.prepare(0, input_size=(cfg.det_size, cfg.det_size), det_thresh=cfg.det_thresh)
        self.recognizer = ArcFaceONNX(str(rec_file), session=make_session(rec_file, cfg.device))
        self.providers = {
            "detector": self.detector.session.get_providers()[0],
            "recognizer": self.recognizer.session.get_providers()[0],
        }
        log.info("faces: %s + %s on %s", det_file.name, rec_file.name, self.providers)

    def detect(self, image: np.ndarray) -> list[Face]:
        """Find faces, align them and rate their quality. No embeddings yet (that is the slow part)."""
        boxes, kpss = self.detector.detect(image, max_num=0)
        faces = []
        for row, kps in zip(boxes, kpss):
            box, score = row[:4], float(row[4])
            aligned = face_align.norm_crop(image, landmark=kps, image_size=ALIGNED_SIZE)
            faces.append(Face(box, score, kps, aligned, assess_quality(box, score, kps, aligned, self.cfg.quality)))
        return faces

    def embed(self, faces: list[Face]) -> None:
        """Fill face.embedding for each face, one face per GPU call.

        Why not one batch for all faces: with ONNX Runtime's CUDA provider, every call whose
        batch size differs from the previous call took ~45 ms instead of ~4 ms (measured
        2026-11-01, docs/decisions.md). The number of faces changes from frame to frame, so a
        fixed batch of 1 is the fast and predictable choice for the 1-3 faces at a door.
        """
        for face in faces:
            feat = self.recognizer.get_feat(face.aligned)[0]
            face.embedding = (feat / np.linalg.norm(feat)).astype(np.float32)

    def analyze(self, image: np.ndarray, only_good: bool = True) -> tuple[list[Face], FaceTimes]:
        """Detect, then embed the faces that pass the quality gate (or all, if only_good=False)."""
        t0 = time.perf_counter()
        faces = self.detect(image)
        t1 = time.perf_counter()
        self.embed([f for f in faces if f.quality.ok or not only_good])
        t2 = time.perf_counter()
        return faces, FaceTimes((t1 - t0) * 1000, (t2 - t1) * 1000)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two unit vectors (our embeddings are already normalised)."""
    return float(np.dot(a, b))
