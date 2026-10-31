"""Tests for the face quality gate, gallery matching, enrolment rules and privacy guards.

No real face images are used except one optional LFW (public dataset) smoke test, which is
skipped when LFW or the models are not downloaded. Embeddings here are random unit vectors.
"""

from __future__ import annotations

import numpy as np
import pytest

from homeguard.config import REPO_ROOT, data_dir
from homeguard.vision.face import Face, QualityConfig, assess_quality, load_face_config, pose_ratios, sharpness
from homeguard.vision.face_gallery import FaceGallery, PrivacyError, enrol_person, require_private_machine

# Landmarks of a frontal face in a 112x112 crop (ArcFace's template): eyes, nose, mouth corners.
FRONTAL = np.array([[38.3, 51.7], [73.5, 51.5], [56.0, 71.7], [41.5, 92.4], [70.7, 92.2]])


def unit(rng: np.random.Generator, n: int = 1) -> np.ndarray:
    v = rng.normal(size=(n, 512)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def near(base: np.ndarray, rng: np.random.Generator, noise: float = 0.03) -> np.ndarray:
    """A noisy copy of `base`: the same "person" in another photo."""
    v = base + rng.normal(scale=noise, size=base.shape).astype(np.float32)
    return v / np.linalg.norm(v)


# ---- quality --------------------------------------------------------------------------

def test_pose_ratios_frontal_and_turned():
    yaw, pitch = pose_ratios(FRONTAL)
    assert abs(yaw) < 0.05 and abs(pitch) < 0.2
    turned = FRONTAL.copy()
    turned[2, 0] += 12  # nose moves towards the right eye
    assert pose_ratios(turned)[0] > 0.5


def test_sharpness_drops_with_blur():
    import cv2
    rng = np.random.default_rng(0)
    img = (rng.random((112, 112)) * 255).astype(np.uint8)
    assert sharpness(img) > 10 * sharpness(cv2.GaussianBlur(img, (0, 0), 3))


def test_quality_gate_reasons():
    cfg = QualityConfig(min_face_px=40, min_det_score=0.6, min_sharpness=30, max_yaw=0.7, max_pitch=0.6)
    rng = np.random.default_rng(1)
    sharp_crop = (rng.random((112, 112, 3)) * 255).astype(np.uint8)
    good = assess_quality(np.array([0, 0, 100, 120]), 0.9, FRONTAL, sharp_crop, cfg)
    assert good.ok
    flat_crop = np.full((112, 112, 3), 128, np.uint8)
    bad = assess_quality(np.array([0, 0, 20, 30]), 0.3, FRONTAL, flat_crop, cfg)
    assert set(bad.reasons) == {"small", "low_score", "blurry"}


def test_face_config_defaults_keep_data_out_of_repo():
    cfg = load_face_config()
    assert not cfg.enrol.gallery_path.resolve().is_relative_to(REPO_ROOT)
    assert cfg.pack_dir.is_relative_to(data_dir())
    assert load_face_config(pack="buffalo_s").pack == "buffalo_s"


# ---- gallery --------------------------------------------------------------------------

def test_gallery_matches_known_and_rejects_unknown():
    rng = np.random.default_rng(2)
    alice, bob, stranger = unit(rng, 3)
    gallery = FaceGallery()
    gallery.add("alice", np.stack([near(alice, rng) for _ in range(3)]))
    gallery.add("bob", np.stack([near(bob, rng) for _ in range(3)]))
    m = gallery.match(near(alice, rng), threshold=0.33)
    assert m.name == "alice" and m.score > 0.5
    # Random 512-d vectors are almost orthogonal (cosine around 0), like two different people.
    unknown = gallery.match(stranger, threshold=0.33)
    assert unknown.name is None and unknown.best_name in ("alice", "bob")


def test_empty_gallery_is_unknown():
    assert FaceGallery().match(unit(np.random.default_rng(3))[0], 0.33).name is None


def test_gallery_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(4)
    gallery = FaceGallery()
    gallery.add("alice", unit(rng, 3))
    path = tmp_path / "gallery.npz"
    gallery.save(path)
    assert (path.stat().st_mode & 0o777) == 0o600
    loaded = FaceGallery.load(path)
    np.testing.assert_allclose(loaded.templates["alice"], gallery.templates["alice"])


def test_gallery_refuses_to_save_inside_repo():
    with pytest.raises(PrivacyError):
        FaceGallery().save(REPO_ROOT / "gallery.npz")
    assert not (REPO_ROOT / "gallery.npz").exists()


def test_enrolment_needs_private_machine(monkeypatch):
    monkeypatch.delenv("HG_PRIVATE_MACHINE", raising=False)
    with pytest.raises(PrivacyError):
        require_private_machine()
    monkeypatch.setenv("HG_PRIVATE_MACHINE", "1")
    require_private_machine()


# ---- enrolment rules (fake analyser, no models) --------------------------------------

class FakeAnalyzer:
    """Returns pre-made faces per image; the 'image' is just a key into this dict."""

    def __init__(self, faces_by_key: dict[int, list[Face]]) -> None:
        self.faces_by_key = faces_by_key

    def analyze(self, image, only_good=True):
        return self.faces_by_key[int(image[0])], None


def fake_face(embedding: np.ndarray, ok: bool = True) -> Face:
    reasons = () if ok else ("blurry",)
    q = assess_quality(np.array([0, 0, 100, 100]), 0.9, FRONTAL, np.zeros((112, 112, 3), np.uint8),
                       QualityConfig(min_sharpness=-1))
    q = type(q)(q.face_px, q.sharpness, q.yaw, q.pitch, q.det_score, reasons)
    return Face(np.array([0, 0, 100, 100.0]), 0.9, FRONTAL, np.zeros((112, 112, 3), np.uint8), q, embedding)


def test_enrol_person_applies_all_rules():
    rng = np.random.default_rng(5)
    person, other = unit(rng, 2)
    faces = {
        0: [fake_face(near(person, rng))],
        1: [fake_face(near(person, rng))],
        2: [fake_face(near(person, rng))],
        3: [fake_face(near(person, rng)), fake_face(near(other, rng))],  # two faces
        4: [fake_face(near(person, rng), ok=False)],                     # bad quality
        5: [fake_face(near(other, rng))],                                # someone else
        6: [],                                                           # no face
    }
    images = {f"img{k}": np.array([k]) for k in faces}
    cfg = load_face_config()
    result = enrol_person(FakeAnalyzer(faces), "person", images, cfg)
    assert result.ok and result.used == 3
    assert set(result.rejected) == {"img3", "img4", "img5", "img6"}
    assert "does not match" in result.rejected["img5"]


def test_enrol_person_fails_with_too_few_photos():
    rng = np.random.default_rng(6)
    person = unit(rng)[0]
    faces = {0: [fake_face(near(person, rng))], 1: [fake_face(near(person, rng))]}
    result = enrol_person(FakeAnalyzer(faces), "p", {f"i{k}": np.array([k]) for k in faces}, load_face_config())
    assert not result.ok and "_total" in result.rejected


# ---- optional smoke test on a public LFW image ---------------------------------------

LFW_IMG = data_dir() / "datasets" / "lfw" / "lfw" / "Aaron_Peirsol"


@pytest.mark.skipif(not LFW_IMG.is_dir() or not load_face_config().pack_dir.is_dir(),
                    reason="LFW or face models not downloaded")
def test_lfw_same_person_scores_above_threshold():
    import cv2

    from homeguard.vision.face import FaceAnalyzer, cosine
    cfg = load_face_config()
    analyzer = FaceAnalyzer(cfg)
    a, _ = analyzer.analyze(cv2.imread(str(LFW_IMG / "Aaron_Peirsol_0002.jpg")), only_good=False)
    b, _ = analyzer.analyze(cv2.imread(str(LFW_IMG / "Aaron_Peirsol_0003.jpg")), only_good=False)
    assert len(a) == 1 and len(b) == 1
    assert cosine(a[0].embedding, b[0].embedding) >= cfg.match_threshold
