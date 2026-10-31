"""Tests for the OSNet ReID wrapper. Skipped when the weights are not downloaded."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from homeguard.config import data_dir
from homeguard.vision.reid import load_reid_config

CFG = load_reid_config()


def test_config_paths_stay_outside_repo():
    assert CFG.weights_path.is_relative_to(data_dir())
    assert load_reid_config(model="osnet_x0_25").weights_path.name == "osnet_x0_25_msmt17.pth"


@pytest.mark.skipif(not CFG.weights_path.is_file() or not torch.cuda.is_available(),
                    reason="OSNet weights or GPU not available")
def test_embeddings_are_unit_length_batched_and_consistent():
    from homeguard.vision.reid import ReidEncoder

    enc = ReidEncoder(load_reid_config(batch_size=4))
    rng = np.random.default_rng(0)
    crops = [rng.integers(0, 255, (h, 60, 3), dtype=np.uint8) for h in (120, 150, 90, 200, 130, 170)]
    emb = enc.embed(crops)  # 6 crops of different sizes -> 2 batches (4 + 2)
    assert emb.shape == (6, 512)
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4)
    # The same crop alone or inside a batch gives the same vector (FP16 rounding only).
    np.testing.assert_allclose(enc.embed(crops[:1])[0], emb[0], atol=2e-2)
    assert enc.embed([]).shape == (0, 512)


@pytest.mark.skipif(not CFG.weights_path.is_file() or not torch.cuda.is_available(),
                    reason="OSNet weights or GPU not available")
def test_embed_boxes_clips_to_the_frame():
    from homeguard.vision.reid import ReidEncoder

    enc = ReidEncoder(CFG)
    frame = np.zeros((100, 100, 3), np.uint8)
    emb = enc.embed_boxes(frame, np.array([[-10, -10, 50, 120], [90, 90, 90, 90]]))  # partly outside; empty
    assert emb.shape == (2, 512)
