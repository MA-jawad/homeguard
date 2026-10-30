"""Detector tests. Config tests always run; the model test needs a GPU and COCO val on disk."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from homeguard.config import ConfigError, data_dir
from homeguard.vision.detect import load_detector_config

COCO_IMAGE = data_dir() / "datasets" / "coco_val2017" / "images" / "val2017" / "000000000139.jpg"


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "detector.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_repo_config_loads_with_our_four_classes():
    cfg = load_detector_config()
    assert cfg.class_ids == [0, 1, 2, 3]
    assert cfg.weights_path.name == cfg.model
    assert cfg.weights_dir == data_dir() / "weights"  # weights never live in the repo


def test_overrides_win_over_file(tmp_path):
    path = write(tmp_path, "model: yolo26n.pt\nhalf: true\nclasses: {person: 0}\n")
    cfg = load_detector_config(path, model="yolo26m.pt", half=False)
    assert cfg.model == "yolo26m.pt" and cfg.half is False


def test_none_override_keeps_file_value(tmp_path):
    cfg = load_detector_config(write(tmp_path, "model: yolo26n.pt\n"), model=None)
    assert cfg.model == "yolo26n.pt"


def test_missing_model_is_an_error(tmp_path):
    with pytest.raises(ConfigError):
        load_detector_config(write(tmp_path, "conf: 0.5\n"))


def test_unknown_key_is_an_error(tmp_path):
    with pytest.raises(ConfigError):
        load_detector_config(write(tmp_path, "model: yolo26n.pt\ntypo_key: 1\n"))


@pytest.mark.skipif(not torch.cuda.is_available() or not COCO_IMAGE.is_file(), reason="needs GPU + COCO val")
def test_detects_people_in_coco_image():
    import cv2

    from homeguard.vision.detect import Detector

    det = Detector(load_detector_config(model="yolo26n.pt"))
    frame = cv2.imread(str(COCO_IMAGE))
    detections, times = det.detect_timed(frame)
    # This image has 2 labelled people; only our 4 classes may come back.
    assert "person" in set(detections.data["class_name"])
    assert set(detections.class_id) <= {0, 1, 2, 3}
    assert (detections.xyxy[:, 2] <= frame.shape[1]).all()  # boxes are in frame pixels
    assert times.total >= times.inference > 0
