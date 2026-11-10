"""Model sets for the cached evaluations: the baseline keeps its old cache folders and configs untouched."""

import pytest

from homeguard import eval_models
from homeguard.config import ConfigError, data_dir


def test_baseline_is_unchanged(monkeypatch):
    monkeypatch.delenv("HG_EVAL_MODELS", raising=False)
    assert eval_models.cache_dir("meva") == data_dir() / "cache" / "meva"
    assert eval_models.detector_overrides() == {}
    assert eval_models.pose_model() == "yolo26s-pose.pt"


def test_other_set_gets_its_own_cache(monkeypatch):
    monkeypatch.setenv("HG_EVAL_MODELS", "pose_x")
    assert eval_models.cache_dir("recall") == data_dir() / "cache" / "recall_pose_x"
    assert eval_models.pose_model() == "yolo26x-pose.pt"
    assert eval_models.detector_overrides()["model"] == "yolo26m.pt"


def test_unknown_set_is_an_error(monkeypatch):
    monkeypatch.setenv("HG_EVAL_MODELS", "nope")
    with pytest.raises(ConfigError):
        eval_models.current()
