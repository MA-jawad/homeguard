"""Which detector + pose model the cached evaluations use (configs/eval/model_sets.yaml, env HG_EVAL_MODELS).

The MEVA false-alarm budget, the recall suite and the fall evaluations replay CACHED detector/tracker/pose output.
To compare model sets fairly, each set runs the same scripts into its own cache folder; the baseline keeps the
original folders, so its frozen numbers stay reproducible.
"""

from __future__ import annotations

import os
from pathlib import Path

from homeguard.config import CONFIG_DIR, ConfigError, data_dir, load_yaml


def name() -> str:
    return os.environ.get("HG_EVAL_MODELS", "baseline")


def current() -> dict:
    sets = load_yaml(CONFIG_DIR / "eval" / "model_sets.yaml")["sets"]
    if name() not in sets:
        raise ConfigError(f"HG_EVAL_MODELS={name()!r} not in configs/eval/model_sets.yaml ({sorted(sets)})")
    return sets[name()]


def cache_dir(kind: str) -> Path:
    """cache/<kind> for the baseline, cache/<kind>_<set> otherwise."""
    return data_dir() / "cache" / (kind if name() == "baseline" else f"{kind}_{name()}")


def detector_overrides() -> dict:
    """Baseline: no overrides at all (configs/detector.yaml exactly as the frozen numbers used it)."""
    if name() == "baseline":
        return {}
    return {**current()["detector"], "backend": "torch"}


def pose_model() -> str:
    return current()["pose_model"]


def pipeline_kwargs() -> dict:
    """Keyword arguments for Pipeline(...): nothing for the baseline, else this set's detector and pose model."""
    if name() == "baseline":
        return {}
    return {"detector_overrides": detector_overrides(), "model_overrides": {"pose_model": pose_model()}}
