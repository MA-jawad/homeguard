"""Pick a runtime profile for this machine (configs/profiles.yaml).

Profiles are tried top to bottom; the first one whose `requires` all hold is used. Each check
that passes or fails is written down, so `homeguard doctor` and the log can say WHY a profile
was chosen ("nvidia_trt: no; tensorrt not installed -> nvidia_cuda: yes").
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from homeguard.config import CONFIG_DIR, ConfigError, load_yaml
from homeguard.runtime.hardware import HardwareInfo

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Profile:
    name: str
    description: str
    requires: dict
    detector: dict           # overrides for configs/detector.yaml (model, imgsz, half, int8, backend, device)
    frame_skip: int = 1      # process every Nth camera frame
    max_cameras: int = 4
    recognition_ok: bool = True  # enough headroom for the optional face/body models
    pose_ok: bool = True         # enough headroom for the pose model (suspicious activity)


@dataclass
class Choice:
    profile: Profile
    reasons: list[str] = field(default_factory=list)


def load_profiles(path: Path | None = None) -> list[Profile]:
    data = load_yaml(path or CONFIG_DIR / "profiles.yaml")
    try:
        return [Profile(**p) for p in data["profiles"]]
    except (KeyError, TypeError) as e:
        raise ConfigError(f"bad profiles config: {e}") from e


def check(requires: dict, hw: HardwareInfo) -> list[tuple[str, bool]]:
    """Each requirement -> (human-readable check, passed?)."""
    results = []
    for key, want in requires.items():
        if key == "gpu_vendor":
            have = sorted({g.vendor for g in hw.gpus})
            results.append((f"GPU vendor {want} (have {have or 'none'})", want in have))
        elif key == "min_vram_gb":
            results.append((f"VRAM >= {want} GB (have {hw.nvidia_vram_gb})", hw.nvidia_vram_gb >= want))
        elif key == "min_cpu_cores":
            results.append((f"CPU cores >= {want} (have {hw.cpu_cores})", hw.cpu_cores >= want))
        elif key == "min_ram_gb":
            results.append((f"RAM >= {want} GB (have {hw.ram_gb})", hw.ram_gb >= want))
        elif key in ("tensorrt", "openvino", "cuda", "mps"):
            have = getattr(hw, key)
            results.append((f"{key} {'available' if want else 'not needed'} (have {have})", have == want or not want))
        else:
            raise ConfigError(f"unknown profile requirement {key!r}")
    return results


def choose(hw: HardwareInfo, profiles: list[Profile], override: str | None = None) -> Choice:
    if override and override != "auto":
        for p in profiles:
            if p.name == override:
                return Choice(p, [f"{p.name}: chosen by configuration (override), checks skipped"])
        raise ConfigError(f"profile {override!r} not in profiles.yaml")
    reasons = []
    for p in profiles:
        results = check(p.requires, hw)
        failed = [text for text, ok in results if not ok]
        if failed:
            reasons.append(f"{p.name}: no ({'; '.join(failed)})")
            continue
        passed = [text for text, _ in results] or ["no requirements"]
        reasons.append(f"{p.name}: YES ({'; '.join(passed)})")
        return Choice(p, reasons)
    raise ConfigError("no profile matches this machine; the last profile should have no requirements")
