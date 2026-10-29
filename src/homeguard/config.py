"""Load YAML configs from configs/ and fill ${VAR} placeholders from the environment / .env.

Paths are resolved relative to the repo root, so the same code runs on the lab PC and the laptop.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import yaml
from dotenv import load_dotenv

# src/homeguard/config.py -> parents[2] is the repo root.
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"

_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(ValueError):
    """Raised when a config file is missing, malformed, or needs an unset variable."""


def data_dir() -> Path:
    """Folder for datasets, weights and recordings. Never inside the repo (privacy + size)."""
    return Path(os.environ.get("HG_DATA_DIR", Path.home() / "hg-data")).expanduser()


def expand_placeholders(value: Any, env: dict[str, str] | None = None) -> Any:
    """Replace ${VAR} in every string inside nested dicts/lists.

    An unset variable is an error rather than an empty string: an empty password would
    otherwise produce a confusing 401 from the camera instead of a clear message.
    """
    env = os.environ if env is None else env
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in env:
                raise ConfigError(f"config needs ${{{name}}} but it is not set (add it to .env)")
            return env[name]

        return _PLACEHOLDER.sub(replace, value)
    if isinstance(value, dict):
        return {k: expand_placeholders(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_placeholders(v, env) for v in value]
    return value


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file (after loading .env) and expand placeholders."""
    load_dotenv(REPO_ROOT / ".env", override=False)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return expand_placeholders(raw)


def redact_url(url: str) -> str:
    """Hide the password in a URL before it goes to a log or a screen."""
    parts = urlsplit(url)
    if parts.password is None:
        return url
    netloc = f"{parts.username}:***@{parts.hostname}"
    if parts.port:
        netloc += f":{parts.port}"
    return urlunsplit(parts._replace(netloc=netloc))


@dataclass(frozen=True)
class ReconnectConfig:
    initial_delay_s: float = 0.5
    max_delay_s: float = 30.0
    multiplier: float = 2.0
    jitter: float = 0.2


@dataclass(frozen=True)
class CameraConfig:
    id: str
    name: str
    url: str
    expected_fps: float = 30.0
    stale_after_s: float = 2.0
    open_timeout_s: float = 5.0
    read_timeout_s: float = 5.0
    reconnect: ReconnectConfig = field(default_factory=ReconnectConfig)

    @property
    def safe_url(self) -> str:
        return redact_url(self.url)


def load_cameras(path: Path | None = None) -> dict[str, CameraConfig]:
    """Return {camera_id: CameraConfig}. Per-camera values override the `defaults` block."""
    data = load_yaml(path or CONFIG_DIR / "cameras.yaml")
    defaults = dict(data.get("defaults") or {})
    default_reconnect = dict(defaults.pop("reconnect", None) or {})

    cameras: dict[str, CameraConfig] = {}
    for entry in data.get("cameras") or []:
        merged = {**defaults, **entry}
        reconnect = ReconnectConfig(**{**default_reconnect, **(merged.pop("reconnect", None) or {})})
        try:
            cam = CameraConfig(reconnect=reconnect, **merged)
        except TypeError as e:  # unknown or missing keys
            raise ConfigError(f"bad camera entry {entry.get('id', '?')}: {e}") from e
        if cam.id in cameras:
            raise ConfigError(f"duplicate camera id: {cam.id}")
        cameras[cam.id] = cam
    if not cameras:
        raise ConfigError("no cameras defined in cameras.yaml")
    return cameras


def get_camera(camera_id: str, path: Path | None = None) -> CameraConfig:
    cameras = load_cameras(path)
    if camera_id not in cameras:
        raise ConfigError(f"unknown camera {camera_id!r}; known: {', '.join(cameras)}")
    return cameras[camera_id]
