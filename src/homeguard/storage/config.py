"""configs/storage.yaml -> StorageConfig."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from homeguard.config import CONFIG_DIR, ConfigError, data_dir, load_yaml


@dataclass(frozen=True)
class ClipConfig:
    pre_s: float = 5.0
    post_s: float = 5.0
    fps: float = 10.0
    max_width: int = 1280


@dataclass(frozen=True)
class RetentionConfig:
    days: float = 14.0
    max_gb: float = 20.0
    pending_embedding_days: float = 2.0


@dataclass(frozen=True)
class StorageConfig:
    db_path: Path = field(default_factory=lambda: data_dir() / "db" / "homeguard.sqlite")
    media_dir: Path = field(default_factory=lambda: data_dir() / "events")
    clips: ClipConfig = field(default_factory=ClipConfig)
    retention: RetentionConfig = field(default_factory=RetentionConfig)


def load_storage_config(path: Path | None = None) -> StorageConfig:
    data = load_yaml(path or CONFIG_DIR / "storage.yaml")
    try:
        return StorageConfig(
            db_path=Path(data["db_path"]).expanduser() if data.get("db_path") else data_dir() / "db" / "homeguard.sqlite",
            media_dir=Path(data["media_dir"]).expanduser() if data.get("media_dir") else data_dir() / "events",
            clips=ClipConfig(**(data.get("clips") or {})),
            retention=RetentionConfig(**(data.get("retention") or {})),
        )
    except TypeError as e:
        raise ConfigError(f"bad storage config: {e}") from e
