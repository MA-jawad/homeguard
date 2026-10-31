"""Retention: snapshots and clips are deleted after N days, and earlier if the folder grows past a
size limit (oldest first). Storage limitation is also a privacy principle: keep footage only as
long as it is useful."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from homeguard.storage.config import RetentionConfig

log = logging.getLogger(__name__)

MEDIA_SUFFIXES = {".jpg", ".jpeg", ".png", ".mp4"}


@dataclass
class RetentionResult:
    deleted_old: int
    deleted_for_space: int
    bytes_freed: int
    bytes_left: int


def apply_retention(folder: Path, cfg: RetentionConfig, now: float | None = None) -> RetentionResult:
    """Delete media files older than cfg.days, then the oldest until the total is under cfg.max_gb.
    `now` (epoch seconds) is injectable for tests. Only snapshot/clip files are touched."""
    now = time.time() if now is None else now
    files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA_SUFFIXES]
    files.sort(key=lambda p: p.stat().st_mtime)  # oldest first
    deleted_old = deleted_space = freed = 0
    keep = []
    for p in files:
        if now - p.stat().st_mtime > cfg.days * 86400:
            freed += p.stat().st_size
            p.unlink()
            deleted_old += 1
        else:
            keep.append(p)
    total = sum(p.stat().st_size for p in keep)
    limit = cfg.max_gb * 1024**3
    for p in keep:
        if total <= limit:
            break
        size = p.stat().st_size
        p.unlink()
        total -= size
        freed += size
        deleted_space += 1
    for d in sorted((d for d in folder.rglob("*") if d.is_dir()), key=lambda d: len(d.parts), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()  # remove empty day folders
    if deleted_old or deleted_space:
        log.info("retention: %d old + %d for space deleted, %.1f MB freed", deleted_old, deleted_space, freed / 1e6)
    return RetentionResult(deleted_old, deleted_space, freed, total)
