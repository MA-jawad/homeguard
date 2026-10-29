"""One place to configure logging, so every script and module logs the same way."""

from __future__ import annotations

import logging
import os
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s [%(threadName)s] %(message)s"


def setup_logging(level: str | None = None, log_file: Path | None = None) -> None:
    """Log to stderr (and optionally a file). Level comes from the argument, then HG_LOG_LEVEL, then INFO.

    The thread name is in the format because the camera readers run in background threads
    and we need to know which camera a message came from.
    """
    level_name = (level or os.environ.get("HG_LOG_LEVEL", "INFO")).upper()
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=level_name, format=LOG_FORMAT, handlers=handlers, force=True)
    # Ultralytics is chatty at INFO; we only want its warnings.
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
