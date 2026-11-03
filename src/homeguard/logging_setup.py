"""One place to configure logging, so every script and module logs the same way.

Secrets must never reach a log. python-telegram-bot talks to https://api.telegram.org/bot<TOKEN>/...,
and httpx logs every request URL at INFO, so the bot token would land in our log files. Two layers:
1. httpx / httpcore / telegram's own loggers are set to WARNING (no per-request lines);
2. a filter on EVERY handler rewrites anything that looks like a bot token, an RTSP password or one of
   our keys, including text from third-party libraries and exception tracebacks.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s [%(threadName)s] %(message)s"

# Telegram bot tokens look like 123456789:AAH...(35 chars). Also catch them inside URLs (/bot<token>/).
SECRET_PATTERNS = [
    # (?<!\d) instead of \b: inside "./bot123456:..." there is no word boundary between "bot" and the digits.
    (re.compile(r"(?<!\d)\d{6,12}:[A-Za-z0-9_-]{30,}"), "<redacted-token>"),
    (re.compile(r"(rtsps?://[^:/@\s]+:)[^@\s]+@"), r"\1***@"),                       # camera passwords in URLs
    (re.compile(r"((?:HG_EMBEDDING_KEY|TELEGRAM_BOT_TOKEN|CAMERA_PASSWORD|CAM_\w+_PASSWORD)\s*[=:]\s*)\S+"),
     r"\1<redacted>"),
]
QUIET_LOGGERS = ("httpx", "httpcore", "telegram", "telegram.ext", "urllib3")


def redact(text: str) -> str:
    for pattern, replacement in SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class RedactSecrets(logging.Filter):
    """Rewrites the fully formatted message (and any traceback) before a handler writes it."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        cleaned = redact(message)
        if cleaned != message:
            record.msg, record.args = cleaned, None
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        return True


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
    for handler in handlers:
        handler.addFilter(RedactSecrets())  # on the handler: also applies to third-party loggers
    logging.basicConfig(level=level_name, format=LOG_FORMAT, handlers=handlers, force=True)
    # Ultralytics is chatty at INFO; we only want its warnings.
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
