"""A bot token (or camera password) must never reach a log file, from any logger or traceback."""

from __future__ import annotations

import logging

from homeguard.logging_setup import redact, setup_logging

TOKEN = "123456789:AAHfake-token_for-tests-only-0123456789ab"


def test_token_never_reaches_the_log_file(tmp_path):
    log_file = tmp_path / "test.log"
    setup_logging(level="DEBUG", log_file=log_file)
    # 1. what httpx logs for every Telegram call (at INFO; must be silenced AND redacted)
    logging.getLogger("httpx").info('HTTP Request: POST https://api.telegram.org/bot%s/sendMessage "HTTP/1.1 200 OK"', TOKEN)
    logging.getLogger("httpx").warning("retrying https://api.telegram.org/bot%s/getUpdates", TOKEN)
    # 2. our own code by mistake, with %-args and in an f-string
    log = logging.getLogger("homeguard.test")
    log.info("token is %s", TOKEN)
    log.error(f"connect failed for rtsp://admin:s3cret@10.0.0.2/stream with token {TOKEN}")
    # 3. an exception whose message contains the token
    try:
        raise RuntimeError(f"Unauthorized: https://api.telegram.org/bot{TOKEN}/sendPhoto")
    except RuntimeError:
        log.exception("send failed")
    for handler in logging.getLogger().handlers:
        handler.flush()
    text = log_file.read_text()
    assert TOKEN not in text and TOKEN.split(":")[1] not in text
    assert "s3cret" not in text
    assert "<redacted-token>" in text and "rtsp://admin:***@10.0.0.2" in text
    assert "HTTP Request" not in text  # httpx INFO lines are not logged at all
    assert "send failed" in text       # the useful part of the message survives


def test_redact_keys_and_leaves_normal_text():
    assert redact("HG_EMBEDDING_KEY=abc123xyz") == "HG_EMBEDDING_KEY=<redacted>"
    assert redact("person #12 crossed gate at 12:30:45") == "person #12 crossed gate at 12:30:45"
