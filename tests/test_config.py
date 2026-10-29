from pathlib import Path

import pytest

from homeguard.config import ConfigError, expand_placeholders, load_cameras, redact_url


def test_placeholders_filled_from_env():
    env = {"CAMERA_USER": "admin", "CAMERA_PASSWORD": "s3cret"}
    url = expand_placeholders({"u": ["rtsp://${CAMERA_USER}:${CAMERA_PASSWORD}@cam/1"]}, env)
    assert url == {"u": ["rtsp://admin:s3cret@cam/1"]}


def test_missing_placeholder_is_a_clear_error():
    with pytest.raises(ConfigError, match="CAMERA_PASSWORD"):
        expand_placeholders("rtsp://x:${CAMERA_PASSWORD}@cam", {})


def test_redact_url_hides_password():
    assert redact_url("rtsp://admin:s3cret@10.0.0.2:554/s") == "rtsp://admin:***@10.0.0.2:554/s"
    assert redact_url("rtsp://10.0.0.2:8080/x") == "rtsp://10.0.0.2:8080/x"


def test_defaults_merge_and_override(tmp_path: Path):
    cfg = tmp_path / "cameras.yaml"
    cfg.write_text(
        "defaults:\n  stale_after_s: 3\n  reconnect: {max_delay_s: 9}\n"
        "cameras:\n  - {id: a, name: A, url: 'rtsp://a'}\n"
        "  - {id: b, name: B, url: 'rtsp://b', stale_after_s: 1, reconnect: {multiplier: 3}}\n"
    )
    cams = load_cameras(cfg)
    assert cams["a"].stale_after_s == 3 and cams["a"].reconnect.max_delay_s == 9
    assert cams["b"].stale_after_s == 1
    assert cams["b"].reconnect.multiplier == 3 and cams["b"].reconnect.max_delay_s == 9


def test_repo_cameras_yaml_loads():
    assert "phone" in load_cameras()
