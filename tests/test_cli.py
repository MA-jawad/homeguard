"""Tests for the CLI helpers: credential splitting, the init wizard (scripted answers), .env writing."""

from __future__ import annotations

import yaml

from homeguard.cli import env_keys, init, split_credentials, write_env


def test_credentials_move_out_of_the_url():
    url, secrets = split_credentials("rtsp://admin:s3cret@192.168.1.50:554/stream1", "front-gate")
    assert url == "rtsp://${CAM_FRONT_GATE_USER}:${CAM_FRONT_GATE_PASSWORD}@192.168.1.50:554/stream1"
    assert secrets == {"CAM_FRONT_GATE_USER": "admin", "CAM_FRONT_GATE_PASSWORD": "s3cret"}
    assert split_credentials("rtsp://10.0.0.2/live", "x") == ("rtsp://10.0.0.2/live", {})


def test_init_wizard_writes_configs_and_env(tmp_path, monkeypatch):
    answers = iter(["gate", "rtsp://admin:pw@10.0.0.5/s1", "Front gate", "", "", "", "no", "123:ABC", "42"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    env = tmp_path / ".env"
    assert init(tmp_path / "configs", env) == 0
    cams = yaml.safe_load((tmp_path / "configs" / "cameras.yaml").read_text())
    assert cams["cameras"][0]["url"] == "rtsp://${CAM_GATE_USER}:${CAM_GATE_PASSWORD}@10.0.0.5/s1"
    assert "pw" not in (tmp_path / "configs" / "cameras.yaml").read_text()
    pipe = yaml.safe_load((tmp_path / "configs" / "pipeline.yaml").read_text())
    assert pipe["recognition"] is False and pipe["face_cameras"] == [] and pipe["cameras"] == ["gate"]
    assert env_keys(env) == {"CAM_GATE_USER", "CAM_GATE_PASSWORD", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"}
    assert (env.stat().st_mode & 0o777) == 0o600


def test_write_env_replaces_and_keeps(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# comment\nA=1\nB=2\n")
    write_env(env, {"B": "3", "C": "4"})
    assert env.read_text().splitlines() == ["# comment", "A=1", "B=3", "C=4"]
    assert env_keys(env) == {"A", "B", "C"}
