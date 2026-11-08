"""A new user's first setup: rules must end up watching THEIR cameras, and model downloads must fail politely."""

from __future__ import annotations

import shutil
import urllib.error

import pytest

from homeguard.config import CONFIG_DIR
from homeguard.events.rules import load_rules
from homeguard.models import ModelDownloadError, fetch, needed
from homeguard.setup_check import retarget_examples, rule_warnings


@pytest.fixture
def shipped(tmp_path):
    """The repository's own rules.yaml and zones.yaml, as a fresh clone has them."""
    for name in ("rules.yaml", "zones.yaml"):
        shutil.copy2(CONFIG_DIR / name, tmp_path / name)
    return tmp_path


def warnings_for(folder, cameras):
    rules, geometry, *_ = load_rules(folder / "rules.yaml", folder / "zones.yaml")
    return rule_warnings(rules, geometry, cameras)


def test_shipped_rules_on_a_new_camera_id_are_reported_as_unable_to_fire(shipped):
    w = warnings_for(shipped, ["front"])
    assert any("person_in_driveway_at_night" in x and "never fire" in x for x in w)
    assert any("crouching_at_door" in x for x in w)
    assert any("camera front has no zones" in x for x in w)


def test_shipped_rules_on_the_example_camera_are_fine(shipped):
    assert warnings_for(shipped, ["replay"]) == []


def test_init_retarget_makes_every_rule_able_to_fire(shipped):
    changed = retarget_examples(shipped, ["front", "door"], door="door")
    assert changed and warnings_for(shipped, ["front", "door"]) == []
    text = (shipped / "rules.yaml").read_text()
    assert "camera: replay" not in text
    assert "# severity also decides WHO" in text  # comments kept
    rules, *_ = load_rules(shipped / "rules.yaml", shipped / "zones.yaml")
    by_id = {r.id: r for r in rules}
    assert by_id["crouching_at_door"].camera == "door" and by_id["bike_moved"].camera == "front"
    assert list(shipped.glob("rules.yaml.bak_*")) and list(shipped.glob("zones.yaml.bak_*"))


def test_selftest_still_passes_after_init_moved_the_rules(shipped):
    from homeguard.recall_scenarios import selftest
    retarget_examples(shipped, ["front"], door=None)
    ok, rows = selftest(variants=3, rules_path=shipped / "rules.yaml")
    assert ok, [r for r in rows if r["result"].startswith("FAIL")]


def test_retarget_leaves_a_setup_that_keeps_the_example_camera_alone(shipped):
    before = (shipped / "rules.yaml").read_text()
    assert retarget_examples(shipped, ["replay", "front"], door=None) == []
    assert (shipped / "rules.yaml").read_text() == before


def test_init_wizard_end_to_end_on_a_copy_of_the_configs(shipped, tmp_path, monkeypatch):
    from homeguard.cli import init
    answers = iter(["front", "rtsp://user:pw@10.0.0.5:554/s", "", "", "", "", "no", ""])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    assert init(shipped, tmp_path / ".env") == 0
    assert warnings_for(shipped, ["front"]) == []
    assert "pw" not in (shipped / "cameras.yaml").read_text()  # password went to .env


def test_init_stops_cleanly_when_input_runs_out(shipped, tmp_path, monkeypatch):
    from homeguard.cli import init

    def eof(*_):
        raise EOFError
    monkeypatch.setattr("builtins.input", eof)
    with pytest.raises(SystemExit, match="cancelled"):
        init(shipped, tmp_path / ".env")
    assert not (shipped / "cameras.yaml").exists()


def test_needed_models_are_the_public_pt_files():
    assert needed("yolo26m.pt", "yolo26s-pose.pt") == ["yolo26m.pt", "yolo26s-pose.pt"]
    assert needed("yolo26n.pt", None) == ["yolo26n.pt"]


def test_a_failing_download_is_retried_then_explained(tmp_path, monkeypatch):
    calls = []

    def down(url, dest):
        calls.append(url)
        raise urllib.error.HTTPError(url, 504, "Gateway Time-out", {}, None)
    monkeypatch.setattr("homeguard.models.download", down)
    with pytest.raises(ModelDownloadError, match="homeguard models"):
        fetch("yolo26s-pose.pt", tmp_path, retries=3, sleep=lambda s: None)
    assert len(calls) == 6 and "huggingface.co/Ultralytics" in calls[1]  # 3 rounds x 2 official sources


def test_the_mirror_is_used_when_github_fails(tmp_path, monkeypatch):
    def down(url, dest):
        if "github.com" in url:
            raise urllib.error.HTTPError(url, 504, "Gateway Time-out", {}, None)
        dest.write_bytes(b"model")
    monkeypatch.setattr("homeguard.models.download", down)
    assert fetch("custom.pt", tmp_path, sleep=lambda s: None).read_bytes() == b"model"


def test_a_file_that_is_not_the_official_one_is_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr("homeguard.models.download", lambda url, dest: dest.write_bytes(b"not yolo"))
    with pytest.raises(ModelDownloadError, match="SHA-256"):
        fetch("yolo26n.pt", tmp_path)
    assert not (tmp_path / "yolo26n.pt").exists()


def test_a_present_model_is_not_downloaded_again(tmp_path, monkeypatch):
    (tmp_path / "yolo26n.pt").write_bytes(b"x")
    monkeypatch.setattr("homeguard.models.download", lambda *a: pytest.fail("downloaded again"))
    assert fetch("yolo26n.pt", tmp_path) == tmp_path / "yolo26n.pt"
