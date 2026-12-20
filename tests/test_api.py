"""Tests for the local dashboard API (FastAPI TestClient; fake readers, in-memory database)."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from homeguard.api.app import DashboardState, create_app
from homeguard.events.sink import EventRecord
from homeguard.storage.crypto import EmbeddingCipher
from homeguard.storage.db import Database

NOW = datetime(2026, 11, 3, 21, 0)


class FakeReader:
    def __init__(self, stale=False):
        self.stale = stale

    def stats(self):
        return SimpleNamespace(connected=not self.stale, fps=15.0, frame_age_s=None if self.stale else 0.05, reconnects=0)

    def is_stale(self):
        return self.stale

    def read_latest(self):
        return None if self.stale else (np.zeros((720, 1280, 3), np.uint8), 0.0, 1)


@pytest.fixture
def setup(tmp_path):
    db = Database(":memory:", EmbeddingCipher(Fernet.generate_key()))
    media = tmp_path / "media"
    (media / "2026-11-03").mkdir(parents=True)
    snap = media / "2026-11-03" / "ev1.jpg"
    snap.write_bytes(b"jpeg")
    (tmp_path / "secret.txt").write_text("not for the web")
    db.add_event(EventRecord("ev1", NOW.isoformat(), "gate", "fight", "action", "review", "fired", 3, None,
                             "for review: fight", str(snap), 40.0))
    db.update_event("ev1", status="review")
    zones = tmp_path / "zones.yaml"
    zones.write_text("cameras:\n  gate:\n    lines:\n      g: {a: [0, 0.5], b: [1, 0.5], in_side: left, count: [person]}\n")
    reloaded = []
    state = DashboardState(readers={"gate": FakeReader(), "back": FakeReader(stale=True)}, db=db, media_dir=media,
                           zones_path=zones, on_zones_changed=lambda: reloaded.append(1))
    return TestClient(create_app(state)), db, zones, reloaded


def test_health_reports_stale_cameras(setup):
    client, *_ = setup
    h = client.get("/health").json()
    assert h["status"] == "degraded" and h["stale_cameras"] == ["back"] and h["database"] is True


def test_index_and_snapshot(setup):
    client, *_ = setup
    assert "HomeGuard" in client.get("/").text
    r = client.get("/snapshot/gate")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert client.get("/snapshot/back").status_code == 404


def test_review_list_and_marking(setup):
    client, db, *_ = setup
    rows = client.get("/api/events?status=review").json()
    assert [r["id"] for r in rows] == ["ev1"] and rows[0]["snapshot"] == "/media/2026-11-03/ev1.jpg"
    assert rows[0]["edge"] == "fired"  # the demos count only fired events (a "cleared" row is not a new alert)
    assert client.post("/api/events/ev1/status", json={"status": "reviewed"}).status_code == 200
    assert db.get_event("ev1").status == "reviewed"
    assert client.post("/api/events/ev1/status", json={"status": "deleted!"}).status_code == 400
    assert client.post("/api/events/nope/status", json={"status": "reviewed"}).status_code == 404


def test_media_cannot_escape_the_media_folder(setup):
    client, *_ = setup
    assert client.get("/media/2026-11-03/ev1.jpg").status_code == 200
    assert client.get("/media/../secret.txt").status_code == 404
    assert client.get("/media/%2e%2e/secret.txt").status_code == 404


def test_zone_drawing_writes_yaml_keeps_count_and_reloads(setup):
    client, db, zones, reloaded = setup
    body = {"zones": {"driveway": [[0.1, 0.5], [0.9, 0.5], [0.9, 1.0]]},
            "lines": {"g": {"a": [0, 0.6], "b": [1, 0.6], "in_side": "right"}}}
    assert client.put("/api/zones/gate", json=body).status_code == 200
    saved = yaml.safe_load(zones.read_text())["cameras"]["gate"]
    assert saved["zones"]["driveway"][0] == [0.1, 0.5]
    assert saved["lines"]["g"]["in_side"] == "right" and saved["lines"]["g"]["count"] == ["person"]  # kept
    assert reloaded == [1] and list(zones.parent.glob("zones.yaml.bak_*"))


def test_zone_drawing_keeps_the_camera_view_and_sets_count(setup):
    client, db, zones, reloaded = setup
    data = yaml.safe_load(zones.read_text())
    data["cameras"]["gate"]["view"] = "eye_level"          # decides where falls go: must survive a redraw
    zones.write_text(yaml.safe_dump(data))
    body = {"zones": {}, "lines": {"new": {"a": [0, 0.5], "b": [1, 0.5], "in_side": "left", "count": ["person", "car"]}}}
    assert client.put("/api/zones/gate", json=body).status_code == 200
    saved = yaml.safe_load(zones.read_text())["cameras"]["gate"]
    assert saved["view"] == "eye_level" and saved["lines"]["new"]["count"] == ["person", "car"]
    bad = {"lines": {"l": {"a": [0, 0], "b": [1, 1], "in_side": "left", "count": "person"}}}
    assert client.put("/api/zones/gate", json=bad).status_code == 400


def test_zone_validation(setup):
    client, *_ = setup
    assert client.put("/api/zones/gate", json={"zones": {"z": [[0, 0], [1, 1]]}}).status_code == 400        # 2 points
    assert client.put("/api/zones/gate", json={"zones": {"z": [[0, 0], [2, 1], [1, 0]]}}).status_code == 400  # x > 1
    assert client.put("/api/zones/gate", json={"lines": {"l": {"a": [0, 0], "b": [1, 1], "in_side": "up"}}}).status_code == 400
    assert client.put("/api/zones/gate", json={"zones": {"../x": [[0, 0], [1, 0], [1, 1]]}}).status_code == 400


def test_people_never_include_embeddings(setup):
    client, db, *_ = setup
    db.add_guest("Ravi", "cousin", NOW, datetime(2026, 11, 10))
    people = client.get("/api/people").json()
    assert people[0]["name"] == "Ravi" and people[0]["relationship"] == "cousin"
    assert not any("embedding" in k or "vector" in k for k in people[0])
