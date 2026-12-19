"""Tests for the dashboard's live view with boxes (api/live.py) and its ?overlay switch."""

from __future__ import annotations

import numpy as np
import supervision as sv
from fastapi.testclient import TestClient

from homeguard.api.app import DashboardState, create_app
from homeguard.api.live import LiveViews, draw_live


def tracked_one_person() -> sv.Detections:
    d = sv.Detections(xyxy=np.array([[100.0, 100.0, 200.0, 300.0]]), class_id=np.array([0]),
                      tracker_id=np.array([7]))
    d.data["class_name"] = np.array(["person"])
    return d


def test_live_view_keeps_the_processed_frame_with_its_tracks():
    live = LiveViews()
    frame = np.zeros((360, 640, 3), np.uint8)
    live.update("cam", frame, tracked_one_person())
    view = live.get("cam")
    assert view.frame is frame and view.track_ids == [7] and view.classes == ["person"]
    live.update("cam", frame, sv.Detections.empty())
    assert live.get("cam").track_ids == [] and live.get("other") is None


def test_draw_live_draws_on_a_copy():
    frame = np.zeros((360, 640, 3), np.uint8)
    live = LiveViews()
    live.update("cam", frame, tracked_one_person())
    out = draw_live(live.get("cam"), zones={"porch": [[0.5, 0.5], [0.9, 0.5], [0.9, 0.9]]},
                    lines={"door": {"a": [0.0, 0.2], "b": [1.0, 0.2]}}, totals={"door": {"in": 3, "out": 1}})
    assert frame.max() == 0, "the camera's own frame must not be modified"
    assert out.shape == frame.shape and out[100:300, 100].any() and out[int(0.2 * 360), 320].any()


class OneFrameReader:
    def read_latest(self):
        return np.zeros((720, 1280, 3), np.uint8), 0.0, 1


def test_snapshot_overlay_uses_the_live_view_and_falls_back_to_the_camera(tmp_path):
    zones = tmp_path / "zones.yaml"
    zones.write_text("cameras:\n  cam:\n    lines:\n      door: {a: [0, 0.5], b: [1, 0.5], in_side: left, count: [person]}\n")
    live = LiveViews()
    state = DashboardState(readers={"cam": OneFrameReader(), "raw": OneFrameReader()}, zones_path=zones, live=live,
                           count_totals=lambda cam: {"door": {"in": 2, "out": 0}})
    client = TestClient(create_app(state))
    live.update("cam", np.zeros((720, 1280, 3), np.uint8), tracked_one_person())
    plain = client.get("/snapshot/cam").content
    boxed = client.get("/snapshot/cam?overlay=true").content
    assert plain != boxed  # the overlay drew something
    assert client.get("/snapshot/raw?overlay=true").status_code == 200  # no live view yet: the camera frame
