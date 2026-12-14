"""Tests for the pipeline glue that needs no models: giving faces to person tracks, config."""

from __future__ import annotations

import numpy as np

from homeguard.config import data_dir
from homeguard.pipeline import faces_to_tracks, load_pipeline_config


def test_face_goes_to_the_person_whose_head_it_is():
    people = np.array([[100, 100, 200, 400],     # person 0
                       [150, 120, 260, 420]])    # person 1, overlapping
    faces = np.array([[120, 110, 150, 140],      # top of person 0 only
                      [200, 130, 240, 170],      # centre x=220: only inside person 1
                      [110, 350, 140, 380],      # at person 0's feet: not a head
                      [500, 100, 530, 130]])     # nobody there
    assert faces_to_tracks(faces, people) == [0, 1, None, None]


def test_overlap_picks_the_smaller_box():
    people = np.array([[0, 0, 400, 800], [50, 20, 150, 300]])  # a near person in front of a far one
    assert faces_to_tracks(np.array([[80, 40, 120, 80]]), people) == [1]


def test_no_faces_or_no_people():
    assert faces_to_tracks(np.zeros((0, 4)), np.array([[0, 0, 10, 10]])) == []
    assert faces_to_tracks(np.array([[0, 0, 5, 5]]), np.zeros((0, 4))) == [None]


def test_pipeline_config_defaults():
    cfg = load_pipeline_config()
    assert cfg.event_dir.is_relative_to(data_dir())  # snapshots never in the repo
    assert load_pipeline_config(cameras=["mot02"], face_cameras=["mot02"]).face_cameras == ("mot02",)


# ---- gating of the expensive stages (ReID, pose): logic only, no models ------------------------

from dataclasses import replace  # noqa: E402
from datetime import datetime  # noqa: E402

import supervision as sv  # noqa: E402

from homeguard.events.rules import CameraGeometry  # noqa: E402
from homeguard.pipeline import (CameraState, FrameInput, FrameTiming, Pipeline, PipelineConfig, _Work,  # noqa: E402
                                box_near_box, box_near_polygon)
from homeguard.vision.identity import Identity, IdentityConfig, IdentityResolver, Status  # noqa: E402
from homeguard.vision.pose import cut_square, square_crop_box  # noqa: E402


class _Engine:
    """Just what the gating needs from the RuleEngine: rules, zones and 'is this rule on now'."""

    def __init__(self, zones, rules=()):
        self.geometry = {"cam": CameraGeometry(zones=zones)}
        self.rules = list(rules)

    def _active(self, rule, now):
        return rule.when != "never"


def _bare_pipeline(zones=None, rules=(), **cfg) -> Pipeline:
    pipe = object.__new__(Pipeline)  # no models: only the gating methods are used
    pipe.cfg = replace(PipelineConfig(), **cfg)
    pipe.identity = IdentityResolver(IdentityConfig())
    pipe.engine = _Engine(zones or {}, rules)
    return pipe


def _work(boxes, names, t=0.0, cam=None, frames=1, size=(1000, 1000)):
    tracked = sv.Detections(xyxy=np.array(boxes, float), tracker_id=np.arange(1, len(boxes) + 1),
                            data={"class_name": np.array(names)})
    cam = cam or CameraState(tracker=None)
    cam.frames = frames
    frame = np.zeros((*size, 3), np.uint8)
    return _Work(FrameInput("cam", frame, datetime.fromtimestamp(1_800_000_000 + t)), cam, tracked,
                 tracked.data["class_name"], tracked.data["class_name"] == "person", FrameTiming(), 0.0, 0.0)


def test_box_near_box_and_polygon():
    person = np.array([100, 100, 150, 200])  # 100 px tall
    assert box_near_box(person, np.array([240, 100, 300, 200]), 1.0)       # 90 px away < 1 height
    assert not box_near_box(person, np.array([260, 100, 300, 200]), 1.0)   # 110 px away
    square = np.array([[300, 0], [400, 0], [400, 400], [300, 400]], float)
    assert not box_near_polygon(person, square, 0.0)
    assert box_near_polygon(person, square, 1.5)                           # grown by 150 px: touches
    tiny_zone = np.array([[120, 150], [130, 150], [130, 160]], float)      # zone corner inside the box
    assert box_near_polygon(person, tiny_zone, 0.0)


def test_pose_only_for_people_a_skeleton_rule_can_use():
    from homeguard.events.rules import Rule

    zones = {"gate": [(0.0, 0.0), (0.2, 0.0), (0.2, 0.2), (0.0, 0.2)]}  # top-left 200 x 200 px
    climb_at_gate = Rule("climb", "action", camera="cam", zone="gate", action="climb")
    vandalism = Rule("vandalism", "vandalism", camera="*")
    fight_anywhere = Rule("fight", "action", camera="*", action="fight")
    boxes = [[50, 50, 100, 150],      # 1: in the zone
             [600, 600, 650, 700],    # 2: next to the bike
             [400, 800, 450, 900],    # 3: nowhere special
             [660, 600, 760, 700]]    # 4: the bike
    names = ["person", "person", "person", "bicycle"]
    pipe = _bare_pipeline(zones, [climb_at_gate, vandalism], pose_zone_margin=0.0, parked_after_s=5.0)
    cam = CameraState(tracker=None)
    assert pipe._pose_candidates(_work(boxes, names, t=0.0, cam=cam)) == [0]     # bike not parked for 5 s yet
    assert pipe._pose_candidates(_work(boxes, names, t=6.0, cam=cam)) == [0, 1]  # now it is: its neighbour too
    # Only the zone rule: the person at the bike no longer matters.
    assert _bare_pipeline(zones, [climb_at_gate], pose_zone_margin=0.0)._pose_candidates(_work(boxes, names)) == [0]
    # A camera-wide action rule (the shipped fight rule) needs everybody's skeleton.
    assert _bare_pipeline(zones, [climb_at_gate, fight_anywhere])._pose_candidates(_work(boxes, names)) == [0, 1, 2]
    # No skeleton rule on this camera (or none active at this hour): no pose at all.
    off = Rule("fight", "action", camera="*", action="fight", when="never")
    assert _bare_pipeline(zones, [off])._pose_candidates(_work(boxes, names)) == []
    assert _bare_pipeline(zones, [], pose_scope="all")._pose_candidates(_work(boxes, names)) == [0, 1, 2]


def test_reid_fast_while_pending_then_every_n():
    pipe = _bare_pipeline(reid_new_every_n=2, reid_every_n=15, min_reid_height_px=64)
    cam = CameraState(tracker=None)
    tall, short = [0, 0, 50, 200], [0, 0, 20, 40]
    w = _work([tall, short], ["person", "person"], cam=cam, frames=10)
    assert pipe._reid_due(w, 0) and not pipe._reid_due(w, 1)   # new track: now; too small: never
    cam.reid_last[1] = 10
    assert not pipe._reid_due(_work([tall], ["person"], cam=cam, frames=11), 0)
    assert pipe._reid_due(_work([tall], ["person"], cam=cam, frames=12), 0)   # pending: every 2nd frame
    pipe.identity._track("cam", 1, datetime.now()).identity = Identity(Status.UNKNOWN)
    assert not pipe._reid_due(_work([tall], ["person"], cam=cam, frames=24), 0)  # decided: wait 15
    assert pipe._reid_due(_work([tall], ["person"], cam=cam, frames=25), 0)


def test_square_crop_maps_back_to_the_frame():
    x0, y0, side = square_crop_box(np.array([100, 50, 150, 250]), pad=0.1)
    assert side == 240 and (x0, y0) == (5, 30)              # 200 px tall * 1.2, same centre
    frame = np.zeros((100, 100, 3), np.uint8)
    frame[:, :] = 255
    crop = cut_square(frame, -50, -50, 200, 100)              # half of it outside the frame
    assert crop.shape == (100, 100, 3)
    assert crop[10, 10, 0] == 114 and crop[60, 60, 0] == 255  # outside = grey padding, inside = frame


# ---- day / night detector routing by the clock (no models) ---------------------------------------

class _FakeDetector:
    def __init__(self, name):
        self.name, self.calls = name, []

    def detect_batch(self, frames):
        self.calls.append(len(frames))
        return [self.name] * len(frames), 1.0


def _routed_pipeline(night_cfg, with_night=True):
    from homeguard.runtime.clock_router import routers_from_config
    pipe = object.__new__(Pipeline)
    pipe.detector = _FakeDetector("day")
    pipe.clock = routers_from_config(night_cfg)
    pipe.night_detector = _FakeDetector("night") if with_night else None
    pipe._is_night = {}
    return pipe


def test_without_a_night_model_every_frame_goes_to_the_day_detector():
    pipe = _routed_pipeline({"default": {"mode": "always_night"}}, with_night=False)
    assert pipe.detector_for("cam", datetime(2026, 12, 14, 23, 0)) is pipe.detector


def test_the_default_config_never_loads_the_night_model():
    pipe = object.__new__(Pipeline)
    pipe._setup_night("accuracy_night.pt", {"default": {"mode": "always_day"}})
    assert pipe.night_detector is None  # every camera always_day: no second model in memory


def test_frames_go_to_the_detector_their_camera_clock_picks_and_share_one_call_each():
    cfg = {"default": {"mode": "always_day"},
           "cameras": {"yard": {"mode": "schedule", "tz": "Asia/Kolkata", "night_start": "18:30", "night_end": "06:00"}}}
    pipe = _routed_pipeline(cfg)
    from zoneinfo import ZoneInfo
    late = datetime(2026, 12, 14, 23, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    noon = datetime(2026, 12, 14, 12, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    dets, _ = pipe.detect_many([("yard", None, late), ("hall", None, late), ("yard", None, noon), ("hall", None, noon)])
    assert dets == ["night", "day", "day", "day"]          # the unlisted hall stays on the day model
    assert pipe.night_detector.calls == [1] and pipe.detector.calls == [3]


def test_doctor_says_when_each_camera_gets_the_night_detector():
    from homeguard.cli import night_routing_lines
    lines = night_routing_lines({"default": {"mode": "always_day"},
                                 "cameras": {"yard": {"mode": "schedule", "tz": "Asia/Kolkata"},
                                             "gate": {"mode": "sun", "lat": 17.4, "lon": 78.5}}})
    assert lines == ["other cameras: always_day", "yard: 18:30-06:00 Asia/Kolkata", "gate: sun below -6 degrees at 17.4, 78.5"]


def test_the_shipped_night_config_routes_no_camera_to_night():
    from homeguard.config import CONFIG_DIR, load_yaml
    from homeguard.runtime.clock_router import routers_from_config
    # Offline evaluations replay old footage with today's clock: a shipped night camera would change their results.
    assert not routers_from_config(load_yaml(CONFIG_DIR / "night.yaml")).can_ever_be_night()
