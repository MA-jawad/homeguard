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
