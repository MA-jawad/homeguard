"""Tests for identity fusion (face at the door -> same-day body gallery -> other cameras).

Embeddings are synthetic: each "person" is a random unit vector, and crops are noisy copies of it.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from homeguard.config import ConfigError
from homeguard.vision.identity import IdentityResolver, Status, load_identity_config

T0 = datetime(2026, 11, 1, 10, 0, 0)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


class People:
    """Random 'appearance' vectors; crops = appearance + small noise (cosine about 0.9 to it)."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.looks: dict[str, np.ndarray] = {}

    def look(self, name: str) -> np.ndarray:
        if name not in self.looks:
            self.looks[name] = unit(self.rng.normal(size=512))
        return self.looks[name]

    def crop(self, name: str, noise: float = 0.02) -> np.ndarray:
        return unit(self.look(name) + self.rng.normal(scale=noise, size=512))


def resolver(**overrides) -> IdentityResolver:
    return IdentityResolver(load_identity_config(**overrides))


def enrol_at_door(r: IdentityResolver, people: People, name: str, track_id: int, now: datetime,
                  crops: int = 5) -> None:
    for i in range(crops):
        r.observe_body("door", track_id, people.crop(name), now + timedelta(seconds=i))
    r.observe_face("door", track_id, name, 0.6, now)
    r.observe_face("door", track_id, name, 0.6, now)


def walk(r: IdentityResolver, people: People, name: str, camera: str, track_id: int, now: datetime, crops: int = 5):
    for i in range(crops):
        r.observe_body(camera, track_id, people.crop(name), now + timedelta(seconds=i))
    return r.resolve(camera, track_id, now + timedelta(seconds=crops))


# ---- face ------------------------------------------------------------------------------

def test_face_votes_name_a_track_and_feed_the_gallery():
    r, p = resolver(), People()
    r.observe_body("door", 1, p.crop("asha"), T0)
    assert r.observe_face("door", 1, "asha", 0.55, T0).status == Status.PENDING  # 1 vote < 2
    ident = r.observe_face("door", 1, "asha", 0.65, T0)
    assert ident.status == Status.KNOWN and ident.name == "asha" and ident.source == "face"
    assert ident.score == pytest.approx(0.60)
    assert len(r.gallery.crops["asha"]) == 1  # the crop seen before the name was back-filled


def test_conflicting_face_votes():
    r = resolver()
    for name in ("asha", "asha", "ravi", "ravi"):
        ident = r.observe_face("door", 1, name, 0.6, T0)
    assert ident.status == Status.CONFLICT and ident.name is None


def test_unknown_faces_make_an_unknown_track():
    r = resolver()
    for _ in range(3):
        ident = r.observe_face("door", 7, None, 0.1, T0)
    assert ident.status == Status.UNKNOWN and ident.source == "face"


# ---- body ------------------------------------------------------------------------------

def test_identity_carried_to_another_camera():
    r, p = resolver(), People()
    enrol_at_door(r, p, "asha", 1, T0)
    enrol_at_door(r, p, "ravi", 2, T0)
    ident = walk(r, p, "asha", "garden", 11, T0 + timedelta(minutes=10))
    assert ident.status == Status.PROBABLE and ident.name == "asha" and ident.source == "body"


def test_stranger_is_unknown():
    r, p = resolver(), People()
    enrol_at_door(r, p, "asha", 1, T0)
    ident = walk(r, p, "stranger", "garden", 11, T0 + timedelta(minutes=10))
    assert ident.status == Status.UNKNOWN and ident.name is None


def test_pending_until_enough_crops():
    r, p = resolver(min_body_crops=3), People()
    enrol_at_door(r, p, "asha", 1, T0)
    assert walk(r, p, "asha", "garden", 11, T0, crops=2).status == Status.PENDING


def test_no_gallery_means_unknown():
    r, p = resolver(), People()
    assert walk(r, p, "asha", "garden", 11, T0).status == Status.UNKNOWN


def test_two_similar_people_are_ambiguous():
    r, p = resolver(), People()
    # Twins in matching clothes: nearly the same appearance vector.
    p.looks["twin_b"] = unit(p.look("twin_a") + 0.01 * p.rng.normal(size=512))
    enrol_at_door(r, p, "twin_a", 1, T0)
    enrol_at_door(r, p, "twin_b", 2, T0)
    ident = walk(r, p, "twin_a", "garden", 11, T0 + timedelta(minutes=5))
    assert ident.status == Status.AMBIGUOUS and not ident.is_known_person


def test_body_never_overrides_face():
    r, p = resolver(), People()
    enrol_at_door(r, p, "asha", 1, T0)
    enrol_at_door(r, p, "ravi", 2, T0 + timedelta(minutes=1))
    # Track 2 is face-confirmed as ravi; even asha-looking crops do not change that.
    for _ in range(5):
        r.observe_body("door", 2, p.crop("asha"), T0 + timedelta(minutes=2))
    assert r.resolve("door", 2, T0 + timedelta(minutes=2)).name == "ravi"


# ---- conflicts, presence, day rollover ------------------------------------------------

def test_same_name_on_two_cameras_at_once_is_a_conflict():
    r, p = resolver(), People()
    enrol_at_door(r, p, "asha", 1, T0)
    t = T0 + timedelta(minutes=10)
    first = walk(r, p, "asha", "garden", 11, t)
    second = walk(r, p, "asha", "gate", 12, t)
    assert first.status == Status.PROBABLE or second.status == Status.PROBABLE
    assert Status.CONFLICT in (r.tracks[("garden", 11)].identity.status, r.tracks[("gate", 12)].identity.status)


def test_overlapping_cameras_are_not_a_conflict():
    r, p = resolver(overlapping_cameras=[["garden", "gate"]]), People()
    enrol_at_door(r, p, "asha", 1, T0)
    t = T0 + timedelta(minutes=10)
    assert walk(r, p, "asha", "garden", 11, t).status == Status.PROBABLE
    assert walk(r, p, "asha", "gate", 12, t).status == Status.PROBABLE


def test_presence_downgrades_a_person_who_is_away():
    class Away:
        def who_is_home(self, now):
            return {"ravi"}

    r, p = IdentityResolver(load_identity_config(), presence=Away()), People()
    enrol_at_door(r, p, "asha", 1, T0)
    ident = walk(r, p, "asha", "garden", 11, T0 + timedelta(minutes=10))
    assert ident.status == Status.AMBIGUOUS and "not home" in ident.note


def test_gallery_expires_at_day_rollover():
    r, p = resolver(day_rollover_hour=4), People()
    enrol_at_door(r, p, "asha", 1, datetime(2026, 11, 1, 22, 0))
    # 02:00 next night still belongs to 1 Nov (before the 04:00 rollover).
    assert walk(r, p, "asha", "garden", 11, datetime(2026, 11, 2, 2, 0)).status == Status.PROBABLE
    # 05:00: new day, gallery empty, yesterday's body-based names dropped.
    assert walk(r, p, "asha", "garden", 12, datetime(2026, 11, 2, 5, 0)).status == Status.UNKNOWN
    assert r.tracks[("garden", 11)].identity.status == Status.PENDING


def test_end_track_forgets_it():
    r, p = resolver(), People()
    enrol_at_door(r, p, "asha", 1, T0)
    r.end_track("door", 1)
    assert ("door", 1) not in r.tracks and "asha" in r.gallery.crops  # gallery keeps the day's look


def test_gallery_keeps_newest_crops():
    r, p = resolver(max_gallery_crops=4), People()
    enrol_at_door(r, p, "asha", 1, T0, crops=10)
    assert len(r.gallery.crops["asha"]) == 4


def test_config_rejects_unknown_keys():
    with pytest.raises(ConfigError):
        load_identity_config(typo=1)


def test_face_identity_records_when_the_face_last_matched():
    r = resolver()
    r.observe_face("door", 1, "asha", 0.6, T0)
    ident = r.observe_face("door", 1, "asha", 0.6, T0 + timedelta(seconds=5))
    assert ident.face_time == T0 + timedelta(seconds=5)
