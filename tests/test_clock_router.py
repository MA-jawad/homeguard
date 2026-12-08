"""Clock-based day / night routing (batch 2026-12): the sun's position decides, brightness only confirms at twilight."""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from homeguard.runtime.clock_router import CameraClock, ClockRouter, routers_from_config, sun_elevation

DELHI = (28.61, 77.21)   # a known place for sanity values


def test_sun_is_high_at_noon_and_below_the_horizon_at_midnight():
    noon = datetime(2026, 6, 21, 12, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    midnight = datetime(2026, 6, 21, 0, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    assert sun_elevation(*DELHI, noon) > 75          # summer solstice near the tropic: sun almost overhead
    assert sun_elevation(*DELHI, midnight) < -30


def test_equinox_sunset_at_the_equator_is_near_6_pm_solar_time():
    # At lon 0 on the March equinox the sun sets close to 18:00 UTC (within a few minutes: refraction is ignored).
    before = sun_elevation(0.0, 0.0, datetime(2026, 3, 20, 17, 50, tzinfo=timezone.utc))
    after = sun_elevation(0.0, 0.0, datetime(2026, 3, 20, 18, 10, tzinfo=timezone.utc))
    assert before > 0 > after
    assert abs(before - after) == pytest.approx(5.0, abs=0.5)  # 15 degrees an hour


def cam(**kw):
    return ClockRouter({"c": CameraClock(**kw)})


def test_sun_mode_follows_the_sun_not_the_picture():
    r = cam(mode="sun", lat=DELHI[0], lon=DELHI[1], tz="Asia/Kolkata")
    assert r.is_night("c", datetime(2026, 12, 9, 23, 0), frame_grey=200) is True   # lit yard at night: still night
    assert r.is_night("c", datetime(2026, 12, 9, 12, 0), frame_grey=20) is False   # dim corridor at noon: still day


def test_brightness_only_counts_inside_the_twilight_band():
    r = cam(mode="sun", lat=DELHI[0], lon=DELHI[1], tz="Asia/Kolkata", confirm_brightness=True)
    # Sunset in Delhi on 9 Dec is ~17:25 IST; at 17:30 the sun is between -6 and +3 degrees.
    when = datetime(2026, 12, 9, 17, 30)
    assert -6 < sun_elevation(*DELHI, when.replace(tzinfo=ZoneInfo("Asia/Kolkata"))) < 3
    assert r.is_night("c", when, frame_grey=30) is True       # dark picture at twilight: switches early
    r2 = cam(mode="sun", lat=DELHI[0], lon=DELHI[1], tz="Asia/Kolkata", confirm_brightness=True)
    assert r2.is_night("c", when, frame_grey=200) is False    # bright picture at twilight: stays day
    assert r2.is_night("c", datetime(2026, 12, 9, 13, 0), frame_grey=10) is False  # outside the band: the clock


def test_schedule_wraps_midnight_and_pins_are_fixed():
    r = cam(mode="schedule", tz="Asia/Kolkata", night_start="18:30", night_end="06:00")
    assert r.is_night("c", datetime(2026, 12, 9, 23, 0)) and r.is_night("c", datetime(2026, 12, 9, 5, 59))
    assert not r.is_night("c", datetime(2026, 12, 9, 6, 0))
    assert cam(mode="always_day").is_night("c", datetime(2026, 12, 9, 2, 0)) is False
    assert cam(mode="always_night").is_night("c", datetime(2026, 12, 9, 12, 0)) is True


def test_unlisted_cameras_use_the_default_and_bad_configs_fail():
    r = routers_from_config({"default": {"mode": "always_day"}, "cameras": {"gate": {"mode": "always_night"}}})
    assert r.is_night("gate", datetime(2026, 1, 1, 12, 0)) and not r.is_night("other", datetime(2026, 1, 1, 0, 0))
    with pytest.raises(ValueError):
        CameraClock(mode="sun")          # no location
    with pytest.raises(ValueError):
        CameraClock(mode="dusk")
