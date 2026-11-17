"""Day / night router: switches only after the reading has stayed on the other side for the hold time."""

import numpy as np

from homeguard.runtime.night_router import DayNightRouter, thumb_grey


def feed(router, readings, step=1.0):
    return [router.update_reading("cam", i * step, g) for i, g in enumerate(readings)]


def test_starts_in_the_state_of_the_first_reading():
    assert feed(DayNightRouter(), [40])[0] is True
    assert feed(DayNightRouter(), [150])[0] is False


def test_dusk_switches_to_night_only_after_the_hold():
    states = feed(DayNightRouter(hold_s=10), [150] * 5 + [60] * 20)
    assert not any(states[:15]), "below the threshold for less than 10 s: still day"
    assert all(states[16:]), "after 10 s below it: night"


def test_headlights_for_a_few_seconds_do_not_switch_back_to_day():
    states = feed(DayNightRouter(hold_s=10), [40] * 5 + [200] * 6 + [40] * 10)
    assert all(states)


def test_the_dead_band_keeps_the_state():
    # Night, then readings between 89 and 94 for a minute: neither side is crossed, the state holds.
    assert all(feed(DayNightRouter(hold_s=10), [40] + [91] * 60))
    assert not any(feed(DayNightRouter(hold_s=10), [150] + [91] * 60))


def test_cameras_are_independent():
    r = DayNightRouter(hold_s=10)
    r.update_reading("a", 0, 40)
    r.update_reading("b", 0, 150)
    assert r.update_reading("a", 1, 40) and not r.update_reading("b", 1, 150)


def test_thumb_grey_reads_brightness():
    assert thumb_grey(np.zeros((720, 1280, 3), np.uint8)) == 0.0
    assert abs(thumb_grey(np.full((720, 1280, 3), 200, np.uint8)) - 200.0) < 1e-6
