"""The recall suite's scenarios through the shipped rules: each rule fires on its event and not on its look-alike.

These pin behaviour the unit tests of single functions missed: until 2026-11-08 the fall rule could never fire
(fell() is true ~1 s, the rule waits 2 s), and a bike hidden by a person for 6 s raised a theft alert.
"""

import numpy as np
import pytest

from homeguard import recall_scenarios as R
from homeguard.vision.actions import Person, fell


def draws(make, n=3):
    return [make(np.random.default_rng(100 + i)) for i in range(n)]


@pytest.mark.parametrize("make", [R.crouch_at_door, R.fall, R.climb, R.bike_ridden_off, R.bike_carried_off_lost,
                                  R.hit_parked_car])
def test_rule_fires_on_its_event(make):
    hits = [R.found(sc, R.run_scenario(sc)) for sc in draws(make)]
    assert sum(hits) >= 2, hits  # random views include hard ones; most must be found


@pytest.mark.parametrize("make", [R.tie_shoe, R.waist_bend, lambda r: R.sit(r, True), R.lie_down_slowly, R.sit_down,
                                  R.stairs, R.reach_up, R.jump, R.bike_walk_past, R.bike_occluded,
                                  lambda r: R.bike_occluded(r, True),
                                  # 2026-11-15: both fired on real footage before the fixes
                                  R.arms_up_legs_hidden, R.stand_up_and_stretch, R.driver_in_moving_car,
                                  R.passenger_waving_in_parked_car])
def test_rule_quiet_on_look_alike(make):
    assert not any(R.found(sc, R.run_scenario(sc)) for sc in draws(make))


def test_slow_lie_down_is_not_a_fall_but_a_fast_drop_is():
    def person(top, h, w):
        return Person(1, np.array([300, top, 300 + w, top + h], np.float32), np.zeros((17, 3), np.float32))
    tall = [person(200, 300, 100)] * 10
    fast = tall + [person(440, 60, 300)] * 6          # head from 200 to 440 px in 0.1 s
    slow = tall[:4] + [person(200 + 12 * i, 300 - 12 * i, 100 + 10 * i) for i in range(1, 6)] + \
        [person(260 + 4 * i, 240 - 4 * i, 260) for i in range(1, 8)]  # ratio flips, head drops ~100 px/s
    assert fell(fast) and not fell(slow, standing_height=300)


def test_selftest_passes_on_the_shipped_rules_and_catches_an_inert_rule(tmp_path):
    import yaml
    ok, rows = R.selftest(variants=2)
    assert ok, [r for r in rows if r["result"] != "PASS"]
    data = yaml.safe_load(R.RULES.read_text())
    for r in data["rules"]:
        if r["id"] == "fall":
            r["debounce_s"] = 600          # waits forever: inert
        if r["id"] == "crouching_at_door":
            r["camera"] = "front_door"     # a user's own camera id must not break the test
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump(data))
    ok, rows = R.selftest(variants=2, rules_path=path)
    by = {r["scenario"]: r["result"] for r in rows}
    assert not ok and by["fall_sideways"] == "FAIL" and by["squat_at_door"] == "PASS"
