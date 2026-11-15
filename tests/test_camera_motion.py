"""Camera-motion veto: a moving CAMERA must hold pose-driven alerts back; moving PEOPLE and lighting must not."""

from types import SimpleNamespace

import cv2
import numpy as np

from homeguard.pipeline import guarded_actions
from homeguard.vision.actions import ActionMonitor, ActionObs
from homeguard.vision.camera_motion import CameraMotion, MotionConfig, measure, small_grey, veto_times
from homeguard.vision.video_actions import VideoActionDetector

FPS = 10


def scene(seed: int = 0) -> np.ndarray:
    """A wide textured picture (blocks of random grey, like buildings and cars) to cut camera views out of."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(40, 220, (27, 96), dtype=np.uint8)
    return cv2.cvtColor(cv2.resize(coarse, (3840, 1080), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)


def view(world: np.ndarray, x: float) -> np.ndarray:
    return world[:, int(x):int(x) + 1920].copy()


def feed(frames, cfg=MotionConfig()):
    motion = CameraMotion(cfg)
    return [motion.update("cam", i / FPS, f) for i, f in enumerate(frames)]


def test_measured_speed_matches_a_known_pan():
    world = scene()
    a, b = small_grey(view(world, 0)), small_grey(view(world, 96))   # 96 px of a 1920x1080 view in 0.1 s
    before = a.copy()
    speed, response, support = measure(a, b, 0.1)
    true_speed = 96 / np.hypot(1920, 1080) / 0.1                     # 0.44 picture-diagonals per second
    assert abs(speed - true_speed) < 0.05 and response > 0.1
    assert support > 0.8, "shifting the old picture by the measured amount must make it match the new one everywhere"
    # OpenCV's phaseCorrelate multiplies its inputs by the window IN PLACE when it is given one; the first version
    # of measure() passed the stored previous picture straight in and damaged it.
    assert np.array_equal(a, before)


def test_a_person_moving_close_to_the_camera_in_a_plain_room_is_not_a_camera_move():
    # Found on real fall clips (GMDCSA-24): the person is the only thing with detail that moves, so phase correlation
    # reports the person's shift. But only the person's part of the picture supports that shift.
    room = np.full((1080, 1920, 3), 150, np.uint8)
    cv2.rectangle(room, (1300, 100), (1700, 900), (90, 60, 30), -1)        # a door
    for x in range(0, 1920, 160):                                           # dots on the floor
        cv2.circle(room, (x + 40, 1000), 25, (60, 60, 60), -1)
    rng = np.random.default_rng(1)
    shirt = cv2.resize(rng.integers(0, 255, (16, 10), dtype=np.uint8), (400, 700), interpolation=cv2.INTER_NEAREST)
    frames = []
    for i in range(20):                                                      # a big person dropping 60 px per frame
        f = room.copy()
        y = 50 + 60 * min(i, 5)
        f[y:y + 700, 500:900] = shirt[..., None]
        frames.append(f)
    a, b = small_grey(frames[1]), small_grey(frames[2])
    speed, _, support = measure(a, b, 0.1)
    assert speed >= 0.15, "the person's own shift IS seen as fast: this is what fooled the first version"
    assert support < 0.5, "only the person's cells support a shift; the still room does not"
    assert not any(veto for veto, _ in feed(frames))


def test_a_still_camera_with_a_walking_person_is_not_moving():
    world = scene()
    frames = []
    for i in range(40):
        f = view(world, 500)
        cv2.rectangle(f, (200 + 30 * i, 500), (320 + 30 * i, 900), (20, 20, 20), -1)  # a person-sized box walking by
        frames.append(f)
    assert not any(veto for veto, _ in feed(frames))


def test_a_brightness_change_is_not_a_camera_move():
    world = scene()
    frames = [view(world, 500)] * 10 + [(view(world, 500) * 0.5).astype(np.uint8)] * 10   # the light goes down
    assert not any(veto for veto, _ in feed(frames))


def test_a_pan_sets_the_veto_and_it_is_held_then_released():
    world = scene()
    still, pan = [view(world, 100)] * 10, [view(world, 100 + 60 * i) for i in range(1, 11)]   # 1 s pan, 0.27 diag/s
    after = [view(world, 700)] * 50
    out = feed(still + pan + after)
    assert not any(veto for veto, _ in out[:10])
    assert any(now for _, now in out[10:20]), "the pan must be seen while it happens"
    assert all(veto for veto, _ in out[12:20 + 28]), "veto during the pan and for hold_s (3 s) after it"
    assert not out[-1][0], "released after the hold"
    assert not any(now for _, now in out[21:]), "a camera that has stopped is not 'moving now'"


def test_one_odd_sample_is_not_enough():
    world = scene()
    frames = [view(world, 100)] * 10 + [view(world, 160)] * 10   # the view jumps once and stays
    assert not any(veto for veto, _ in feed(frames))


def test_veto_off_never_holds_anything_back():
    world = scene()
    assert not any(veto for veto, _ in feed([view(world, 60 * i) for i in range(20)], MotionConfig(enabled=False)))


def test_offline_veto_times_agree_with_the_live_class():
    samples = [(0.1, 0.01, 0.8, 0.0), (0.2, 0.30, 0.7, 0.9), (0.3, 0.40, 0.7, 0.9), (0.4, 0.50, 0.05, 0.9),
               (0.5, 0.40, 0.8, 0.9), (0.6, 0.40, 0.8, 0.0), (0.7, 0.02, 0.8, 0.9)]
    # 2 in a row needed; a low response does not count, and neither does a shift that explains nothing
    assert veto_times(samples) == [0.3]


# ---- the pipeline step: models are cleared while moving and held back during the veto ----------------------------

class FakeMonitor:
    """Stands in for ActionMonitor: always reports a fall and a fast limb for track 1."""

    def __init__(self):
        self.resets = self.updates = 0

    def reset_camera(self, camera):
        self.resets += 1

    def update(self, camera, t, people):
        self.updates += 1
        return [ActionObs("fall", (1,), 1.0), ActionObs("loud_noise", (1,), 1.0)]


KINDS = ("fall", "fight", "climb", "crouch", "run", "fast_limb")
PEOPLE = [SimpleNamespace(track_id=1, box=(0, 0, 10, 40))]


def run_step(frames, with_motion=True):
    motion = CameraMotion() if with_motion else None
    monitor = FakeMonitor()
    video = VideoActionDetector({"fight": lambda batch: np.array([0.9])}, hold_s=3.0)   # a model that always fires
    kinds = [sorted({a.kind for a in guarded_actions(motion, monitor, video, KINDS, "cam", i / FPS, f, PEOPLE, PEOPLE)})
             for i, f in enumerate(frames)]
    return kinds, monitor


def test_still_camera_passes_every_action_through():
    world = scene()
    kinds, monitor = run_step([view(world, 100)] * 60)
    assert kinds[-1] == ["fall", "fight", "loud_noise"] and monitor.resets == 0


def test_moving_camera_blocks_pose_kinds_and_clears_the_models():
    world = scene()
    frames = [view(world, 100)] * 40 + [view(world, 100 + 60 * i) for i in range(1, 11)] + [view(world, 700)] * 70
    kinds, monitor = run_step(frames)
    assert "fall" in kinds[39] and "fight" in kinds[39]                  # before the pan: both fire
    assert all("fall" not in k and "fight" not in k for k in kinds[42:50 + 28]), "held back during pan + hold"
    assert monitor.resets >= 5, "the skeleton histories are cleared while the camera moves"
    assert "loud_noise" in kinds[50 + 10], "a kind that is not in the veto list is not held back"
    assert "fall" in kinds[-1] and "fight" in kinds[-1], "alerts come back after the hold"
    same, _ = run_step(frames, with_motion=False)
    assert all("fall" in k for k in same), "without the veto nothing is held back"


def test_pose_not_due_feeds_the_video_model_but_returns_nothing():
    world = scene()
    video = VideoActionDetector({"fight": lambda batch: np.array([0.9])}, hold_s=3.0)
    out = guarded_actions(CameraMotion(), FakeMonitor(), video, KINDS, "cam", 0.0, view(world, 0), None, PEOPLE)
    assert out is None and len(video.cams["cam"].frames) == 1


def test_action_monitor_forgets_a_camera():
    m = ActionMonitor()
    m.history["a"], m.history["b"] = [[1]], [[2]]
    m.fallen = {("a", 1), ("b", 2)}
    m.fall_until[("a", 1)] = 9.0
    m.last_upright[("a", 1)] = np.zeros(4)
    m.reset_camera("a")
    assert "a" not in m.history and "b" in m.history
    assert m.fallen == {("b", 2)} and not m.fall_until and not m.last_upright


# ---- cached replays (evaluations) apply the same veto from a list of moving times ---------------------------------

def test_replay_holds_a_fall_back_when_the_camera_moved_and_not_otherwise():
    import numpy as np

    from homeguard import recall_scenarios as R
    from homeguard.events.rules import RuleEngine
    from homeguard.replay import replay

    sc = R.fall(np.random.default_rng(0))                      # a synthetic sideways fall: the fall rule fires on it
    cache = sc.scene.cache()

    def falls(moving):
        engine = RuleEngine.from_config(R.RULES, R.ZONES)
        fired = replay(cache, "replay", engine, ActionMonitor(None), R.DAY_START, sc.seats, sc.furniture, moving=moving)
        return [f for f in fired if f.rule_id == sc.rule]

    assert R.found(sc, falls(None)), "no motion file: the fall is reported, as before"
    assert R.found(sc, falls([])), "a still camera: the fall is reported"
    # The camera "moves" at every sample of the clip: everything is held back, the fall is not reported. This is the
    # stated cost of the veto: a real fall during a camera move is lost.
    assert not falls([round(f.t, 2) for f in cache.frames])
    # A short move at the very start: the veto ends 3 s later, the person is still on the floor, the fall is reported.
    assert R.found(sc, falls([round(f.t, 2) for f in cache.frames if f.t < 0.3]))
