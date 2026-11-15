"""Cache what the models saw on a video, then replay only the rules over it in seconds.

Rule work needs many tries, but detector + tracker + pose take about a minute per 5-minute clip. So they
run ONCE per clip (`build_cache`): tracks and skeletons of every processed frame go to a compressed
file. `replay` then feeds them to a fresh ActionMonitor and RuleEngine, the same two objects the live
pipeline uses, in the same order (Pipeline._identity_rules_records). Tamper rules need pixels, so
they are not replayed; on footage from fixed cameras they fired 0 times in the full pipeline.

A cache holds skeletons for EVERY person (pose_scope all), so rules of any kind can be replayed.
"""

from __future__ import annotations

import gzip
import pickle
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from homeguard.evaluation import Fired, rule_kinds
from homeguard.events.rules import RuleEngine, TrackObs
from homeguard.events.trigger import Edge
from homeguard.storage import atomic
from homeguard.vision.actions import ActionMonitor, Person


@dataclass
class CachedFrame:
    t: float                      # seconds from the start of the clip
    tracks: list[tuple]           # (track id, class name, (x1, y1, x2, y2))
    people: list[tuple] | None    # (track id, pose box, keypoints) at action samples, else None


@dataclass
class Cache:
    clip: str
    width: int
    height: int
    seconds: float
    frames: list[CachedFrame]


def build_cache(pipe, camera: str, video: Path, out: Path, fps: float = 10.0) -> None:
    """Run the real pipeline over a video and store what the rules received. Atomic: an interrupted
    run leaves no cache file, so re-running simply does that clip again."""
    import cv2

    original = pipe.actions.update
    seen: list = []

    def spy(cam, t, people):
        seen.append([(p.track_id, np.asarray(p.box, np.float32), np.asarray(p.kps, np.float32)) for p in people])
        return original(cam, t, people)

    pipe.actions.update = spy
    cap = cv2.VideoCapture(str(video))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(video_fps / fps))
    pipe.camera(camera, fps=video_fps / step)
    start = datetime(2026, 1, 1, 12, 0)
    frames, i = [], 0
    while True:
        if i % step:
            if not cap.grab():
                break
        else:
            ok, frame = cap.read()
            if not ok:
                break
            t = i / video_fps
            seen.clear()
            _, _, tracked = pipe.process(camera, frame, start + timedelta(seconds=t))
            names = tracked.data.get("class_name", np.array([""] * len(tracked)))
            tracks = [(int(tracked.tracker_id[k]), str(names[k]), tuple(float(v) for v in tracked.xyxy[k]))
                      for k in range(len(tracked))]
            frames.append(CachedFrame(t, tracks, seen[0] if seen else None))
        i += 1
    cap.release()
    pipe.actions.update = original
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic.write_bytes(out, gzip.compress(pickle.dumps(Cache(video.name, width, height, i / video_fps, frames)), 3))


def load_cache(path: Path) -> Cache:
    return pickle.loads(gzip.decompress(path.read_bytes()))  # our own files only


MOTION_HOLD_S = 3.0                                                        # PipelineConfig.motion_hold_s
MOTION_VETO_KINDS = ("fall", "fight", "climb", "crouch", "run", "fast_limb")  # PipelineConfig.motion_veto_kinds


def replay(cache: Cache, camera: str, engine: RuleEngine, monitor: ActionMonitor, start: datetime,
           seats: list | None = None, furniture: list | None = None, moving: list | None = None) -> list[Fired]:
    """Rules over a cached clip; the order of calls matches the pipeline's. `seats` = [time, x1, y1, x2, y2]
    rows (scripts/meva_seats.py): each seat becomes known only at its time, as it would live.

    `moving` = the clip times at which the camera itself was moving (scripts/meva_motion.py, the same samples the
    live CameraMotion sees). A cache holds no pictures, so the camera-motion veto is applied from this list, exactly
    as pipeline.guarded_actions does it: forget the skeleton histories while moving, hold the pose-driven kinds back
    for MOTION_HOLD_S after. None = no veto (clips without a motion file, and every result before 2026-11-15)."""
    moving_at = {round(float(t), 2) for t in (moving or [])}
    last_move = -np.inf
    kinds = rule_kinds(engine)
    fired: list[Fired] = []
    pending = sorted(seats or [])
    beds = sorted(furniture or [])  # same [time, x1, y1, x2, y2] rows: beds and couches
    for f in cache.frames:
        now = start + timedelta(seconds=f.t)
        while pending and pending[0][0] <= f.t:
            monitor.add_seats(camera, [pending.pop(0)[1:]])
        while beds and beds[0][0] <= f.t:
            monitor.add_furniture(camera, [beds.pop(0)[1:]])
        obs = [TrackObs(tid, name, box, False, None, None, None) for tid, name, box in f.tracks]
        events = engine.on_tracks(camera, now, cache.width, cache.height, obs)
        moving_now = round(f.t, 2) in moving_at
        if moving_now:
            last_move = f.t
            monitor.reset_camera(camera)
        if f.people is not None:
            people = [Person(tid, box, kps) for tid, box, kps in f.people]
            actions = [] if moving_now else monitor.update(camera, now.timestamp(), people)
            if f.t - last_move <= MOTION_HOLD_S:
                actions = [a for a in actions if a.kind not in MOTION_VETO_KINDS]
            events += engine.on_actions(camera, now, cache.width, cache.height, actions, obs)
        fired += [Fired(cache.clip, e.rule_id, kinds.get(e.rule_id), e.severity, f.t)
                  for e in events if e.edge == Edge.FIRED]
    return fired
