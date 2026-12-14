"""One frame through the whole system: detect -> track -> face (door) -> body ReID -> identity -> rules.

The Pipeline holds the shared models (one detector, one face analyser, one ReID encoder: loaded
once, used by every camera) and the per-camera state (a tracker per camera, because track ids
only make sense within one camera). `process()` takes one frame and returns the new events.
It knows nothing about RTSP or threads, so the same code runs live (main.py) and on recorded
public sequences (scripts/eval_events_mot17.py).

`process_batch()` takes the newest frame of SEVERAL cameras at once. Detection, tracking and faces
run per camera; then the body-ReID crops of all cameras go through OSNet in one call, and the pose
crops of all cameras through the pose model in one call (fewer, bigger GPU jobs); then rules run
per camera again. The expensive stages are also GATED (docs/decisions.md, "Gating ReID and pose"):
- body ReID: new or unconfirmed tracks often, settled tracks only every `reid_every_n` frames;
- pose: only when the action monitor wants a sample (10 fps) and only for people a skeleton rule
  can use (whole camera for camera-wide rules, a zone for zone-bound ones, parked vehicles for
  vandalism); a camera with no such rule active gets no pose at all.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import supervision as sv

from homeguard.config import CONFIG_DIR, ConfigError, load_yaml
from homeguard.events.counting import Crossing, LineCounter, load_count_lines
from homeguard.events.rules import Event, RuleEngine, TrackObs
from homeguard.events.sink import EventRecord, EventSink, default_event_dir
from homeguard.events.trigger import Edge
from homeguard.vision.detect import Detector, load_detector_config
from homeguard.vision.identity import Identity, IdentityResolver, load_identity_config
from homeguard.vision.track import Tracker, load_tracker_config

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineConfig:
    cameras: tuple[str, ...] = ("replay",)
    profile: str = "auto"
    recognition: bool = False      # opt-in: faces + body ReID
    face_cameras: tuple[str, ...] = ()
    reid_schedule: str = "adaptive"   # adaptive (gated, see _reid_due) | fixed (every reid_every_n, staggered)
    reid_every_n: int = 15            # settled tracks: embed once every this many processed frames
    reid_new_every_n: int = 2         # new / unconfirmed tracks (and door tracks feeding the gallery)
    min_reid_height_px: int = 64
    tamper_every_s: float = 1.0
    forget_track_s: float = 30.0
    event_dir: Path = field(default_factory=default_event_dir)
    snapshots: bool = True
    daily_summary_at: str | None = "21:00"
    relink: str = "position"
    batch_detection: bool = False
    actions: bool | str = "auto"
    pose_model: str = "yolo26s-pose.pt"
    seat_scan_every_s: float = 30.0   # look for chairs / benches this often per camera (sitting vs crouching)
    pose_backend: str = "auto"        # auto = the detector's backend (from the profile) | torch | tensorrt | onnx | openvino
    pose_mode: str = "frame"          # frame = whole frame per camera (faster with several people) | crops
    pose_imgsz: int = 320             # crops mode: each person's square crop is resized to this
    pose_scope: str = "rules"         # rules = only people a skeleton rule can use (_pose_needs) | all
    pose_zone_margin: float = 0.5     # a box this many of its own heights from a zone still counts
    parked_after_s: float = 5.0       # a vehicle that has not moved for this long counts as parked
    near_vehicle: float = 1.0         # "near" a parked vehicle = within this many body heights
    fight_model: str = "actions/fight_gru_hardneg.pt"
    fall_model: str = "actions/fall_gru.pt"   # optional: used with the fall rule when the file exists
    fight_threshold: float = 0.7
    # Camera-motion veto (vision/camera_motion.py): no pose-driven alerts while the camera itself moves.
    motion_veto: bool = True
    motion_min_speed: float = 0.15    # picture-diagonals per second
    motion_hold_s: float = 3.0
    motion_veto_kinds: tuple[str, ...] = ("fall", "fight", "climb", "crouch", "run", "fast_limb")


def load_pipeline_config(path: Path | None = None, **overrides: object) -> PipelineConfig:
    data = load_yaml(path or CONFIG_DIR / "pipeline.yaml")
    data.update({k: v for k, v in overrides.items() if v is not None})
    event_dir = data.pop("event_dir", None)
    data["event_dir"] = Path(event_dir).expanduser() if event_dir else default_event_dir()
    data["cameras"] = tuple(data.get("cameras") or ())
    data["face_cameras"] = tuple(data.get("face_cameras") or ())
    if "motion_veto_kinds" in data:
        data["motion_veto_kinds"] = tuple(data["motion_veto_kinds"] or ())
    try:
        return PipelineConfig(**data)
    except TypeError as e:
        raise ConfigError(f"bad pipeline config: {e}") from e


@dataclass
class FrameTiming:
    """Milliseconds per stage for one frame (for the live summary and the benchmark)."""
    pose: float = 0.0
    detect: float = 0.0
    track: float = 0.0
    face: float = 0.0
    reid: float = 0.0
    events: float = 0.0   # rules, line counting, action rules, tamper, event records
    total: float = 0.0


@dataclass
class CameraState:
    tracker: Tracker
    relinker: object | None = None
    frames: int = 0
    last_seen: dict[int, float] = field(default_factory=dict)  # track id -> monotonic time
    last_tamper: float = -np.inf
    last_seat_scan: float = -np.inf
    reid_last: dict[int, int] = field(default_factory=dict)    # track id -> frame number of its last embedding
    rest: dict[int, tuple[float, float, float]] = field(default_factory=dict)  # vehicle id -> (x, y, still since)


@dataclass
class FrameInput:
    """One camera's frame for process_batch."""
    camera_id: str
    frame: np.ndarray
    now: datetime
    grab_mono: float | None = None
    frame_age_s: float | None = 0.0
    detections: sv.Detections | None = None
    detect_ms: float | None = None


@dataclass
class _Work:
    """What process_batch carries for one frame between its steps."""
    inp: FrameInput
    cam: CameraState
    tracked: sv.Detections
    names: np.ndarray
    is_person: np.ndarray
    timing: FrameTiming
    t_start: float
    mono: float
    reid_pick: list[int] = field(default_factory=list)
    pose_pick: list[int] = field(default_factory=list)
    pose_due: bool = False


def faces_to_tracks(face_boxes: np.ndarray, person_boxes: np.ndarray) -> list[int | None]:
    """Give each face to the person box it belongs to: the face centre must be inside the box and
    in its top 40 % (where a head is). With overlapping people, the smallest such box wins
    (the person nearer the face). Returns an index into person_boxes, or None."""
    owners: list[int | None] = []
    for fx1, fy1, fx2, fy2 in face_boxes:
        cx, cy = (fx1 + fx2) / 2, (fy1 + fy2) / 2
        best, best_area = None, np.inf
        for i, (x1, y1, x2, y2) in enumerate(person_boxes):
            if x1 <= cx <= x2 and y1 <= cy <= y1 + 0.4 * (y2 - y1):
                area = (x2 - x1) * (y2 - y1)
                if area < best_area:
                    best, best_area = i, area
        owners.append(best)
    return owners


def identity_label(ident: Identity) -> str:
    if ident.is_known_person:
        return f"{ident.name} ({ident.source})"
    return ident.status.value


def crop_boxes(frame: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
    """Crop each xyxy box from a frame, clipped to the image (at least 1 pixel)."""
    h, w = frame.shape[:2]
    crops = []
    for x1, y1, x2, y2 in np.asarray(boxes).round().astype(int):
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
        crops.append(frame[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)])
    return crops


def box_near_box(box: np.ndarray, other: np.ndarray, heights: float) -> bool:
    """Do the boxes overlap once `box` is grown by `heights` of its own height on every side?"""
    m = heights * (box[3] - box[1])
    return not (box[2] + m < other[0] or other[2] < box[0] - m or box[3] + m < other[1] or other[3] < box[1] - m)


def box_near_polygon(box: np.ndarray, polygon: np.ndarray, heights: float) -> bool:
    """Is the box (grown by `heights` of its height) on or touching the polygon (pixels)?
    Approximation, enough for gating: a corner, the centre or the foot point of the grown box lies in
    the polygon, or a polygon corner lies in the grown box."""
    from homeguard.events.geometry import point_in_polygon

    m = heights * (box[3] - box[1])
    x1, y1, x2, y2 = box[0] - m, box[1] - m, box[2] + m, box[3] + m
    pts = [(x1, y1), (x2, y1), (x1, y2), (x2, y2), ((x1 + x2) / 2, (y1 + y2) / 2), ((box[0] + box[2]) / 2, box[3])]
    poly = [tuple(p) for p in polygon]
    if any(point_in_polygon(p, poly) for p in pts):
        return True
    return any(x1 <= px <= x2 and y1 <= py <= y2 for px, py in poly)


def guarded_actions(motion, monitor, video, veto_kinds, camera: str, t: float, frame: np.ndarray,
                    people: list | None, persons: list) -> list | None:
    """The action observations of one frame, with the camera-motion veto applied (vision/camera_motion.py).

    motion: CameraMotion or None (veto off); monitor: ActionMonitor (skeleton rules + GRUs); video: the whole-frame
    video models or None; people: skeletons for this frame, or None when pose was not due (then nothing goes to the
    rules, but the video models are still fed, they sample every frame); persons: tracked person boxes.
    t is the frame's own time, not the wall clock: replayed footage runs at video speed.
    - While the camera is MOVING, nothing is fed to the models and their motion histories are cleared: whatever a
      swinging picture taught them is wrong.
    - For motion_hold_s after that (veto), the models run again on clean frames but the kinds in veto_kinds are held
      back, so nothing fires from a half-filled history or a tracker that is still settling."""
    veto = moving_now = False
    if motion is not None:
        veto, moving_now = motion.update(camera, t, frame)
        if moving_now:
            monitor.reset_camera(camera)
            if video is not None:
                video.reset(camera)
    video_obs = video.update(camera, t, frame, persons) if video is not None and not moving_now else []
    if people is None:
        return None
    actions = [] if moving_now else monitor.update(camera, t, people)
    if video is not None:  # the video model REPLACES the GRU/rule for its kinds (as evaluated)
        actions = [a for a in actions if a.kind not in video.kinds()] + video_obs
    if veto:
        actions = [a for a in actions if a.kind not in veto_kinds]
    return actions


class Pipeline:
    def __init__(self, cfg: PipelineConfig, detector: Detector | None = None, engine: RuleEngine | None = None,
                 with_face: bool | None = None, with_reid: bool | None = None,
                 detector_overrides: dict | None = None, zones_path: Path | None = None,
                 with_actions: bool | None = None, model_overrides: dict | None = None) -> None:
        """with_face / with_reid default to cfg.recognition (opt-in). detector_overrides come from
        the hardware profile (model, imgsz, backend, ...); model_overrides too (pose_model, face_pack,
        face_threshold, reid_weights: see profiles.resolve_models)."""
        mo = model_overrides or {}
        if mo.get("pose_model"):
            cfg = replace(cfg, pose_model=mo["pose_model"])
        self.cfg = cfg
        with_face = cfg.recognition if with_face is None else with_face
        with_reid = cfg.recognition if with_reid is None else with_reid
        track_cfg = load_tracker_config()
        self.track_cfg = track_cfg
        # The tracker's second stage needs low-score boxes, so the detector runs at its low threshold.
        self.detector = detector or Detector(load_detector_config(conf=track_cfg.low_conf_det_threshold,
                                                                  **(detector_overrides or {})))
        self.engine = engine or RuleEngine.from_config()
        self._setup_night(mo.get("detector_night"))
        self.identity = IdentityResolver(load_identity_config())
        self.sink = EventSink(cfg.event_dir, cfg.snapshots)
        # Counting lines come from the same zones file as the rules' geometry.
        self.counter = LineCounter(load_count_lines(zones_path))
        self.last_crossings: list[Crossing] = []   # of the most recently processed frame
        self.crossings: dict[str, list[Crossing]] = {}  # camera -> crossings of its latest frame (batches)
        self.cameras: dict[str, CameraState] = {}
        # (camera, track) -> last good face embeddings: if the person is unknown, these become the
        # "pending" samples the owner may later approve as a guest (Phase 7). Kept in memory only.
        self.face_samples: dict[tuple[str, int], list[np.ndarray]] = {}

        self.face = self.gallery = self.face_threshold = None
        if with_face and cfg.face_cameras:
            from homeguard.vision.face import FaceAnalyzer, load_face_config
            from homeguard.vision.face_gallery import FaceGallery
            face_cfg = load_face_config(pack=mo.get("face_pack"), match_threshold=mo.get("face_threshold"))
            self.face = FaceAnalyzer(face_cfg)
            # On the shared lab PC this file does not exist: every face is "unknown" (privacy rule).
            self.gallery = FaceGallery.load(face_cfg.enrol.gallery_path)
            self.face_threshold = face_cfg.match_threshold
            log.info("face recognition on %s; %d people enrolled", cfg.face_cameras, len(self.gallery))
        # Suspicious activity from pose: a second, small YOLO model (keypoints) + ActionMonitor.
        self.pose = self.actions = None
        weights_dir = self.detector.cfg.weights_dir
        if with_actions if with_actions is not None else cfg.actions is True:
            from homeguard.vision.actions import ActionMonitor
            from homeguard.vision.pose import PoseEstimator
            weights = self.detector.cfg.weights_dir
            backend = self.detector.cfg.backend if cfg.pose_backend == "auto" else cfg.pose_backend
            self.pose = PoseEstimator(weights / cfg.pose_model, self.detector.cfg.device, backend,
                                      cfg.pose_imgsz, half=self.detector.cfg.half, mode=cfg.pose_mode)
            self.pose.warmup()
            self.actions = ActionMonitor(weights / cfg.fight_model, cfg.fight_threshold, fall_weights=weights / cfg.fall_model)
            log.info("actions on: %s, fight model %s, fall %s", cfg.pose_model,
                     "GRU" if self.actions.model is not None else "rule (no trained weights found)",
                     "rule OR GRU" if self.actions.fall_model is not None else "rule only (no trained fall model found)")
        # Accuracy profile: fine-tuned whole-frame video models for fight / fall, when their (never distributed)
        # weight files exist; otherwise the explainable rules and GRUs above stay in charge.
        self.motion = None
        if cfg.motion_veto:
            from homeguard.vision.camera_motion import CameraMotion, MotionConfig
            self.motion = CameraMotion(MotionConfig(min_speed=cfg.motion_min_speed, hold_s=cfg.motion_hold_s))
        self.video = None
        video_files = {k: weights_dir / "actions" / f for k, f in (mo.get("video_actions") or {}).items()}
        if self.actions is not None and video_files:
            present = {k: p for k, p in video_files.items() if p.is_file()}
            for k in sorted(set(video_files) - set(present)):
                log.info("video %s model %s not found: the rule/GRU stays for %s", k, video_files[k].name, k)
            if present:
                from homeguard.vision.video_actions import VideoActionDetector
                try:
                    self.video = VideoActionDetector.from_weights(present)
                except ImportError as e:  # transformers is only in the `train` dependency group
                    log.warning("video action models need `uv sync --group train` (%s); the rule/GRU stays", e)
        # Without recognition nobody is "known": every person is simply a person (no names, no guest
        # buttons), and the identity step is skipped.
        self.recognition = bool(with_face or with_reid)
        self.reid = None
        if with_reid:
            from homeguard.vision.reid import ReidEncoder, load_reid_config
            reid_cfg = load_reid_config(weights=mo.get("reid_weights"))
            if reid_cfg.backend == "auto":  # same runtime and device as the profile chose for the detector
                reid_cfg = replace(reid_cfg, backend=self.detector.cfg.backend, device=self.detector.cfg.device)
            self.reid = ReidEncoder(reid_cfg)

    # -- day / night detector (accuracy profiles, batch 2026-12 night_clock_router) ----------------------

    def _setup_night(self, night_weights: str | None, night_cfg: dict | None = None) -> None:
        """A second detector for night frames, chosen per camera by the CLOCK (configs/night.yaml).

        Only when the profile names a night model whose file exists AND some camera can be night: with the
        default (every camera always_day) nothing is loaded and every frame goes to the day detector, as before."""
        from homeguard.runtime.clock_router import routers_from_config
        self.clock = routers_from_config(night_cfg if night_cfg is not None else load_yaml(CONFIG_DIR / "night.yaml"))
        self.night_detector: Detector | None = None
        self._is_night: dict[str, bool] = {}   # camera -> last routing, to log each switch once
        if not night_weights:
            return
        if not self.clock.can_ever_be_night():
            log.info("night model %s not loaded: every camera is always_day in configs/night.yaml", night_weights)
            return
        # Same settings as the day detector (size, backend, precision), other weights.
        self.night_detector = Detector(replace(self.detector.cfg, model=night_weights))

    def detector_for(self, camera_id: str, now: datetime) -> Detector:
        """The detector that should look at this camera's frame at this moment."""
        if self.night_detector is None:
            return self.detector
        # A naive `now` is this machine's local time (datetime.now()); astimezone() makes that explicit.
        night = self.clock.is_night(camera_id, now.astimezone())
        if self._is_night.get(camera_id) != night:
            log.info("camera %s: %s detector from %s", camera_id, "night" if night else "day", now.isoformat(timespec="seconds"))
            self._is_night[camera_id] = night
        return self.night_detector if night else self.detector

    def detect_many(self, frames: list[tuple[str, np.ndarray, datetime]]) -> tuple[list[sv.Detections], float]:
        """(camera, frame, now) for several cameras -> detections in the same order, total ms.

        Frames that go to the same detector share one batched call (Detector.detect_batch)."""
        out: list = [None] * len(frames)
        total_ms = 0.0
        groups: dict[int, tuple[Detector, list[int]]] = {}
        for i, (cam, _, now) in enumerate(frames):
            det = self.detector_for(cam, now)
            groups.setdefault(id(det), (det, []))[1].append(i)
        for det, idx in groups.values():
            dets, ms = det.detect_batch([frames[i][1] for i in idx])
            total_ms += ms
            for i, d in zip(idx, dets):
                out[i] = d
        return out, total_ms

    def camera(self, camera_id: str, fps: float = 30.0) -> CameraState:
        if camera_id not in self.cameras:
            tracker_cfg = load_tracker_config(frame_rate=fps)
            relinker = None
            if self.cfg.relink in ("position", "reid"):
                from homeguard.vision.relink import TrackRelinker
                use_reid = self.cfg.relink == "reid" and self.reid is not None
                relinker = TrackRelinker(min_similarity=0.75 if use_reid else None,
                                         embed_fn=self.reid.embed_boxes if use_reid else None)
            self.cameras[camera_id] = CameraState(Tracker(tracker_cfg), relinker)
        return self.cameras[camera_id]

    def process(self, camera_id: str, frame: np.ndarray, now: datetime, grab_mono: float | None = None,
                frame_age_s: float | None = 0.0, detections: sv.Detections | None = None,
                detect_ms: float | None = None) -> tuple[list[EventRecord], FrameTiming, sv.Detections]:
        """Run one frame. `now` is the wall-clock time used by the rules (night hours);
        `grab_mono` is time.monotonic() when the frame was grabbed (for latency)."""
        return self.process_batch([FrameInput(camera_id, frame, now, grab_mono, frame_age_s, detections, detect_ms)])[0]

    def process_batch(self, inputs: list[FrameInput]) -> list[tuple[list[EventRecord], FrameTiming, sv.Detections]]:
        """Run the newest frame of several cameras: per-camera steps, then batched ReID and pose, then rules."""
        work = [self._detect_track_face(inp) for inp in inputs]
        self._batched_reid(work)
        poses = self._batched_pose(work)
        return [self._identity_rules_records(w, p) for w, p in zip(work, poses)]

    # -- step 1: per camera ------------------------------------------------------------------------

    def _detect_track_face(self, inp: FrameInput) -> _Work:
        t_start = time.perf_counter()
        timing = FrameTiming()
        cam = self.camera(inp.camera_id)
        cam.frames += 1
        mono = time.monotonic()
        detections = inp.detections
        if detections is None:  # not already detected in a batch with the other cameras
            detections = self.detector_for(inp.camera_id, inp.now).detect(inp.frame)
        t1 = time.perf_counter()
        tracked = cam.tracker.update(detections)
        if cam.relinker is not None:
            tracked = cam.relinker.update(inp.now.timestamp(), tracked, inp.frame)
        t2 = time.perf_counter()
        timing.detect = inp.detect_ms if inp.detect_ms is not None else (t1 - t_start) * 1000
        timing.track = (t2 - t1) * 1000

        names = tracked.data.get("class_name", np.array([""] * len(tracked)))
        is_person = names == "person"
        for tid in tracked.tracker_id:
            cam.last_seen[int(tid)] = mono
        w = _Work(inp, cam, tracked, names, is_person, timing, t_start, mono)
        self._faces(w)
        timing.face = (time.perf_counter() - t2) * 1000
        if self.reid is not None:
            w.reid_pick = [i for i in np.nonzero(is_person)[0] if self._reid_due(w, i)]
        frame_t = inp.now.timestamp()  # the frame's own time: replayed footage scans at video speed too
        if self.actions is not None and frame_t - cam.last_seat_scan >= self.cfg.seat_scan_every_s:
            cam.last_seat_scan = frame_t
            seats, furniture = self.detector.scan_room(inp.frame)
            self.actions.add_seats(inp.camera_id, seats)
            self.actions.add_furniture(inp.camera_id, furniture)
        if self.pose is not None and self.actions.due(inp.camera_id, inp.now.timestamp()):
            w.pose_due = True
            w.pose_pick = self._pose_candidates(w)
        return w

    def _faces(self, w: _Work) -> None:
        """Faces: door cameras only. A good face is given to the person track it sits on."""
        camera_id, tracked = w.inp.camera_id, w.tracked
        person_idx = np.nonzero(w.is_person)[0]
        if self.face is None or camera_id not in self.cfg.face_cameras or not len(person_idx):
            return
        faces, _ = self.face.analyze(w.inp.frame)  # embeds only faces that pass the quality gate
        good = [f for f in faces if f.embedding is not None]
        owners = faces_to_tracks(np.array([f.box for f in good]).reshape(-1, 4), tracked.xyxy[person_idx])
        for f, owner in zip(good, owners):
            if owner is None:
                continue
            tid = int(tracked.tracker_id[person_idx[owner]])
            match = self.gallery.match(f.embedding, self.face_threshold)
            self.identity.observe_face(camera_id, tid, match.name, match.score, w.inp.now)
            samples = self.face_samples.setdefault((camera_id, tid), [])
            samples.append(f.embedding)
            del samples[:-5]

    def _reid_due(self, w: _Work, i: int) -> bool:
        """Should person i get a body embedding this frame?

        Boxes too small to be useful never do. `fixed`: every Nth frame, staggered by track id.
        `adaptive`: a track whose identity is still open (pending: too few crops; ambiguous: two people
        close) is embedded every `reid_new_every_n` frames, so it is decided within a few frames; once
        decided, only every `reid_every_n` frames, which keeps its average fresh at a fraction of the cost.
        Door-camera tracks named by face keep the fast rate: their crops build today's gallery."""
        from homeguard.vision.identity import Status

        box = w.tracked.xyxy[i]
        if box[3] - box[1] < self.cfg.min_reid_height_px:
            return False
        tid = int(w.tracked.tracker_id[i])
        if self.cfg.reid_schedule == "fixed":
            return (w.cam.frames + tid) % self.cfg.reid_every_n == 0
        state = self.identity.tracks.get((w.inp.camera_id, tid))
        status = state.identity.status if state is not None else Status.PENDING
        fast = (status in (Status.PENDING, Status.AMBIGUOUS)
                or (status == Status.KNOWN and w.inp.camera_id in self.cfg.face_cameras))
        every = self.cfg.reid_new_every_n if fast else self.cfg.reid_every_n
        last = w.cam.reid_last.get(tid)
        return last is None or w.cam.frames - last >= every

    def _pose_needs(self, camera_id: str, now: datetime) -> tuple[bool, list[str], bool]:
        """Which people can a skeleton rule (action / vandalism) use on this camera right now?
        Returns (everybody, zone names, near parked vehicles). Derived from the rules themselves:
        - an action rule WITHOUT a zone (the shipped fight / fall / climb / run rules) looks at the
          whole camera, so everybody needs a skeleton: gating them by zone would change which pair the
          fight model sees (measured: a new false review on MOT17-04, docs/metrics.md);
        - an action rule WITH a zone (e.g. crouching at the porch) needs only people at that zone;
        - a vandalism rule needs people near parked vehicles (and at its zone, if it has one);
        - rules switched off at this hour (when: night / day) need nobody."""
        everybody, zones, vehicles = False, [], False
        for rule in self.engine.rules:
            if rule.type not in ("action", "vandalism") or not rule.applies_to(camera_id) \
                    or not self.engine._active(rule, now):
                continue
            if rule.type == "vandalism":
                vehicles = True
            if rule.zone:
                zones.append(rule.zone)
            elif rule.type == "action":
                everybody = True
        return everybody, zones, vehicles

    def _pose_candidates(self, w: _Work) -> list[int]:
        """People whose skeleton a rule could use (see _pose_needs); pose_scope all = everybody."""
        people = list(np.nonzero(w.is_person)[0])
        parked = self._parked_vehicles(w)  # always, so the "still since" clock keeps running
        if self.cfg.pose_scope == "all" or not people:
            return people
        everybody, zone_names, vehicles = self._pose_needs(w.inp.camera_id, w.inp.now)
        if everybody:
            return people
        h, wd = w.inp.frame.shape[:2]
        geo = self.engine.geometry.get(w.inp.camera_id)
        zones = [np.asarray(geo.zones[z], float) * [wd, h] for z in zone_names if geo and z in geo.zones]
        near = parked if vehicles else []
        return [i for i in people
                if any(box_near_polygon(w.tracked.xyxy[i], z, self.cfg.pose_zone_margin) for z in zones)
                or any(box_near_box(w.tracked.xyxy[i], v, self.cfg.near_vehicle) for v in near)]

    def _parked_vehicles(self, w: _Work) -> list[np.ndarray]:
        """Boxes of vehicle tracks that have stayed in place for parked_after_s (the anchor moved less
        than a quarter of the box height). Updated on every pose sample (10 fps), plenty for "still for 5 s"."""
        ts = w.inp.now.timestamp()
        out, seen = [], set()
        for i in range(len(w.tracked)):
            if w.names[i] not in ("bicycle", "motorcycle", "car"):
                continue
            tid = int(w.tracked.tracker_id[i])
            seen.add(tid)
            x1, y1, x2, y2 = w.tracked.xyxy[i]
            x, y = (x1 + x2) / 2, y2
            prev = w.cam.rest.get(tid)
            if prev is None or np.hypot(x - prev[0], y - prev[1]) > 0.25 * max(y2 - y1, 1.0):
                w.cam.rest[tid] = (x, y, ts)  # moved (or new): restart the clock from here
            elif ts - prev[2] >= self.cfg.parked_after_s:
                out.append(w.tracked.xyxy[i])
        for tid in set(w.cam.rest) - seen - set(w.cam.last_seen):
            del w.cam.rest[tid]
        return out

    # -- step 2: batched across cameras ----------------------------------------------------------

    def _batched_reid(self, work: list[_Work]) -> None:
        """All chosen body crops of all cameras through OSNet in one call; time shared by crop count."""
        total = sum(len(w.reid_pick) for w in work)
        if self.reid is None or not total:
            return
        start = time.perf_counter()
        crops = []
        for w in work:
            crops += crop_boxes(w.inp.frame, w.tracked.xyxy[w.reid_pick])
        embeddings = self.reid.embed(crops)
        ms = (time.perf_counter() - start) * 1000
        k = 0
        for w in work:
            for i in w.reid_pick:
                tid = int(w.tracked.tracker_id[i])
                self.identity.observe_body(w.inp.camera_id, tid, embeddings[k], w.inp.now)
                w.cam.reid_last[tid] = w.cam.frames
                k += 1
            w.timing.reid = ms * len(w.reid_pick) / total

    def _batched_pose(self, work: list[_Work]) -> list[list | None]:
        """All chosen people of all cameras through the pose model in one call. Returns, per frame,
        the people (actions.Person) to give the action monitor, or None when it is not due."""
        from homeguard.vision.actions import Person
        from homeguard.vision.pose import PoseRequest

        if self.pose is None:
            return [None] * len(work)
        requests, owners = [], []
        for n, w in enumerate(work):
            for i in w.pose_pick:
                requests.append(PoseRequest(n, w.tracked.xyxy[i]))
                owners.append((n, int(w.tracked.tracker_id[i])))
        results, ms = self.pose.estimate([w.inp.frame for w in work], requests)
        people: list[list | None] = [[] if w.pose_due else None for w in work]
        for (n, tid), r in zip(owners, results):
            if r is not None:
                # The POSE box, not the detector box: the fight model was trained on pose boxes, and
                # skeletons are scaled by box height, so a different box means different features.
                people[n].append(Person(tid, r.box, r.kps))
        for n, w in enumerate(work):
            w.timing.pose = ms * len(w.pose_pick) / len(requests) if requests else 0.0
        return people

    # -- step 3: per camera ---------------------------------------------------------------------

    def _identity_rules_records(self, w: _Work, people: list | None
                                ) -> tuple[list[EventRecord], FrameTiming, sv.Detections]:
        t4 = time.perf_counter()
        inp, cam, tracked, names, timing = w.inp, w.cam, w.tracked, w.names, w.timing
        camera_id, now, frame = inp.camera_id, inp.now, inp.frame
        observations, labels = [], {}
        for i in range(len(tracked)):
            tid = int(tracked.tracker_id[i])
            known, known_by, face_age, label = False, None, None, None
            if w.is_person[i] and self.recognition:
                ident = self.identity.resolve(camera_id, tid, now)
                known, known_by = ident.is_known_person, ident.source if ident.is_known_person else None
                face_age = (now - ident.face_time).total_seconds() if ident.face_time else None
                label = identity_label(ident)
            labels[tid] = (label, tuple(tracked.xyxy[i]))
            observations.append(TrackObs(tid, str(names[i]), tuple(tracked.xyxy[i]), known,
                                         None, known_by, face_age))
        h, wd = frame.shape[:2]
        self.last_crossings = self.counter.update(camera_id, now, wd, h,
                                                  [(o.track_id, o.class_name, o.box) for o in observations])
        self.crossings[camera_id] = self.last_crossings
        events: list[Event] = self.engine.on_tracks(camera_id, now, wd, h, observations)
        if self.actions is not None:
            actions = guarded_actions(self.motion, self.actions, self.video, self.cfg.motion_veto_kinds, camera_id,
                                      now.timestamp(), frame, people,
                                      [o for o in observations if o.class_name == "person"])
            if actions is not None:
                events += self.engine.on_actions(camera_id, now, wd, h, actions, observations)
        check_tamper = w.mono - cam.last_tamper >= self.cfg.tamper_every_s
        if check_tamper:
            cam.last_tamper = w.mono
        events += self.engine.on_camera_health(camera_id, now, inp.frame_age_s, frame if check_tamper else None)
        self._forget_old_tracks(camera_id, cam, w.mono)

        records = []
        for ev in events:
            if ev.edge != Edge.FIRED and not ev.type.startswith("camera_"):
                continue  # "cleared" matters for camera health (back online), not for a zone exit
            label, box = labels.get(ev.track_id, (None, None))
            latency = (time.monotonic() - inp.grab_mono) * 1000 if inp.grab_mono is not None else None
            records.append(self.sink.write(ev, frame if ev.edge == Edge.FIRED else None, box, label, latency))
        timing.events = (time.perf_counter() - t4) * 1000
        # Time this frame spent in its own steps plus its share of the batched ones (not the
        # other cameras' per-camera work, which it only waited for).
        timing.total = timing.detect + timing.track + timing.face + timing.reid + timing.pose + timing.events
        return records, timing, tracked

    def health_only(self, camera_id: str, now: datetime, frame_age_s: float | None) -> list[EventRecord]:
        """No new frame from this camera: still run the offline check."""
        events = self.engine.on_camera_health(camera_id, now, frame_age_s, None)
        return [self.sink.write(ev, None, None, None, None) for ev in events]

    def _forget_old_tracks(self, camera_id: str, cam: CameraState, mono: float) -> None:
        for tid, seen in list(cam.last_seen.items()):
            if mono - seen > self.cfg.forget_track_s:
                self.identity.end_track(camera_id, tid)
                self.face_samples.pop((camera_id, tid), None)
                del cam.last_seen[tid]
