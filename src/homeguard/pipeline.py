"""One frame through the whole system: detect -> track -> face (door) -> body ReID -> identity -> rules.

The Pipeline holds the shared models (one detector, one face analyser, one ReID encoder: loaded
once, used by every camera) and the per-camera state (a tracker per camera, because track ids
only make sense within one camera). `process()` takes one frame and returns the new events.
It knows nothing about RTSP or threads, so the same code runs live (main.py) and on recorded
public sequences (scripts/eval_events_mot17.py).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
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
    reid_every_n: int = 5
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
    fight_model: str = "actions/fight_gru_hardneg.pt"
    fight_threshold: float = 0.7


def load_pipeline_config(path: Path | None = None, **overrides: object) -> PipelineConfig:
    data = load_yaml(path or CONFIG_DIR / "pipeline.yaml")
    data.update({k: v for k, v in overrides.items() if v is not None})
    event_dir = data.pop("event_dir", None)
    data["event_dir"] = Path(event_dir).expanduser() if event_dir else default_event_dir()
    data["cameras"] = tuple(data.get("cameras") or ())
    data["face_cameras"] = tuple(data.get("face_cameras") or ())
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
    rules: float = 0.0
    total: float = 0.0


@dataclass
class CameraState:
    tracker: Tracker
    relinker: object | None = None
    frames: int = 0
    last_seen: dict[int, float] = field(default_factory=dict)  # track id -> monotonic time
    last_tamper: float = -np.inf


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


class Pipeline:
    def __init__(self, cfg: PipelineConfig, detector: Detector | None = None, engine: RuleEngine | None = None,
                 with_face: bool | None = None, with_reid: bool | None = None,
                 detector_overrides: dict | None = None, zones_path: Path | None = None,
                 with_actions: bool | None = None) -> None:
        """with_face / with_reid default to cfg.recognition (opt-in). detector_overrides come from
        the hardware profile (model, imgsz, backend, ...)."""
        self.cfg = cfg
        with_face = cfg.recognition if with_face is None else with_face
        with_reid = cfg.recognition if with_reid is None else with_reid
        track_cfg = load_tracker_config()
        self.track_cfg = track_cfg
        # The tracker's second stage needs low-score boxes, so the detector runs at its low threshold.
        self.detector = detector or Detector(load_detector_config(conf=track_cfg.low_conf_det_threshold,
                                                                  **(detector_overrides or {})))
        self.engine = engine or RuleEngine.from_config()
        self.identity = IdentityResolver(load_identity_config())
        self.sink = EventSink(cfg.event_dir, cfg.snapshots)
        # Counting lines come from the same zones file as the rules' geometry.
        self.counter = LineCounter(load_count_lines(zones_path))
        self.last_crossings: list[Crossing] = []
        self.cameras: dict[str, CameraState] = {}
        # (camera, track) -> last good face embeddings: if the person is unknown, these become the
        # "pending" samples the owner may later approve as a guest (Phase 7). Kept in memory only.
        self.face_samples: dict[tuple[str, int], list[np.ndarray]] = {}

        self.face = self.gallery = self.face_threshold = None
        if with_face and cfg.face_cameras:
            from homeguard.vision.face import FaceAnalyzer, load_face_config
            from homeguard.vision.face_gallery import FaceGallery
            face_cfg = load_face_config()
            self.face = FaceAnalyzer(face_cfg)
            # On the shared lab PC this file does not exist: every face is "unknown" (privacy rule).
            self.gallery = FaceGallery.load(face_cfg.enrol.gallery_path)
            self.face_threshold = face_cfg.match_threshold
            log.info("face recognition on %s; %d people enrolled", cfg.face_cameras, len(self.gallery))
        # Suspicious activity from pose: a second, small YOLO model (keypoints) + ActionMonitor.
        self.pose = self.actions = None
        if with_actions if with_actions is not None else cfg.actions is True:
            from ultralytics import YOLO

            from homeguard.vision.actions import ActionMonitor
            weights = self.detector.cfg.weights_dir
            self.pose = YOLO(str(weights / cfg.pose_model))
            self.pose_device = self.detector.cfg.device
            self.actions = ActionMonitor(weights / cfg.fight_model, cfg.fight_threshold)
            log.info("actions on: %s, fight model %s", cfg.pose_model,
                     "GRU" if self.actions.model is not None else "rule (no trained weights found)")
        # Without recognition nobody is "known": every person is simply a person (no names, no guest
        # buttons), and the identity step is skipped.
        self.recognition = bool(with_face or with_reid)
        self.reid = None
        if with_reid:
            from homeguard.vision.reid import ReidEncoder, load_reid_config
            self.reid = ReidEncoder(load_reid_config())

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
        t_start = time.perf_counter()
        timing = FrameTiming()
        cam = self.camera(camera_id)
        cam.frames += 1
        mono = time.monotonic()

        if detections is None:  # not already detected in a batch with the other cameras
            detections = self.detector.detect(frame)
        t1 = time.perf_counter()
        tracked = cam.tracker.update(detections)
        if cam.relinker is not None:
            tracked = cam.relinker.update(now.timestamp(), tracked, frame)
        t2 = time.perf_counter()
        timing.detect = detect_ms if detect_ms is not None else (t1 - t_start) * 1000
        timing.track = (t2 - t1) * 1000

        names = tracked.data.get("class_name", np.array([""] * len(tracked)))
        is_person = names == "person"
        person_idx = np.nonzero(is_person)[0]
        for tid in tracked.tracker_id:
            cam.last_seen[int(tid)] = mono

        # Faces: door cameras only.
        if self.face is not None and camera_id in self.cfg.face_cameras and len(person_idx):
            faces, _ = self.face.analyze(frame)  # embeds only faces that pass the quality gate
            good = [f for f in faces if f.embedding is not None]
            owners = faces_to_tracks(np.array([f.box for f in good]).reshape(-1, 4), tracked.xyxy[person_idx])
            for f, owner in zip(good, owners):
                if owner is None:
                    continue
                tid = int(tracked.tracker_id[person_idx[owner]])
                match = self.gallery.match(f.embedding, self.face_threshold)
                self.identity.observe_face(camera_id, tid, match.name, match.score, now)
                samples = self.face_samples.setdefault((camera_id, tid), [])
                samples.append(f.embedding)
                del samples[:-5]
        t3 = time.perf_counter()

        # Body ReID: each person track every Nth frame, if the box is big enough to be useful.
        if self.reid is not None and len(person_idx):
            pick = [i for i in person_idx
                    if (cam.frames + int(tracked.tracker_id[i])) % self.cfg.reid_every_n == 0
                    and tracked.xyxy[i, 3] - tracked.xyxy[i, 1] >= self.cfg.min_reid_height_px]
            if pick:
                embeddings = self.reid.embed_boxes(frame, tracked.xyxy[pick])
                for i, emb in zip(pick, embeddings):
                    self.identity.observe_body(camera_id, int(tracked.tracker_id[i]), emb, now)
        t4 = time.perf_counter()

        # Identity -> rule inputs.
        observations, labels = [], {}
        for i in range(len(tracked)):
            tid = int(tracked.tracker_id[i])
            known, known_by, face_age, label = False, None, None, None
            if is_person[i] and self.recognition:
                ident = self.identity.resolve(camera_id, tid, now)
                known, known_by = ident.is_known_person, ident.source if ident.is_known_person else None
                face_age = (now - ident.face_time).total_seconds() if ident.face_time else None
                label = identity_label(ident)
            labels[tid] = (label, tuple(tracked.xyxy[i]))
            observations.append(TrackObs(tid, str(names[i]), tuple(tracked.xyxy[i]), known,
                                         None, known_by, face_age))
        h, w = frame.shape[:2]
        self.last_crossings = self.counter.update(camera_id, now, w, h,
                                                  [(o.track_id, o.class_name, o.box) for o in observations])
        events: list[Event] = self.engine.on_tracks(camera_id, now, w, h, observations)
        if self.pose is not None:
            t_pose = time.perf_counter()
            events += self.engine.on_actions(camera_id, now, w, h, self._actions(camera_id, frame, tracked, names, now), observations)
            timing.pose = (time.perf_counter() - t_pose) * 1000
        check_tamper = mono - cam.last_tamper >= self.cfg.tamper_every_s
        if check_tamper:
            cam.last_tamper = mono
        events += self.engine.on_camera_health(camera_id, now, frame_age_s, frame if check_tamper else None)
        self._forget_old_tracks(camera_id, cam, mono)
        t5 = time.perf_counter()
        timing.face, timing.reid, timing.rules = (t3 - t2) * 1000, (t4 - t3) * 1000, (t5 - t4) * 1000

        records = []
        for ev in events:
            if ev.edge != Edge.FIRED and not ev.type.startswith("camera_"):
                continue  # "cleared" matters for camera health (back online), not for a zone exit
            label, box = labels.get(ev.track_id, (None, None))
            latency = (time.monotonic() - grab_mono) * 1000 if grab_mono is not None else None
            records.append(self.sink.write(ev, frame if ev.edge == Edge.FIRED else None, box, label, latency))
        timing.total = (time.perf_counter() - t_start) * 1000
        return records, timing, tracked

    def _actions(self, camera_id: str, frame: np.ndarray, tracked: sv.Detections, names: np.ndarray, now: datetime):
        """Pose on the whole frame, each skeleton given to the person track it overlaps most (IoU >= 0.5)."""
        from homeguard.vision.actions import Person

        r = self.pose.predict(frame, imgsz=640, conf=0.25, device=self.pose_device, verbose=False)[0]
        people = []
        if r.keypoints is not None and len(r.boxes):
            pose_boxes = r.boxes.xyxy.cpu().numpy()
            kps = r.keypoints.data.cpu().numpy()
            for i in np.nonzero(names == "person")[0]:
                ious = sv.box_iou_batch(tracked.xyxy[i:i + 1], pose_boxes)[0]
                j = int(np.argmax(ious)) if len(ious) else -1
                if j >= 0 and ious[j] >= 0.5:
                    # The POSE box, not the detector box: the fight model was trained on pose boxes, and
                    # skeletons are scaled by box height, so a different box means different features.
                    people.append(Person(int(tracked.tracker_id[i]), pose_boxes[j], kps[j]))
        # The frame's own time, not the wall clock: replayed footage then runs at video speed.
        return self.actions.update(camera_id, now.timestamp(), people)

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
