"""Short video clips around events: a few seconds BEFORE the event and a few AFTER.

The "before" part is the useful one (how did the person get there?), and it is only possible
because every camera keeps a small ring buffer of recent frames in memory. Frames are stored at a
reduced rate (10 fps) and width (1280 px) to keep memory small: 10 s x 10 fps x 1280x720x3 bytes
is about 280 MB per camera at most, usually less.

When an event fires, a ClipJob takes the buffered frames, keeps collecting for post_s more, then a
background thread encodes an H.264 MP4 with ffmpeg (from imageio-ffmpeg) so the pipeline never waits
for disk. H.264 MP4 plays in Telegram and every browser.

Surviving a kill: until that encode, a clip exists only in memory, so a hard kill used to lose the
clips of the last 5-10 s. So while an event is recording, its frames (including the buffered "before"
frames) also go to a spool folder as JPEGs, one per frame, from a background thread. The next start
rebuilds unfinished clips from the spool (`recover_clips`). The spool is written only during events and
pruned after a minute: writing every camera to disk all day would wear out an SSD for nothing.
"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from homeguard.storage.atomic import fsync_dir, part_path, publish
from homeguard.storage.config import ClipConfig

log = logging.getLogger(__name__)

SPOOL_DIR = ".spool"


@dataclass
class ClipJob:
    path: Path
    until: float                      # stop collecting at this time (event time + post_s)
    frames: list[tuple[float, np.ndarray]] = field(default_factory=list)  # (time, frame)
    done: threading.Event = field(default_factory=threading.Event)


class FrameSpool:
    """JPEG frames on disk, named by wall-clock milliseconds: <folder>/<camera>/<ms>.jpg."""

    def __init__(self, folder: Path, keep_s: float, quality: int = 80, sync_every_s: float = 1.0) -> None:
        self.folder, self.keep_s, self.quality, self.sync_every_s = folder, keep_s, quality, sync_every_s
        self.dropped = 0
        self.jobs: queue.Queue = queue.Queue(maxsize=256)
        self.next_prune = 0.0
        self.thread = threading.Thread(target=self._run, daemon=True, name="clip-spool")
        self.thread.start()

    def add(self, camera: str, wall: float, frame: np.ndarray) -> None:
        try:
            self.jobs.put_nowait((camera, wall, frame))
        except queue.Full:  # disk too slow: lose a frame of the safety copy, never hold up the cameras
            self.dropped += 1

    def _run(self) -> None:
        unsynced: list[int] = []        # open file descriptors written since the last flush
        folders: set[Path] = set()
        next_sync = 0.0
        while True:
            try:
                camera, wall, frame = self.jobs.get(timeout=self.sync_every_s)
            except queue.Empty:
                camera = None
            try:
                if camera is not None:
                    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                    folder = self.folder / camera
                    if not folder.exists():
                        folder.mkdir(parents=True, exist_ok=True)
                        folders.add(folder.parent)  # the new camera folder's own name
                    if ok:  # a torn last file is harmless: it simply fails to decode and is skipped
                        fd = os.open(folder / f"{int(wall * 1000)}.jpg", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                        os.write(fd, data.tobytes())
                        unsynced.append(fd)
                        folders.add(folder)
                    if wall >= self.next_prune:
                        self.next_prune = wall + 5.0
                        self.prune(wall)
                # Flush about once a second, in one batch: a power cut then loses at most ~1 s of the safety copy.
                # One fsync per frame (40 per second on 4 cameras) would cost far more disk time.
                if time.monotonic() >= next_sync and (unsynced or folders):
                    next_sync = time.monotonic() + self.sync_every_s
                    for fd in unsynced:
                        os.fsync(fd)
                        os.close(fd)
                    unsynced.clear()
                    for f in folders:
                        if f.is_dir():  # wiped on a clean stop: nothing left to make durable
                            fsync_dir(f)
                    folders.clear()
            except Exception:
                log.exception("clip spool write failed")
            finally:
                if camera is not None:
                    self.jobs.task_done()

    def prune(self, wall: float) -> None:
        for path in self.folder.glob("*/*.jpg"):
            if int(path.stem) / 1000 < wall - self.keep_s:
                path.unlink(missing_ok=True)

    def wipe(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)


def spooled_frames(folder: Path, camera: str, start: float, end: float) -> list[tuple[float, np.ndarray]]:
    """Readable spool frames of one camera between two wall-clock times, oldest first."""
    frames = []
    for path in sorted((folder / camera).glob("*.jpg"), key=lambda p: int(p.stem)):
        wall = int(path.stem) / 1000
        if start <= wall <= end and (frame := cv2.imread(str(path))) is not None:
            frames.append((wall, frame))
    return frames


def encode_clip(path: Path, frames: list[tuple[float, np.ndarray]], cfg: ClipConfig) -> None:
    """Frames -> H.264 MP4 at `path`, complete or not at all. Raises if ffmpeg fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = part_path(path)  # an MP4 cut off mid-write cannot be played: only finished clips get the real name
    h, w = frames[0][1].shape[:2]
    # Play back at the rate the frames were really kept, so the clip runs at real speed even
    # when the pipeline delivered fewer frames than cfg.fps.
    span = frames[-1][0] - frames[0][0]
    fps = min(cfg.fps, max(1.0, (len(frames) - 1) / span)) if span > 0 else cfg.fps
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for _, frame in frames:
            if frame.shape[:2] != (h, w):
                frame = cv2.resize(frame, (w, h))
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        proc.stdin.close()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg exit code {proc.returncode}")
    publish(tmp, path)
    log.info("clip saved %s (%d frames, %.1f fps, %.1f s)", path, len(frames), fps, span)


def recover_clips(db, media_dir: Path, cfg: ClipConfig) -> list[tuple[str, Path]]:
    """At start-up, after a kill: rebuild clips of events that have none yet from the spool, then empty it.
    Returns (event id, clip) of what was rebuilt. Clips end where the frames end, at the kill."""
    folder = media_dir / SPOOL_DIR
    if not folder.exists():
        return []
    rebuilt = []
    for row in db.events_missing_clip():
        wall = row.time.timestamp()
        frames = spooled_frames(folder, row.camera_id, wall - cfg.pre_s, wall + cfg.post_s)
        if len(frames) >= 2:
            try:
                encode_clip(Path(row.clip), frames, cfg)
                rebuilt.append((row.id, Path(row.clip)))
            except Exception:
                log.exception("could not rebuild clip of event %s", row.id)
    shutil.rmtree(folder, ignore_errors=True)
    return rebuilt


class ClipRecorder:
    """One per pipeline. push() every frame; start() when an event fires."""

    def __init__(self, cfg: ClipConfig, folder: Path) -> None:
        self.cfg = cfg
        self.folder = folder
        self.buffers: dict[str, deque[tuple[float, np.ndarray]]] = {}
        self.next_due: dict[str, float] = {}
        self.jobs: dict[str, list[ClipJob]] = {}
        self.spool = FrameSpool(folder / SPOOL_DIR, cfg.pre_s + cfg.post_s + 50)
        self.spooled_to: dict[str, float] = {}  # newest frame time already in the spool, per camera
        self.wall_offset = time.time() - time.monotonic()  # t is monotonic; spool files need wall-clock names

    def _small(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if w <= self.cfg.max_width:
            return frame.copy()  # copy: the reader's frame is shared and replaced
        scale = self.cfg.max_width / w
        return cv2.resize(frame, (self.cfg.max_width, int(h * scale) // 2 * 2), interpolation=cv2.INTER_AREA)

    def push(self, camera: str, frame: np.ndarray, t: float) -> None:
        """Offer a frame at time t (seconds). Kept on a 1/fps schedule.

        A schedule ("next one due at") rather than "at least 1/fps since the last kept one": with
        frames arriving every 0.077 s, the latter keeps every second frame (6.5 fps instead of 10)."""
        step = 1.0 / self.cfg.fps
        due = self.next_due.get(camera, -np.inf)
        if t < due:
            return
        # Stay on the schedule; after a gap (or at the start) restart it from now, never in a burst.
        self.next_due[camera] = due + step if due + step > t else t + step
        small = self._small(frame)
        buf = self.buffers.setdefault(camera, deque())
        buf.append((t, small))
        while buf and t - buf[0][0] > self.cfg.pre_s:
            buf.popleft()
        if self.jobs.get(camera):
            self._spool(camera, [(t, small)])
        for job in list(self.jobs.get(camera, [])):
            if t <= job.until:
                job.frames.append((t, small))
            else:
                self.jobs[camera].remove(job)
                threading.Thread(target=self._encode, args=(job,), daemon=True, name="clip-encode").start()

    def start(self, camera: str, event_id: str, t: float, day: str) -> ClipJob:
        """Begin a clip for an event at time t: buffered past frames now, future ones as they arrive."""
        path = self.folder / day / f"{event_id}.mp4"
        job = ClipJob(path, t + self.cfg.post_s, list(self.buffers.get(camera, [])))
        self.jobs.setdefault(camera, []).append(job)
        self._spool(camera, job.frames)  # the "before" frames were only in memory until now
        return job

    def _spool(self, camera: str, frames: list[tuple[float, np.ndarray]]) -> None:
        """Each frame once, even when several events overlap on one camera."""
        done = self.spooled_to.get(camera, -np.inf)
        for t, frame in frames:
            if t > done:
                self.spool.add(camera, t + self.wall_offset, frame)
                done = t
        self.spooled_to[camera] = done

    def flush(self) -> None:
        """Encode unfinished clips now (on shutdown), with whatever frames they have."""
        for jobs in self.jobs.values():
            for job in jobs:
                self._encode(job)
            jobs.clear()
        self.spool.jobs.join()
        self.spool.wipe()  # a clean stop: every clip is finished, nothing to rebuild

    def _encode(self, job: ClipJob) -> None:
        try:
            if job.frames:
                encode_clip(job.path, job.frames, self.cfg)
        except Exception:
            log.exception("clip %s failed", job.path)
        finally:
            job.done.set()
