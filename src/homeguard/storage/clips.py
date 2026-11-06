"""Short video clips around events: a few seconds BEFORE the event and a few AFTER.

The "before" part is the useful one (how did the person get there?), and it is only possible
because every camera keeps a small ring buffer of recent frames in memory. Frames are stored at a
reduced rate (10 fps) and width (1280 px) to keep memory small: 10 s x 10 fps x 1280x720x3 bytes
is about 280 MB per camera at most, usually less.

When an event fires, a ClipJob takes the buffered frames, keeps collecting for post_s more, then a
background thread encodes an H.264 MP4 with ffmpeg (from imageio-ffmpeg) so the pipeline never waits
for disk. H.264 MP4 plays in Telegram and every browser.
"""

from __future__ import annotations

import logging
import subprocess
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from homeguard.storage.atomic import part_path, publish
from homeguard.storage.config import ClipConfig

log = logging.getLogger(__name__)


@dataclass
class ClipJob:
    path: Path
    until: float                      # stop collecting at this time (event time + post_s)
    frames: list[tuple[float, np.ndarray]] = field(default_factory=list)  # (time, frame)
    done: threading.Event = field(default_factory=threading.Event)


class ClipRecorder:
    """One per pipeline. push() every frame; start() when an event fires."""

    def __init__(self, cfg: ClipConfig, folder: Path) -> None:
        self.cfg = cfg
        self.folder = folder
        self.buffers: dict[str, deque[tuple[float, np.ndarray]]] = {}
        self.next_due: dict[str, float] = {}
        self.jobs: dict[str, list[ClipJob]] = {}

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
        return job

    def flush(self) -> None:
        """Encode unfinished clips now (on shutdown), with whatever frames they have."""
        for jobs in self.jobs.values():
            for job in jobs:
                self._encode(job)
            jobs.clear()

    def _encode(self, job: ClipJob) -> None:
        try:
            if not job.frames:
                return
            job.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = part_path(job.path)  # an MP4 cut off mid-write cannot be played: only finished clips get the real name
            h, w = job.frames[0][1].shape[:2]
            # Play back at the rate the frames were really kept, so the clip runs at real speed even
            # when the pipeline delivered fewer frames than cfg.fps.
            span = job.frames[-1][0] - job.frames[0][0]
            fps = min(self.cfg.fps, max(1.0, (len(job.frames) - 1) / span)) if span > 0 else self.cfg.fps
            cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(tmp)]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
                for _, frame in job.frames:
                    if frame.shape[:2] != (h, w):
                        frame = cv2.resize(frame, (w, h))
                    proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                proc.stdin.close()
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg exit code {proc.returncode}")
            publish(tmp, job.path)
            log.info("clip saved %s (%d frames, %.1f fps, %.1f s)", job.path, len(job.frames), fps, span)
        except Exception:
            log.exception("clip %s failed", job.path)
        finally:
            job.done.set()
