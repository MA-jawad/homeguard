"""Is the camera itself moving right now? (a pan-tilt camera swinging, a knock, strong shake)

Why: the pose rules and the whole-frame video models read motion IN the picture as motion OF people. When the camera
moves, every pixel moves: skeletons appear to drop, jump or rush, and a whole-frame video model sees "action". On MEVA
(2026-11-14) 4 of the 6 false firings of the video models were a pan-tilt camera swinging. So while the camera moves,
and for a short time after, pose-driven alerts are held back.

How it is measured, per camera, on every processed frame:
1. The frame is shrunk to 160x90 grey (cheap, and small details and noise disappear).
2. PHASE CORRELATION between this picture and the previous one gives the one shift (dx, dy) that best lines the two
   up, plus a "response" between 0 and 1: how sharply ONE shift stands out.
3. speed = shift / time between the two frames, in picture-diagonals per second (so it does not depend on the
   resolution or the frame rate).
4. Does that shift really explain the change EVERYWHERE? A person falling close to the camera in a plain room is the
   only thing with detail that moves, so phase correlation reports the PERSON's shift (found on real fall clips: 4
   of 79 would have been vetoed). So the previous picture is shifted by (dx, dy) and compared with the new one, cell
   by cell on a 4x3 grid. A cell SUPPORTS "the camera moved" when it changed and the shift removes at least half of
   that change. support = supporting cells / all 12 cells.
   Camera moved: nearly every cell with any detail supports. Only a person moved: the person's few cells support,
   the still background does not (it did not change, or shifting made it worse). A blank wall supports nothing, so
   with too little detail in view the answer is "not moving": cameras stand still almost all the time, and holding
   alerts back needs positive evidence.
5. One sample "moves" when speed >= min_speed, response >= min_response and support >= min_support. The camera
   counts as moving after min_frames such samples in a row: one odd frame is not a camera move, a swing or a knock
   lasts longer.
6. The answer stays "moving" for hold_s seconds after the last moving sample: the action models look back 1-2 s and
   the tracker needs a moment to settle on the new view.

Thresholds chosen on DEV footage only (2026-11-15, docs/metrics.md). Samples are taken about 10 times a second
whatever the camera's frame rate.

Cost of the veto, by design: a real fall or fight that happens while the camera is swinging is not reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SMALL = (160, 90)  # same tiny copy as events/tamper.py


@dataclass(frozen=True)
class MotionConfig:
    enabled: bool = True
    min_speed: float = 0.15      # picture-diagonals per second
    min_response: float = 0.10   # phase-correlation peak; below this the shift is not trusted
    min_support: float = 0.50    # share of the picture's 12 cells where the one global shift explains the change
    min_frames: int = 2          # this many moving samples in a row = the camera is moving
    hold_s: float = 3.0          # keep the veto this long after the last moving sample


def small_grey(frame: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(cv2.resize(frame, SMALL, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(grey, (3, 3), 0).astype(np.float32)


_WINDOW = cv2.createHanningWindow(SMALL, cv2.CV_32F)  # fades the borders, which phase correlation needs


GRID = (4, 3)        # columns, rows of the support check
MIN_CHANGE = 1.0     # grey levels: a cell that changed less than this is noise, not evidence


def measure(prev: np.ndarray, cur: np.ndarray, dt: float) -> tuple[float, float, float]:
    """(speed in picture-diagonals per second, response 0..1, support 0..1) between two small grey pictures dt apart.
    support = share of the grid cells whose change is at least half removed when prev is shifted by the measured
    shift: high for a camera move, low when only something in the scene moved."""
    # The window is multiplied in here on copies: given a window, cv2.phaseCorrelate multiplies ITS INPUTS IN PLACE
    # (OpenCV 4.x), which silently damaged the stored previous picture in the first version of this file.
    (dx, dy), response = cv2.phaseCorrelate(prev * _WINDOW, cur * _WINDOW)
    h, w = prev.shape
    speed = float(np.hypot(dx, dy)) / float(np.hypot(w, h)) / max(dt, 1e-3)
    mx, my = int(abs(dx)) + 2, int(abs(dy)) + 2          # the border has no counterpart after the shift: leave it out
    if 2 * mx > w - 4 * GRID[0] or 2 * my > h - 4 * GRID[1]:
        return speed, float(response), 0.0               # shift too large to check: not trusted
    shifted = cv2.warpAffine(prev, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    still = np.abs(cur - prev)[my:h - my, mx:w - mx]     # change if nothing is done
    after = np.abs(cur - shifted)[my:h - my, mx:w - mx]  # change left after undoing the shift
    supporting = 0
    for rows_still, rows_after in zip(np.array_split(still, GRID[1], axis=0), np.array_split(after, GRID[1], axis=0)):
        for cell_still, cell_after in zip(np.array_split(rows_still, GRID[0], axis=1),
                                          np.array_split(rows_after, GRID[0], axis=1)):
            change = float(cell_still.mean())
            supporting += change >= MIN_CHANGE and float(cell_after.mean()) <= 0.5 * change
    return speed, float(response), supporting / (GRID[0] * GRID[1])


def sample_moves(speed: float, response: float, support: float, cfg: MotionConfig) -> bool:
    return speed >= cfg.min_speed and response >= cfg.min_response and support >= cfg.min_support


@dataclass
class _State:
    t: float                 # time of the picture below
    picture: np.ndarray
    streak: int = 0          # moving samples in a row
    last_moving: float = -np.inf


class CameraMotion:
    """Per camera: the previous small picture, the current streak of moving samples, when it last moved."""

    MIN_DT = 0.09  # compare pictures at least this far apart (about 10 per second): tiny gaps amplify noise

    def __init__(self, cfg: MotionConfig = MotionConfig()) -> None:
        self.cfg = cfg
        self.cams: dict[str, _State] = {}

    def update(self, camera: str, t: float, frame: np.ndarray) -> tuple[bool, bool]:
        """Feed every processed frame. Returns (veto, moving_now):
        veto = hold the pose-driven alerts back (moving, or within hold_s of the last move);
        moving_now = the camera is moving at this very sample (the caller clears its motion histories)."""
        if not self.cfg.enabled:
            return False, False
        st = self.cams.get(camera)
        if st is None or t - st.t > 2.0 or t < st.t:  # first frame, or a gap (reconnect) that says nothing
            self.cams[camera] = _State(t, small_grey(frame), last_moving=-np.inf if st is None else st.last_moving)
            st = self.cams[camera]
            return t - st.last_moving <= self.cfg.hold_s, False
        moving_now = False
        if t - st.t >= self.MIN_DT:
            cur = small_grey(frame)
            st.streak = st.streak + 1 if sample_moves(*measure(st.picture, cur, t - st.t), self.cfg) else 0
            st.t, st.picture = t, cur
            if st.streak >= self.cfg.min_frames:
                st.last_moving, moving_now = t, True
        return t - st.last_moving <= self.cfg.hold_s, moving_now


def veto_times(samples: list[tuple[float, float, float, float]], cfg: MotionConfig = MotionConfig()) -> list[float]:
    """Offline twin of CameraMotion.update for a scan (scripts/camera_motion_scan.py): the times at which the camera
    counts as moving, from (time, speed, response, support) samples. Used to check alarms and clips against the veto."""
    out, streak = [], 0
    for t, speed, response, support in samples:
        streak = streak + 1 if sample_moves(speed, response, support, cfg) else 0
        if streak >= cfg.min_frames:
            out.append(t)
    return out
