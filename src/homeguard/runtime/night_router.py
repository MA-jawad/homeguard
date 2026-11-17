"""Day / night routing per camera: which detector should look at this camera's frames right now?

Why: a detector fine-tuned on night images is clearly better at night (NightOwls night test 0.418 -> 0.532 mAP) but
much worse by day (-0.21 on COCO). A fixed home camera sees one scene whose brightness changes slowly with the time
of day, so the camera can switch between a day model and a night model, and each model only sees its own kind of frame.

How the router decides (pre-registered 2026-11-17, configs/eval/real_video_splits.yaml, night_routed):
- the reading is the mean grey level of a 64x36 thumbnail of the frame (0 = black, 255 = white); cheap enough for every
  frame, and blind to small details such as a lit window;
- below 89 means "looks like night" (the threshold that best separated day and night images on the validation sets,
  frozen on 2026-11-15); above 94 means "looks like day" (5 grey levels of dead band, so a reading near the line does
  not flip the state back and forth);
- the camera switches only after the reading has stayed on the other side for `hold_s` (10 s): a car's headlights or a
  cloud do not switch it;
- a new camera starts in the state of its first reading.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

NIGHT_BELOW = 89.0
DAY_ABOVE = 94.0
HOLD_S = 10.0


def thumb_grey(frame: np.ndarray) -> float:
    """Mean grey level of a 64x36 thumbnail (BGR or grey input)."""
    grey = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.resize(grey, (64, 36), interpolation=cv2.INTER_AREA).mean())


@dataclass
class _State:
    night: bool
    other_since: float | None = None  # when the reading first crossed to the other side, None if it has not


class DayNightRouter:
    def __init__(self, night_below: float = NIGHT_BELOW, day_above: float = DAY_ABOVE, hold_s: float = HOLD_S) -> None:
        self.night_below, self.day_above, self.hold_s = night_below, day_above, hold_s
        self.cams: dict[str, _State] = {}

    def update_reading(self, camera: str, t: float, grey: float) -> bool:
        """Feed one reading (time in seconds, mean grey); returns True when the camera is in NIGHT mode now."""
        st = self.cams.get(camera)
        if st is None:
            self.cams[camera] = st = _State(night=grey < self.night_below)
            return st.night
        crossed = grey > self.day_above if st.night else grey < self.night_below
        if not crossed:
            st.other_since = None
        elif st.other_since is None:
            st.other_since = t
        elif t - st.other_since >= self.hold_s:
            st.night, st.other_since = not st.night, None
        return st.night

    def update(self, camera: str, t: float, frame: np.ndarray) -> bool:
        return self.update_reading(camera, t, thumb_grey(frame))
