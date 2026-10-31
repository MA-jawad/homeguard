"""Debounce + cooldown: when does a condition become ONE alert?

Raw conditions flicker: a detection is missed for a frame, a box jitters across a zone edge. A
Trigger turns a stream of True/False into clean edges:

  IDLE --(condition true)--> PENDING --(true for debounce_s)--> FIRED  (returns Edge.FIRED once)
  FIRED --(false for longer than grace_s)--> IDLE                      (returns Edge.CLEARED)
  PENDING --(false for longer than grace_s)--> IDLE                    (nothing was sent)

- debounce_s: how long the condition must hold before we alert (also the loitering time).
- grace_s: short gaps (missed detections, occlusion) do not reset anything.
- cooldown_s: after a FIRED, the same trigger cannot fire again until this much time has passed,
  even if the condition clears and comes back. Stops one cat from sending ten alerts.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Edge(str, Enum):
    NONE = "none"
    FIRED = "fired"
    CLEARED = "cleared"


@dataclass
class Trigger:
    debounce_s: float = 0.0
    cooldown_s: float = 0.0
    grace_s: float = 0.0
    since: float | None = None       # when the condition (last) became true
    last_true: float | None = None
    fired: bool = False
    last_fired: float | None = None

    def update(self, condition: bool, now: float) -> Edge:
        if condition:
            if self.since is None:
                self.since = now
            self.last_true = now
            if (not self.fired and now - self.since >= self.debounce_s
                    and (self.last_fired is None or now - self.last_fired >= self.cooldown_s)):
                self.fired, self.last_fired = True, now
                return Edge.FIRED
            return Edge.NONE
        # Condition false: only reset after the grace period, so short gaps are ignored.
        if self.last_true is not None and now - self.last_true <= self.grace_s:
            return Edge.NONE
        was_fired = self.fired
        self.since, self.last_true, self.fired = None, None, False
        return Edge.CLEARED if was_fired else Edge.NONE
