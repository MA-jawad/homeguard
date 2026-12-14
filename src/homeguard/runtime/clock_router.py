"""Day / night routing by the CLOCK, per camera (batch 2026-12, configs/eval/batch_2026_12.yaml night_clock_router).

Why not image brightness alone: on 2026-11-17 the brightness router sent 21.6 % of daytime MEVA camera time to the
night model; dim indoor cameras looked like night all day (docs/decisions.md). Night is a fact about the sun, not about
the picture, so this router asks where the sun is for the camera's place and time.

Per camera, one of four modes (configs/night.yaml):
- sun:          night while the sun is more than 6 degrees below the horizon (the end of civil twilight) at the camera's
                latitude / longitude. Needs the location, nothing else.
- schedule:     night between two local times (e.g. 18:30-06:00), for cameras without a location.
- always_day:   never routed to night (an indoor camera that is lit at night, or a camera you do not want switched).
- always_night: always the night model (e.g. a camera that only ever records in IR).
Brightness may CONFIRM, never decide (mode sun, `confirm_brightness: true`): only inside the twilight band (sun
between -6 and +3 degrees) does the picture count: a dark picture switches to night early, a bright one stays day.
Outside the band the clock alone decides, so a dim corridor at noon is never "night" and a lit yard at midnight is.

The sun position is the NOAA solar-position approximation (accurate to a fraction of a degree, plenty for a
-6 degree threshold), written out here so no extra package is needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo

from homeguard.runtime.night_router import DayNightRouter

NIGHT_BELOW_DEG = -6.0     # civil twilight ends
BAND_TOP_DEG = 3.0         # top of the band in which brightness may confirm


def sun_elevation(lat: float, lon: float, when: datetime) -> float:
    """Sun elevation in degrees above the horizon (negative = below) at this place and moment (aware datetime)."""
    t = when.astimezone(timezone.utc)
    # Fractional year (radians), NOAA "General Solar Position Calculations".
    day = t.timetuple().tm_yday
    hour = t.hour + t.minute / 60 + t.second / 3600
    days_in_year = 366 if (t.year % 4 == 0 and (t.year % 100 != 0 or t.year % 400 == 0)) else 365
    g = 2 * math.pi / days_in_year * (day - 1 + (hour - 12) / 24)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                       - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))          # minutes
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))  # radians
    true_solar_minutes = hour * 60 + eqtime + 4 * lon
    hour_angle = math.radians(true_solar_minutes / 4 - 180)
    phi = math.radians(lat)
    cos_zenith = math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(hour_angle)
    return 90.0 - math.degrees(math.acos(max(-1.0, min(1.0, cos_zenith))))


def _hhmm(text: str) -> time:
    h, m = map(int, str(text).split(":"))
    return time(h, m)


@dataclass
class CameraClock:
    mode: str = "sun"                      # sun | schedule | always_day | always_night
    lat: float | None = None
    lon: float | None = None
    tz: str = "UTC"                        # IANA zone of the camera, for schedules and naive times
    night_start: str = "18:30"             # schedule mode, local time; may wrap past midnight
    night_end: str = "06:00"
    confirm_brightness: bool = False       # sun mode only: brightness may confirm inside the twilight band

    def __post_init__(self) -> None:
        if self.mode not in ("sun", "schedule", "always_day", "always_night"):
            raise ValueError(f"unknown night mode {self.mode!r}")
        if self.mode == "sun" and (self.lat is None or self.lon is None):
            raise ValueError("mode sun needs the camera's lat and lon (or use mode schedule)")


class ClockRouter:
    """Per camera: is it night now? Call `is_night(camera, when, frame_grey)` once per frame or every few seconds."""

    def __init__(self, cameras: dict[str, CameraClock], default: CameraClock | None = None) -> None:
        self.cameras = cameras
        self.default = default or CameraClock(mode="always_day")
        self._brightness = DayNightRouter()      # its hysteresis, used only inside the twilight band

    def config(self, camera: str) -> CameraClock:
        return self.cameras.get(camera, self.default)

    def can_ever_be_night(self) -> bool:
        """False when every camera (and the default) is always_day: then the night model need not even be loaded."""
        return any(c.mode != "always_day" for c in [self.default, *self.cameras.values()])

    def is_night(self, camera: str, when: datetime, frame_grey: float | None = None) -> bool:
        cfg = self.config(camera)
        if when.tzinfo is None:                  # naive times are the camera's local time
            when = when.replace(tzinfo=ZoneInfo(cfg.tz))
        if cfg.mode == "always_day":
            return False
        if cfg.mode == "always_night":
            return True
        if cfg.mode == "schedule":
            now, start, end = when.astimezone(ZoneInfo(cfg.tz)).time(), _hhmm(cfg.night_start), _hhmm(cfg.night_end)
            return (start <= now or now < end) if start > end else (start <= now < end)
        elev = sun_elevation(cfg.lat, cfg.lon, when)
        looks_night = None
        if cfg.confirm_brightness and frame_grey is not None:  # keep the brightness state current every call
            looks_night = self._brightness.update_reading(camera, when.timestamp(), frame_grey)
        if elev < NIGHT_BELOW_DEG:
            return True                          # the sun is well down: night, whatever the picture
        if elev > BAND_TOP_DEG or looks_night is None:
            return False                         # daytime, or no confirmation asked for: day
        return looks_night                       # twilight band: a dark picture switches early, a bright one stays day


def routers_from_config(cfg: dict) -> ClockRouter:
    """configs/night.yaml -> ClockRouter. `default` applies to cameras not listed."""
    cams = {name: CameraClock(**(c or {})) for name, c in (cfg.get("cameras") or {}).items()}
    default = CameraClock(**cfg["default"]) if cfg.get("default") else None
    return ClockRouter(cams, default)
