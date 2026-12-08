"""Router accuracy of the clock router (configs/eval/batch_2026_12.yaml, night_clock_router, criterion c).

    uv run --no-sync python training/clock_router_eval.py meva                  # day side: every MEVA clip on disk
    uv run --no-sync python training/clock_router_eval.py manifest FILE.csv     # labelled day/night set with times

MEVA (CC BY 4.0) was filmed at the Muscatatuck Urban Training Center, Indiana, in daylight; each file name holds the
local date and start / end time. Every clip is checked once a minute (and at its last second) in `sun` mode with the
site's location: the share of camera-time routed to DAY must be >= 99.5 %.
A manifest (e.g. BDD100K val when it arrives, rows: path, lat, lon, utc_iso, label day|night) gives accuracy on both
sides. The threshold (-6 degrees) is fixed: nothing here is tuned.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from homeguard.config import data_dir
from homeguard.runtime.clock_router import CameraClock, ClockRouter, sun_elevation

MUTC = (39.04, -85.52)          # Muscatatuck Urban Training Center, Indiana (to ~1 km; plenty for a sun angle)
MEVA_TZ = "America/Indiana/Indianapolis"
NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})\.(\d{2}-\d{2}-\d{2})\.(\d{2}-\d{2}-\d{2})\.")


def cmd_meva() -> dict:
    router = ClockRouter({"meva": CameraClock(mode="sun", lat=MUTC[0], lon=MUTC[1], tz=MEVA_TZ)})
    day_s = night_s = 0.0
    night_clips, lowest = [], (90.0, "")
    clips = sorted((data_dir() / "datasets" / "meva").glob("*.avi"))
    for clip in clips:
        m = NAME.match(clip.name)
        start = datetime.strptime(f"{m[1]} {m[2]}", "%Y-%m-%d %H-%M-%S").replace(tzinfo=ZoneInfo(MEVA_TZ))
        end = datetime.strptime(f"{m[1]} {m[3]}", "%Y-%m-%d %H-%M-%S").replace(tzinfo=ZoneInfo(MEVA_TZ))
        t, step = start, timedelta(minutes=1)
        while t <= end:
            seconds = min(step, end - t).total_seconds() or 1.0
            if router.is_night("meva", t):
                night_s += seconds
                night_clips.append(clip.name)
            else:
                day_s += seconds
            lowest = min(lowest, (sun_elevation(*MUTC, t), clip.name))
            t += step
    res = {"date": datetime.now().isoformat(timespec="seconds"), "clips": len(clips),
           "day_share": round(day_s / max(day_s + night_s, 1e-9), 5), "night_clips": sorted(set(night_clips)),
           "lowest_sun_deg": round(lowest[0], 2), "lowest_sun_clip": lowest[1], "criterion": ">= 0.995 day"}
    res["passes"] = res["day_share"] >= 0.995
    return res


def cmd_manifest(path: Path) -> dict:
    """Rows: path, lat, lon, utc_iso, label (day|night). Accuracy per side and overall."""
    right = {"day": [0, 0], "night": [0, 0]}
    with path.open() as f:
        for row in csv.DictReader(f):
            cfg = CameraClock(mode="sun", lat=float(row["lat"]), lon=float(row["lon"]))
            when = datetime.fromisoformat(row["utc_iso"]).replace(tzinfo=timezone.utc)
            said_night = ClockRouter({"x": cfg}).is_night("x", when)
            right[row["label"]][0] += said_night == (row["label"] == "night")
            right[row["label"]][1] += 1
    n_ok, n = sum(v[0] for v in right.values()), sum(v[1] for v in right.values())
    return {"accuracy": round(n_ok / max(n, 1), 4), "per_side": {k: f"{v[0]}/{v[1]}" for k, v in right.items()},
            "criterion": ">= 0.97", "passes": n_ok / max(n, 1) >= 0.97}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["meva", "manifest"])
    ap.add_argument("file", nargs="?", type=Path)
    args = ap.parse_args()
    res = cmd_meva() if args.cmd == "meva" else cmd_manifest(args.file)
    out = data_dir() / "logs" / f"clock_router_{args.cmd}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "night_clips"} | {"night_clips": len(res.get("night_clips", []))}, indent=1))
    print(out)


if __name__ == "__main__":
    main()
