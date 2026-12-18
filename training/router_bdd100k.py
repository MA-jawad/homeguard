"""The clock router's night side on BDD100K val (batch 2026-12, rule (c); configs/eval/batch_2026_12.yaml,
night_clock_router.bdd100k_router_test). Run once; reported either way; nothing is tuned on it.

    uv run --no-sync python training/router_bdd100k.py            # waits until both zips are taken in, then runs
    uv run --no-sync python training/router_bdd100k.py --no-wait

For every BDD100K val image: the label file gives the annotators' time of day (daytime / night; dawn/dusk and
undefined are left out) and the frame's offset into its video (10 s); the video's info file gives the start time (UTC)
and GPS fixes. The router is asked, as shipped (mode sun, no brightness confirmation): "is it night at this place and
moment?" Accuracy = how often its answer matches the label. Images without a usable time or GPS fix are left out and
counted, as pre-registered.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
from homeguard.runtime.clock_router import NIGHT_BELOW_DEG, CameraClock, ClockRouter, sun_elevation

log = logging.getLogger("router_bdd100k")
MANIFEST = data_dir() / "datasets" / "incoming" / "manifest.json"
NEEDED = ("bdd100k_info.zip", "bdd100k_labels.zip")
MAX_FIX_GAP_MS = 60_000      # a GPS fix more than 60 s from the frame is not "this place"
PASS = 0.97
OUT = data_dir() / "runs" / "train" / "night_llvip" / "router_bdd100k.json"


def val_folders() -> dict[str, Path] | None:
    """Where the watcher put each zip's 100k/val folder, once both were taken in whole; None until then."""
    if not MANIFEST.exists():
        return None
    man = json.loads(MANIFEST.read_text())
    if not all(man.get(n, {}).get("complete") for n in NEEDED):
        return None
    return {n: Path(man[n]["unpacked_to"]) / "100k" / "val" for n in NEEDED}


def capture(info: dict, offset_ms: int) -> tuple[datetime, float, float] | str:
    """(UTC time, lat, lon) of the frame, or the reason it is left out."""
    start = info.get("startTime")
    if not isinstance(start, (int, float)) or start <= 0:
        return "no start time"
    t_ms = start + offset_ms
    fixes = [f for f in (info.get("locations") or info.get("gps") or [])
             if f.get("timestamp") and f.get("latitude") is not None and f.get("longitude") is not None
             and not (f["latitude"] == 0 and f["longitude"] == 0)]
    if not fixes:
        return "no GPS fix"
    fix = min(fixes, key=lambda f: abs(f["timestamp"] - t_ms))
    if abs(fix["timestamp"] - t_ms) > MAX_FIX_GAP_MS:
        return "no GPS fix within 60 s"
    return datetime.fromtimestamp(t_ms / 1000, tz=timezone.utc), float(fix["latitude"]), float(fix["longitude"])


def evaluate(labels_dir: Path, info_dir: Path) -> dict:
    left_out: Counter = Counter()
    confusion: Counter = Counter()          # (label, routed) -> images
    misses = []
    for i, label_file in enumerate(sorted(labels_dir.glob("*.json"))):
        label = json.loads(label_file.read_text())
        tod = (label.get("attributes") or {}).get("timeofday")
        if tod not in ("daytime", "night"):
            left_out[f"timeofday {tod}"] += 1
            continue
        info_file = info_dir / label_file.name
        if not info_file.exists():
            left_out["no info file"] += 1
            continue
        frames = label.get("frames") or [{}]
        where = capture(json.loads(info_file.read_text()), int(frames[0].get("timestamp", 10_000)))
        if isinstance(where, str):
            left_out[where] += 1
            continue
        when, lat, lon = where
        # One router per image: every image is its own camera, at its own place (mode sun, as shipped).
        router = ClockRouter({"cam": CameraClock(mode="sun", lat=lat, lon=lon)})
        routed = "night" if router.is_night("cam", when) else "daytime"
        confusion[(tod, routed)] += 1
        if routed != tod:
            misses.append({"image": label_file.stem, "label": tod, "routed": routed, "utc": when.isoformat(),
                           "lat": round(lat, 4), "lon": round(lon, 4),
                           "sun_deg": round(sun_elevation(lat, lon, when), 2)})
        if i % 2000 == 0:
            log.info("%d label files read", i)
    kept = sum(confusion.values())
    correct = confusion[("daytime", "daytime")] + confusion[("night", "night")]
    day_n = confusion[("daytime", "daytime")] + confusion[("daytime", "night")]
    night_n = confusion[("night", "night")] + confusion[("night", "daytime")]
    acc = correct / kept if kept else 0.0
    # Information only (not part of the rule): how far from the -6 degree line the misses are.
    near = sum(1 for m in misses if abs(m["sun_deg"] - NIGHT_BELOW_DEG) <= 6)
    return {"kept": kept, "correct": correct, "accuracy": round(acc, 4), "rule": f">= {PASS:.0%}",
            "passes": acc >= PASS,
            "daytime": {"images": day_n, "routed_day": confusion[("daytime", "daytime")],
                        "rate": round(confusion[("daytime", "daytime")] / day_n, 4) if day_n else None},
            "night": {"images": night_n, "routed_night": confusion[("night", "night")],
                      "rate": round(confusion[("night", "night")] / night_n, 4) if night_n else None},
            "left_out": dict(left_out), "misses_within_6deg_of_the_line": near, "misses": misses}


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-wait", action="store_true")
    args = ap.parse_args()
    folders = val_folders()
    while folders is None:
        if args.no_wait:
            raise SystemExit(f"{' and '.join(NEEDED)} not both taken in whole yet ({MANIFEST})")
        log.info("waiting for %s in %s", " + ".join(NEEDED), MANIFEST)
        time.sleep(300)
        folders = val_folders()
    result = evaluate(folders["bdd100k_labels.zip"], folders["bdd100k_info.zip"])
    result |= {"date": datetime.now().isoformat(timespec="seconds"), "labels": str(folders["bdd100k_labels.zip"]),
               "info": str(folders["bdd100k_info.zip"]),
               "router": "CameraClock(mode='sun', lat, lon), confirm_brightness off: night = sun below -6 degrees"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))
    log.info("router on BDD100K val: %d/%d = %.2f %% (rule >= 97 %%: %s); daytime %s, night %s; left out %s -> %s",
             result["correct"], result["kept"], 100 * result["accuracy"], "PASS" if result["passes"] else "FAIL",
             result["daytime"], result["night"], result["left_out"], OUT)


if __name__ == "__main__":
    main()
