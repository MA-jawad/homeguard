"""Hard-kill the REAL system several times and measure what comes back.

    uv run python scripts/fake_camera.py --streams mot02=... mot04=... mot09=... cam1=...   # first
    uv run python scripts/crash_test_live.py --rounds 5

Each round starts `python -m homeguard.main` (4 public fake cameras, database, clips, snapshots, outbox with
the dry-run transport), lets it run for a random 15-35 s, then sends SIGKILL: no warning, no clean-up.
After each kill it reads the database file and compares it with the process's log, which is written the
moment an event fires, before the event reaches the background writer. So `lost` counts events that
were still in the in-memory queue. At the end it counts events with a playable clip, after the restarts
rebuilt what they could from the spool. Runs in a private data folder, so the real database is not touched.

SIGKILL tests a process death, not a power cut: the operating system still writes out what the
process had handed over. Power-loss safety rests on SQLite's journal + fsync, which this cannot show.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from homeguard.config import REPO_ROOT, data_dir


def wait_for_text(log: Path, offset: int, text: str, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if log.exists():
            with log.open("rb") as f:
                f.seek(offset)
                if text.encode() in f.read():
                    return True
        time.sleep(0.2)
    return False


def check(root: Path) -> dict:
    """Read-only look at what is on disk right now (a copy of the database, so nothing is repaired early)."""
    tmp = root / "check"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    for f in (root / "db").glob("homeguard.sqlite*"):
        shutil.copy2(f, tmp)
    c = sqlite3.connect(tmp / "homeguard.sqlite")
    out = {"integrity": c.execute("pragma integrity_check").fetchone()[0],
           "events": c.execute("select count(*) from events").fetchone()[0],
           "outbox_pending": c.execute("select count(*) from outbox where status='pending'").fetchone()[0]}
    clips = [r[0] for r in c.execute("select clip from events where clip is not null")]
    c.close()
    media = root / "events"
    out["partial_files"] = len(list(media.rglob("*.part.*")))
    out["rows_naming_missing_clip"] = sum(not Path(p).is_file() for p in clips)
    existing = [p for p in clips if Path(p).is_file()]
    unplayable = 0
    for p in existing:
        cap = cv2.VideoCapture(p)
        unplayable += not cap.read()[0]
        cap.release()
    out["clips_on_disk"], out["clips_unplayable"] = len(existing), unplayable
    return out


def clips_kept(root: Path) -> dict:
    """After the final restart: how many events ended up with a playable clip, and how long they are."""
    c = sqlite3.connect(root / "db" / "homeguard.sqlite")
    total = c.execute("select count(*) from events where edge='fired'").fetchone()[0]
    paths = [r[0] for r in c.execute("select clip from events where clip is not null and edge='fired'")]
    c.close()
    durations = []
    for p in paths:
        cap = cv2.VideoCapture(p)
        if cap.read()[0]:
            durations.append(cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 10))
        cap.release()
    return {"events": total, "with_playable_clip": len(durations),
            "clip_seconds_min": round(min(durations), 1) if durations else None,
            "clip_seconds_median": round(sorted(durations)[len(durations) // 2], 1) if durations else None}


def newest_spool_gap(root: Path, killed_at: float) -> float | None:
    """Seconds between the kill and the newest frame safe on disk (None: nothing was recording)."""
    names = [int(p.stem) for p in (root / "events" / ".spool").glob("*/*.jpg")]
    return round(killed_at - max(names) / 1000, 2) if names else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--profile", default="nvidia_tensorrt")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    root = data_dir() / "tmp" / "crash_live"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    (root / "weights").symlink_to(data_dir() / "weights")
    env = dict(os.environ, HG_DATA_DIR=str(root))
    log = root / "logs" / "homeguard_main.log"
    cmd = [sys.executable, "-m", "homeguard.main", "--cameras", "mot02", "mot04", "mot09", "replay", "--profile", args.profile,
           "--bot-dry-run", "--dashboard-port", "0", "--rules", str(REPO_ROOT / "configs/eval/bench_rules.yaml"),
           "--zones", str(REPO_ROOT / "configs/eval/mot17_zones.yaml")]
    rounds, logged, before = [], 0, {"events": 0}
    for n in range(args.rounds + 1):
        last = n == args.rounds  # the last start is stopped cleanly, to see the queue drain
        offset = log.stat().st_size if log.exists() else 0
        start = time.monotonic()
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        up = wait_for_text(log, offset, "running [", 180)
        startup_s = round(time.monotonic() - start, 1)
        run_s = 10.0 if last else rng.uniform(15, 35)
        time.sleep(run_s)
        if last:
            proc.send_signal(signal.SIGTERM)
        else:
            proc.kill()
        killed_at = time.time()
        proc.wait(60)
        gap = None if last else newest_spool_gap(root, killed_at)
        text = log.read_bytes()[offset:].decode("utf-8", "replace")
        fired = text.count(" EVENT [")
        logged += fired
        after = check(root)
        row = {"round": n, "stop": "SIGTERM" if last else "SIGKILL", "up": up, "startup_s": startup_s, "ran_s": round(run_s, 1),
               "events_logged": fired, "events_stored": after["events"] - before["events"],
               "lost": fired - (after["events"] - before["events"]), "kill_to_last_spooled_frame_s": gap,
               "recovery_note": "recovered after an unclean stop" in text, **after}
        rounds.append(row)
        before = after
        print(json.dumps(row), flush=True)
    result = {"date": datetime.now().isoformat(timespec="seconds"), "profile": args.profile, "rounds": rounds,
              "events_logged": logged, "events_stored": before["events"], "clips": clips_kept(root)}
    print(json.dumps(result["clips"]))
    out = data_dir() / "logs" / f"crash_test_live_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
