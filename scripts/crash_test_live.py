"""Hard-kill the REAL system several times and measure what comes back.

    uv run python scripts/fake_camera.py --streams mot02=... mot04=... mot09=... cam1=...   # first
    uv run python scripts/crash_test_live.py --rounds 5

Each round starts `python -m homeguard.main` (4 public fake cameras, database, clips, snapshots, outbox with
the dry-run transport), lets it run for a random 15-35 s, then sends SIGKILL: no warning, no clean-up.
After each kill it reads the database file and compares it with the process's log, which is written the
moment an event fires, before the event reaches the background writer. So `lost` counts events that
were still in the in-memory queue. Runs in a private data folder, so the real database is not touched.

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
        proc.wait(60)
        text = log.read_bytes()[offset:].decode("utf-8", "replace")
        fired = text.count(" EVENT [")
        logged += fired
        after = check(root)
        row = {"round": n, "stop": "SIGTERM" if last else "SIGKILL", "up": up, "startup_s": startup_s, "ran_s": round(run_s, 1),
               "events_logged": fired, "events_stored": after["events"] - before["events"],
               "lost": fired - (after["events"] - before["events"]),
               "recovery_note": "recovered after an unclean stop" in text, **after}
        rounds.append(row)
        before = after
        print(json.dumps(row), flush=True)
    result = {"date": datetime.now().isoformat(timespec="seconds"), "profile": args.profile, "rounds": rounds,
              "events_logged": logged, "events_stored": before["events"]}
    out = data_dir() / "logs" / f"crash_test_live_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
