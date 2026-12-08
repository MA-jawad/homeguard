"""Pause a long GPU job at its next safe point, or let it continue (training/run_queue.py, PAUSE files).

    uv run --no-sync python training/gpu_pause.py pause day_x960_full --wait   # returns once it has stopped
    uv run --no-sync python training/gpu_pause.py resume day_x960_full

Why: one GPU of 16 GB. The day detector (~4 days) and the large video model (11.5 GB) do not fit together, so the
video model's queue pauses the detector after an epoch, trains alone, then resumes it. The pause is a file, so it
survives a reboot: after start_background.py the detector stays paused until the file is removed.
"""

from __future__ import annotations

import argparse
import time

import psutil

from homeguard.config import data_dir


def running(job: str) -> bool:
    """Is a process of this job alive? (its command line names the job's config or the job itself)"""
    for p in psutil.process_iter(["cmdline"]):
        cmd = " ".join(p.info["cmdline"] or [])
        if "run_queue.py" not in cmd and "gpu_pause.py" not in cmd and job in cmd:
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pause", "resume"])
    ap.add_argument("job")
    ap.add_argument("--wait", action="store_true", help="pause: return only when the job has stopped")
    args = ap.parse_args()
    flag = data_dir() / "runs" / "queue" / f"PAUSE_{args.job}"
    if args.cmd == "resume":
        flag.unlink(missing_ok=True)
        print(f"{args.job}: resumes (its queue restarts it within a minute)")
        return
    flag.write_text(time.strftime("%Y-%m-%d %H:%M\n"))
    print(f"{args.job}: pause requested; it stops after its current epoch")
    while args.wait and running(args.job):
        time.sleep(60)
    print(f"{args.job}: not running")


if __name__ == "__main__":
    main()
