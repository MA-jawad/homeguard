"""Start (or restart) the training queues so that they outlive the terminal, tmux and the Claude session.

    uv run --no-sync python training/start_background.py             # start every queue that is not running
    uv run --no-sync python training/start_background.py --status    # what is running and which files to tail

Why: on 2026-11-11 the lab PC was shut down and the queues died with it. Two different things can kill a job:
- the terminal or tmux session closing: every queue here runs in its OWN session (`start_new_session=True`, which is
  what `setsid` does) with no terminal attached, so a closing terminal cannot send it a hang-up signal;
- the PC being switched off: nothing survives that. Run this command again after the reboot. Every job resumes from
  its last checkpoint (the detector loses at most the epoch it was in), and finished jobs are skipped.
A pid file per queue (<data>/runs/queue/<queue>.pid) stops the same queue from being started twice.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import psutil

from homeguard.config import data_dir

REPO = Path(__file__).resolve().parents[1]
QUEUES = ["queue_detector", "queue_side", "queue_actions", "queue_data", "queue_watch"]  # configs/train/<name>.yaml


def running_pid(queue: str) -> int | None:
    """The pid of this queue's runner if it is alive, else None. A pid file alone is not proof: after a reboot the
    number may belong to some other program, so the command line is checked too."""
    pid_file = data_dir() / "runs" / "queue" / f"{queue}.pid"
    if not pid_file.exists():
        return None
    try:
        proc = psutil.Process(int(pid_file.read_text().strip()))
        cmd = " ".join(proc.cmdline())
    except (psutil.Error, ValueError):
        return None
    return proc.pid if "run_queue.py" in cmd and f"{queue}.yaml" in cmd else None


def start(queue: str) -> int:
    log_path = data_dir() / "logs" / f"run_{queue}.log"  # e.g. run_queue_detector.log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as out:
        proc = subprocess.Popen(
            [sys.executable, str(REPO / "training" / "run_queue.py"), str(REPO / "configs" / "train" / f"{queue}.yaml")],
            cwd=REPO, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
            start_new_session=True)  # own session: survives the terminal, tmux and this script ending
    pid_file = data_dir() / "runs" / "queue" / f"{queue}.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(f"{proc.pid}\n")
    return proc.pid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true", help="only show what is running")
    ap.add_argument("--only", nargs="+", choices=QUEUES, default=QUEUES)
    args = ap.parse_args()
    logs = data_dir() / "logs"
    for queue in args.only:
        pid = running_pid(queue)
        if pid:
            print(f"{queue}: running (pid {pid})")
        elif args.status:
            print(f"{queue}: NOT running")
        else:
            print(f"{queue}: started (pid {start(queue)})")
    print(f"\nQueue logs:        tail -f {logs}/run_queue_*.log")
    print(f"Training progress: tail -f {logs}/progress_*.log     (one plain line every 5 minutes)")
    print(f"Raw job output:    {logs}/job_<job name>.log")
    print("Results per epoch: docs/training_log.md (committed and pushed by the jobs)")


if __name__ == "__main__":
    main()
