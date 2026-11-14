"""Run long GPU jobs one after another, surviving shutdowns: re-running the same command continues where it stopped.

    uv run --no-sync python training/start_background.py      # starts each queue detached; re-run after a reboot

There is one GPU, so the big trainings must not overlap (two 12 GB jobs do not fit in 16 GB). Each job is a command
that is itself resumable (training/train_detector.py resumes from last.pt). A job that exits 0 gets a done marker
in <data>/runs/queue/; a job that crashes is retried (which resumes it) up to `retries` times, then the queue moves
on and the failure is written to docs/training_log.md. The yaml is re-read before each job, so jobs can be appended
while the queue runs.
A job may say `after: <other job>` to wait for a job of another queue (a second queue shares the GPU when both fit).
"""

from __future__ import annotations

import argparse
import logging
import shlex
import subprocess
import time
from pathlib import Path

import yaml

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
import progress_log

log = logging.getLogger("run_queue")
REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("queue", type=Path)
    args = ap.parse_args()
    marks = data_dir() / "runs" / "queue"
    marks.mkdir(parents=True, exist_ok=True)
    failed: set[str] = set()
    while True:
        jobs = yaml.safe_load(args.queue.read_text())["jobs"]
        todo = [j for j in jobs if not (marks / f"{j['name']}.done").exists() and j["name"] not in failed]
        if not todo:
            log.info("queue empty")
            return
        job = todo[0]
        # `after: <job name>`: wait for that job's done marker (it may run in another queue), checking every minute.
        if job.get("after") and not (marks / f"{job['after']}.done").exists():
            time.sleep(60)
            continue
        log_path = data_dir() / "logs" / f"job_{job['name']}.log"
        for attempt in range(1, job.get("retries", 3) + 2):
            log.info("job %s attempt %d: %s", job["name"], attempt, job["cmd"])
            with log_path.open("a") as out:
                code = subprocess.run(shlex.split(job["cmd"]), cwd=REPO, stdout=out, stderr=subprocess.STDOUT).returncode
            if code == 0:
                (marks / f"{job['name']}.done").write_text(time.strftime("%Y-%m-%d %H:%M\n"))
                break
            log.warning("job %s exited %d", job["name"], code)
            time.sleep(60)
        else:
            failed.add(job["name"])
            progress_log.update(job["name"], "FAILED", notes=f"exit {code}, see {log_path.name}")


if __name__ == "__main__":
    main()
