"""Start (or restart) the training queues so that they outlive the terminal, tmux, VNC, Claude Code and a log-out.

    uv run --no-sync python training/start_background.py             # start every queue that is not running
    uv run --no-sync python training/start_background.py --status    # what is running and which files to tail
    uv run --no-sync python training/start_background.py --stop queue_actions   # stop one queue (and its job)
    uv run --no-sync python training/check_detached.py               # prove a runner survives its parent's death

Why: twice the queues died with something they were started from.
- 2026-11-11: the PC was shut down. Nothing survives that: run this command again after a reboot. Every job resumes
  from its last checkpoint (the detector loses at most the epoch it was in) and finished jobs are skipped.
- 2026-12-09 05:47: systemd-oomd (memory pressure) killed the TERMINAL's control group, vte-spawn-....scope, and with
  it every process started from that terminal: the queues too, although each ran in its own session (setsid) and no
  hang-up signal was involved. A new session does not leave the control group; a new systemd unit does.
So on Linux with systemd, each queue runs as its own transient `systemd --user` service (systemd-run), named
homeguard-<queue>: its own control group (a memory kill of the terminal, the browser or another queue does not touch
it), no terminal, output appended to <data>/logs/run_<queue>.log, restarted by systemd 60 s after any crash (the
runner skips finished jobs and the jobs resume from their checkpoints). The user manager runs while "linger" is on
(`loginctl show-user $USER -p Linger` says yes on the lab PC), so the services keep going after a log-out.
- 2026-12-09 22:12: systemd-oomd killed homeguard-queue_detector (3.5 h of epoch 6 lost). The pressure came from the
  video scorer in queue_actions (12 decoders filling the page cache, 37 GB), but oomd kills the unit whose memory is
  being reclaimed fastest, and that was the detector's cached images. Two fixes: the detector's unit is marked
  ManagedOOMPreference=avoid (oomd picks another unit first; only this multi-day queue, so a memory hog of ours is
  still the next pick, not the owner's other programs), and video decoding drops its own page cache
  (video_actions.frames_of).
Without systemd (Windows, macOS, containers) the old way is used: a new session (setsid) and a pid file.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import psutil

from homeguard.config import data_dir

REPO = Path(__file__).resolve().parents[1]
QUEUES = ["queue_detector", "queue_side", "queue_actions", "queue_data", "queue_watch"]  # configs/train/<name>.yaml
OOMD_AVOID = {"queue_detector"}  # multi-day queue: systemd-oomd kills another unit first (see the docstring)
LOW_IO = {"queue_watch"}  # unpacks archives of many GB on the disk the detector reads its images from: its reads wait


def unit_name(queue: str) -> str:
    return f"homeguard-{queue}"


def have_systemd_user() -> bool:
    if sys.platform != "linux" or shutil.which("systemd-run") is None:
        return False
    state = subprocess.run(["systemctl", "--user", "is-system-running"], capture_output=True, text=True).stdout.strip()
    return state in ("running", "degraded")  # degraded = some unrelated unit failed; the manager itself works


def unit_state(queue: str) -> str:
    """'active', 'activating' (waiting to restart), 'failed', 'inactive', ..."""
    return subprocess.run(["systemctl", "--user", "is-active", unit_name(queue)],
                          capture_output=True, text=True).stdout.strip()


def unit_pid(queue: str) -> int | None:
    out = subprocess.run(["systemctl", "--user", "show", "-p", "MainPID", "--value", unit_name(queue)],
                         capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() and int(out) > 0 else None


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


def runner_cmd(queue_file: Path) -> list[str]:
    return [sys.executable, str(REPO / "training" / "run_queue.py"), str(queue_file)]


def start(queue: str, queue_file: Path | None = None) -> int | None:
    """Start the runner of one queue, detached from whatever started it. Returns its pid (None if not known yet)."""
    queue_file = queue_file or REPO / "configs" / "train" / f"{queue}.yaml"
    log_path = data_dir() / "logs" / f"run_{queue}.log"  # e.g. run_queue_detector.log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pid_file = data_dir() / "runs" / "queue" / f"{queue}.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    if have_systemd_user():
        unit = unit_name(queue)
        subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True)  # forget an old failure
        env = {k: os.environ[k] for k in ("PATH", "HOME", "HG_DATA_DIR", "LANG") if k in os.environ}
        subprocess.run(
            ["systemd-run", "--user", f"--unit={unit}", "--collect", "--quiet",
             f"--description=HomeGuard training {queue}",
             "-p", f"WorkingDirectory={REPO}",
             "-p", f"StandardOutput=append:{log_path}", "-p", f"StandardError=append:{log_path}",
             "-p", "Restart=on-failure", "-p", "RestartSec=60",
             "-p", "StartLimitIntervalSec=0",  # never give up restarting (each restart resumes, it does not redo)
             "-p", "KillMode=control-group",   # stopping the queue also stops the job it is running
             *(["-p", "ManagedOOMPreference=avoid"] if queue in OOMD_AVOID else []),
             *(["-p", "IOSchedulingClass=idle", "-p", "Nice=10"] if queue in LOW_IO else []),
             *[f"--setenv={k}={v}" for k, v in env.items()],
             *runner_cmd(queue_file)], check=True)
        pid = unit_pid(queue)
    else:
        with log_path.open("a") as out:
            proc = subprocess.Popen(runner_cmd(queue_file), cwd=REPO, stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.STDOUT, start_new_session=True)  # setsid: no terminal hang-up
        pid = proc.pid
    if pid:
        pid_file.write_text(f"{pid}\n")
    return pid


def stop(queue: str) -> None:
    if have_systemd_user() and unit_state(queue) in ("active", "activating", "reloading"):
        subprocess.run(["systemctl", "--user", "stop", unit_name(queue)], check=True)
    elif pid := running_pid(queue):
        for p in [psutil.Process(pid), *psutil.Process(pid).children(recursive=True)]:
            p.terminate()


def is_running(queue: str) -> str | None:
    """A short description if the queue's runner is alive (or about to be restarted by systemd), else None."""
    if have_systemd_user():
        state = unit_state(queue)
        if state in ("active", "activating", "reloading"):
            return f"{state}, systemd unit {unit_name(queue)}, pid {unit_pid(queue)}"
    pid = running_pid(queue)  # also catches a runner started the old way (setsid) and still alive
    return f"pid {pid} (setsid, NOT a systemd unit)" if pid else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true", help="only show what is running")
    ap.add_argument("--stop", nargs="+", choices=QUEUES, help="stop these queues and the job each is running")
    ap.add_argument("--only", nargs="+", choices=QUEUES, default=QUEUES)
    args = ap.parse_args()
    if args.stop:
        for queue in args.stop:
            stop(queue)
            print(f"{queue}: stopped")
        return
    logs = data_dir() / "logs"
    print(f"launcher: {'systemd --user services' if have_systemd_user() else 'setsid (no systemd user manager)'}")
    for queue in args.only:
        running = is_running(queue)
        if running:
            print(f"{queue}: running ({running})")
        elif args.status:
            print(f"{queue}: NOT running")
        else:
            print(f"{queue}: started (pid {start(queue)})")
    print(f"\nQueue logs:        tail -f {logs}/run_queue_*.log")
    print(f"Training progress: tail -f {logs}/progress_*.log     (one plain line every 5 minutes)")
    print(f"Raw job output:    {logs}/job_<job name>.log")
    print("Results per epoch: docs/training_log.md (committed and pushed by the jobs)")
    if have_systemd_user():
        print("systemd view:      systemctl --user list-units 'homeguard-*'")


if __name__ == "__main__":
    main()
