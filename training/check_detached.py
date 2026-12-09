"""Prove that a queue runner started by start_background.py outlives what started it.

    uv run --no-sync python training/check_detached.py

What it does (about 1 minute, no GPU, the real queues are not touched):
1. a stand-in "terminal" is started in its own control group (a transient scope, exactly like a gnome-terminal tab,
   tmux pane or Claude Code shell), and from inside it start_background.start() launches a test queue whose only
   job writes a heartbeat line every 2 s;
2. the stand-in terminal gets a hang-up signal (closing a terminal, tmux or VNC), then its whole control group is
   killed with SIGKILL (what systemd-oomd did on 2026-12-09, and what a log-out does to a session's processes);
3. pass = the runner and its job are still alive and the heartbeat is still being written 10 s later.
Writes <data>/logs/check_detached_<time>.json and stops the test queue.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

from homeguard.config import data_dir

sys.path.insert(0, str(Path(__file__).parent))
import start_background  # noqa: E402

QUEUE = "queue_detach_check"
PARENT = "homeguard-detach-check-parent"


def heartbeat_lines(path: Path) -> int:
    return len(path.read_text().splitlines()) if path.exists() else 0


def main() -> None:
    if not start_background.have_systemd_user():
        raise SystemExit("no systemd user manager here: start_background.py uses setsid instead; this check is for Linux")
    tmp = data_dir() / "tmp" / "detach_check"
    tmp.mkdir(parents=True, exist_ok=True)
    beat = tmp / "heartbeat.txt"
    beat.unlink(missing_ok=True)
    job = tmp / "job.py"
    job.write_text(f"import time, pathlib\nfor i in range(150):\n"
                   f"    with open(r'{beat}', 'a') as f: f.write(f'{{time.time()}}\\n')\n    time.sleep(2)\n")
    queue_file = tmp / f"{QUEUE}.yaml"
    queue_file.write_text(f"jobs:\n  - name: detach_check_job\n    cmd: {sys.executable} {job}\n")
    (data_dir() / "runs" / "queue" / "detach_check_job.done").unlink(missing_ok=True)

    # 1. A stand-in terminal in its own scope launches the runner, then waits like an open shell would.
    launch = (f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import start_background as s; "
              f"from pathlib import Path; s.start({QUEUE!r}, Path({str(queue_file)!r}))")
    subprocess.run(["systemctl", "--user", "reset-failed", f"{PARENT}.scope"], capture_output=True)
    parent = subprocess.Popen(["systemd-run", "--user", "--scope", f"--unit={PARENT}", "--quiet", "bash", "-c",
                               f"{sys.executable} -c \"{launch}\"; sleep 600"])
    deadline = time.time() + 60
    while heartbeat_lines(beat) < 2 and time.time() < deadline:
        time.sleep(1)
    pid_before = start_background.unit_pid(QUEUE)
    scope_pids = subprocess.run(["systemctl", "--user", "show", "-p", "MainPID", "--value", f"{PARENT}.scope"],
                                capture_output=True, text=True).stdout.strip()
    before = heartbeat_lines(beat)

    # 2. Hang-up, then kill everything in the stand-in terminal's control group.
    subprocess.run(["systemctl", "--user", "kill", "--signal=SIGHUP", f"{PARENT}.scope"], capture_output=True)
    time.sleep(1)
    subprocess.run(["systemctl", "--user", "kill", "--signal=SIGKILL", f"{PARENT}.scope"], capture_output=True)
    parent.wait(timeout=30)
    time.sleep(10)

    # 3. Still alive?
    parent_gone = subprocess.run(["systemctl", "--user", "is-active", f"{PARENT}.scope"],
                                 capture_output=True, text=True).stdout.strip() != "active"
    pid_after = start_background.unit_pid(QUEUE)
    after = heartbeat_lines(beat)
    runner_cmd = " ".join(psutil.Process(pid_after).cmdline()) if pid_after and psutil.pid_exists(pid_after) else ""
    result = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "launcher": "systemd-run --user (transient service homeguard-<queue>)",
        "parent_scope_killed": parent_gone, "parent_scope_main_pid": scope_pids,
        "runner_pid_before": pid_before, "runner_pid_after": pid_after,
        "runner_alive_same_pid": bool(pid_before and pid_before == pid_after and "run_queue.py" in runner_cmd),
        "heartbeats_before_kill": before, "heartbeats_10s_after_kill": after,
        "job_still_working": after >= before + 4,
    }
    result["passes"] = result["parent_scope_killed"] and result["runner_alive_same_pid"] and result["job_still_working"]
    start_background.stop(QUEUE)
    (data_dir() / "runs" / "queue" / "detach_check_job.done").unlink(missing_ok=True)
    out = data_dir() / "logs" / f"check_detached_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    print(out)
    sys.exit(0 if result["passes"] else 1)


if __name__ == "__main__":
    main()
