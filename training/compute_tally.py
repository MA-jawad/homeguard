"""Running tally of GPU hours and dataset sizes for docs/metrics.md (batch 2026-12, task 6).

    uv run --no-sync python training/compute_tally.py            # rewrites the block between the TALLY markers

Hours are WALL-CLOCK hours of queue jobs since the batch started (2026-12-09), read from the queues' own logs
(<data>/logs/run_queue_*.log): each attempt runs from its start line to the first of: the runner's next line (another
job, a pause, a failure), the job's .done marker, or now (still running). An attempt that was KILLED (no line of its
own; the next line is the same job starting again) ends at the systemd-oomd kill between the two, read from the user
journal; with no such kill known it counts up to the restart and is marked as an upper bound. The test queue of
check_detached.py is left out. Jobs on the CPU only (downloads, unpacking,
frame decoding, decisions) are listed apart. Jobs often overlap and the GPU is shared, so rows must not be read as
exclusive GPU time. Sizes: `du --apparent-size` of each folder under <data>/datasets and <data>/cache.
"""

from __future__ import annotations

import re
import subprocess
from datetime import datetime
from pathlib import Path

from homeguard.config import REPO_ROOT, data_dir

SINCE = datetime(2026, 12, 9)
CPU_ONLY = re.compile(r"^(fetch_|watch_|prep_|wait_for_|pause_|resume_|decide_|actions_large_(index|prep|register)$)")
LINE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ \w+\s+run_queue \[\w+\] (.*)$")
START = re.compile(r"^job (\S+) attempt \d+:")
BEGIN, END = "<!-- TALLY:BEGIN (training/compute_tally.py) -->", "<!-- TALLY:END -->"


def oomd_kills() -> list[datetime]:
    """Times of systemd-oomd kills in the user journal (2026-12-09 05:47 and 22:12 so far); [] without journalctl."""
    try:
        out = subprocess.run(["journalctl", "--user", "--since", SINCE.strftime("%Y-%m-%d"), "-o", "short-iso",
                              "--no-pager"], capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return sorted(datetime.fromisoformat(line.split()[0]).replace(tzinfo=None)
                  for line in out.splitlines() if "systemd-oomd killed" in line)


def queue_active(queue: str) -> bool:
    out = subprocess.run(["systemctl", "--user", "is-active", f"homeguard-{queue}"], capture_output=True, text=True)
    return out.stdout.strip() in ("active", "activating")


def job_hours() -> dict[str, tuple[float, str]]:
    """job -> (hours, state) with state "running", "done" or "upper bound" (killed at an unknown time)."""
    now, marks, kills = datetime.now(), data_dir() / "runs" / "queue", oomd_kills()
    hours: dict[str, tuple[float, str]] = {}
    for log_file in sorted((data_dir() / "logs").glob("run_queue_*.log")):
        queue = log_file.stem.removeprefix("run_")  # run_queue_detector -> queue_detector
        if queue == "queue_detach_check":
            continue
        events = [(datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S"), m[2])
                  for m in map(LINE.match, log_file.read_text(errors="replace").splitlines()) if m]
        for i, (t0, text) in enumerate(events):
            start = START.match(text)
            if not start or t0 < SINCE:
                continue
            job = start[1]
            done = marks / f"{job}.done"
            done_t = datetime.fromtimestamp(done.stat().st_mtime) if done.exists() else None
            nxt, nxt_text = events[i + 1] if i + 1 < len(events) else (None, "")
            state = "done"
            nxt_start = START.match(nxt_text)
            if nxt is not None and nxt_start and nxt_start[1] == job:  # killed: restarted with no line of its own
                kill = next((k for k in kills if t0 <= k <= nxt), None)
                nxt, state = (kill, "done") if kill else (nxt, "upper bound")
            candidates = [t for t in (nxt, done_t) if t is not None and t >= t0]
            if candidates:
                end = min(candidates)
            elif queue_active(queue):
                end, state = now, "running"
            else:  # the runner is gone and left no line: count up to now, as an upper bound
                end, state = now, "upper bound"
            h, prev = hours.get(job, (0.0, "done"))
            hours[job] = (h + (end - t0).total_seconds() / 3600, state if state != "done" else prev)
    return hours


def du_gb(folder: Path) -> dict[str, float]:
    if not folder.exists():
        return {}
    out = subprocess.run(["du", "-s", "--apparent-size", "--block-size=1", *map(str, sorted(folder.iterdir()))],
                         capture_output=True, text=True).stdout
    return {Path(p).name: int(b) / 1e9 for b, p in (line.split("\t", 1) for line in out.splitlines())}


def block() -> str:
    hours = job_hours()
    rows = sorted(hours.items(), key=lambda kv: -kv[1][0])
    gpu = [(j, h, r) for j, (h, r) in rows if not CPU_ONLY.match(j)]
    cpu = [(j, h, r) for j, (h, r) in rows if CPU_ONLY.match(j)]
    lines = [BEGIN, f"Updated {datetime.now():%Y-%m-%d %H:%M} (lab PC; batch started 2026-12-09).", "",
             "| GPU job (batch 2026-12) | Wall-clock hours | State |", "|---|---|---|"]
    label = {"running": "running", "done": "finished or paused", "upper bound": "includes a kill at an unknown time: upper bound"}
    lines += [f"| `{j}` | {h:.2f} | {label[r]} |" for j, h, r in gpu]
    lines += [f"| **GPU jobs, total** | **{sum(h for _, h, _ in gpu):.2f}** | |", "",
              "| CPU-only job | Hours |", "|---|---|"]
    lines += [f"| `{j}` | {h:.2f}{'' if r == 'done' else f' ({r})'} |" for j, h, r in cpu]
    ds, cache = du_gb(data_dir() / "datasets"), du_gb(data_dir() / "cache")
    lines += ["", f"Datasets on disk: **{sum(ds.values()):.0f} GB**; caches (frames, features, scores): "
              f"**{sum(cache.values()):.0f} GB**.", "", "| Folder | GB |", "|---|---|"]
    lines += [f"| datasets/{k} | {v:.1f} |" for k, v in sorted(ds.items(), key=lambda kv: -kv[1]) if v >= 0.1]
    lines += [f"| cache/{k} | {v:.1f} |" for k, v in sorted(cache.items(), key=lambda kv: -kv[1]) if v >= 0.1]
    return "\n".join(lines + [END])


def main() -> None:
    metrics = REPO_ROOT / "docs" / "metrics.md"
    text, new = metrics.read_text(), block()
    if BEGIN in text:
        text = text[:text.index(BEGIN)] + new + text[text.index(END) + len(END):]
    else:
        text += "\n## Compute and data, batch 2026-12 (running tally)\n\n" + __doc__.split("\n\n", 2)[2].strip() + "\n\n" + new + "\n"
    metrics.write_text(text)
    print(new)


if __name__ == "__main__":
    main()
