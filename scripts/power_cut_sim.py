"""Simulated power cut: what would survive if the power went at the moment of a hard kill?

    uv run python scripts/fake_camera.py --streams mot02=... mot04=... mot09=... cam1=...   # first, as for crash_test_live
    uv run python scripts/power_cut_sim.py --rounds 3

THE GAP, said plainly: a real power cut cannot be made here. SIGKILL ends the process, but the operating system
keeps running and later writes out everything the process had handed to it (the page cache). A power cut loses
whatever was still only in that cache. Emptying the cache (`sync; echo 3 > /proc/sys/vm/drop_caches`) needs
root, which this shared lab PC does not give us, and even that would not reproduce a cut: drop_caches only
drops CLEAN pages, it never discards unwritten data.

What this does instead: it runs the real system under `strace` and records every write, fsync, rename and
create on our files. Then it builds the disk as a power cut could leave it, under two models:
- worst case: only data that was explicitly fsynced survives, and a new or renamed name survives only if its
  folder was fsynced afterwards (POSIX promises nothing more);
- typical ext4: like worst case, but data and names older than the kernel's writeback deadline
  (/proc/sys/vm/dirty_expire_centisecs + dirty_writeback_centisecs, 30 + 5 s here) also made it to disk.
On each simulated disk it starts the real system once (its start-up recovery runs: partial files removed, clips
rebuilt from the spool, database opened) and counts what is left, next to the plain process-kill result.
Limits of the model: it ignores torn sectors and disk write caches that lie about fsync, and treats a file's
unsynced tail as lost in one piece (real loss can be patchier).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2

from homeguard.config import REPO_ROOT, data_dir

SYSTEM_SRC: str | None = None  # --system-src
SYSCALLS = "openat,write,pwrite64,writev,fsync,fdatasync,rename,renameat,renameat2,ftruncate,close"
LINE = re.compile(r"^(\d+)\s+(\d+):(\d+):([\d.]+)\s+(\w+)\((.*)\)\s+=\s+(-?\d+)")
FD = re.compile(r"^(-?\d+)<([^>]*)>")


@dataclass
class FileState:
    size: int = 0                    # bytes written so far (end of the furthest write)
    synced_size: int = 0             # size at the last fsync of this file
    synced_at: float | None = None
    last_write: float = 0.0
    name_at: float = 0.0             # when this name appeared (create or rename)
    name_synced: bool = False        # folder fsynced after the name appeared
    writes: list = field(default_factory=list)  # (time, end) of writes after the last fsync


def inside(path: str, root: str) -> bool:
    """Really inside the test folder: the path AND where it resolves to. The test folder links to the real model
    weights (read-only use); on 2026-11-08 a first version of this script followed that link and truncated and
    deleted real weight files. Anything reached through a link is never touched again."""
    real_root = os.path.realpath(root)
    return path.startswith(root + os.sep) and os.path.realpath(path).startswith(real_root + os.sep)


UNFINISHED = re.compile(r"^(\d+)\s+(\S+)\s+(.*) <unfinished \.\.\.>$")
RESUMED = re.compile(r"^(\d+)\s+(\S+)\s+<\.\.\. \w+ resumed>(.*)$")


def joined_lines(trace: Path) -> list[str]:
    """strace -f splits a call in two when another thread runs meanwhile ("... <unfinished ...>" then
    "<... write resumed> ...") . Join the halves (keeping the START time), or those calls are silently lost: the
    first version of this script missed many writes and fsyncs of the busy spool thread that way."""
    pending: dict[str, str] = {}
    out = []
    for line in trace.read_text(errors="replace").splitlines():
        if m := UNFINISHED.match(line):
            pending[m.group(1)] = f"{m.group(1)} {m.group(2)} {m.group(3)}"
        elif m := RESUMED.match(line):
            if m.group(1) in pending:
                out.append(pending.pop(m.group(1)) + m.group(3))
        else:
            out.append(line)
    return out


def parse(trace: Path, root: str) -> tuple[dict[str, FileState], dict[str, float]]:
    """Per file under root: what was written, what was fsynced. Also: last fsync time of each folder."""
    files: dict[str, FileState] = {}
    dir_synced: dict[str, float] = {}
    offsets: dict[tuple[int, int], int] = {}
    for line in joined_lines(trace):
        m = LINE.match(line)
        if not m:
            continue
        pid, hh, mm, ss, call, args, ret = m.groups()
        t = int(hh) * 3600 + int(mm) * 60 + float(ss)
        ret = int(ret)
        if ret < 0:
            continue
        if call == "openat":
            fd_path = re.search(r'"([^"]+)"', args)
            path = fd_path.group(1) if fd_path else ""
            path = os.path.normpath(path)
            if not path.startswith(root):
                continue
            if os.path.isdir(path) or "O_DIRECTORY" in args or not inside(path, root):
                continue
            if not any(flag in args for flag in ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND")):
                continue  # opened only to read (models, configs): a power cut cannot change it
            st = files.get(path)
            if st is None or "O_TRUNC" in args:
                st = files[path] = FileState(name_at=t) if st is None else FileState(name_at=st.name_at, name_synced=st.name_synced)
            offsets[(int(pid), ret)] = st.size if "O_APPEND" in args else 0
            continue
        fdm = FD.match(args)
        if not fdm:
            if call.startswith("rename"):
                names = re.findall(r'"([^"]+)"', args)
                if len(names) == 2:
                    old, new = (os.path.normpath(n) for n in names)
                    if inside(new, root) and old in files:
                        st = files.pop(old)
                        st.name_at, st.name_synced = t, False
                        files[new] = st
            continue
        fd, path = int(fdm.group(1)), os.path.normpath(fdm.group(2))
        if not inside(path, root):
            continue
        if call in ("fsync", "fdatasync"):
            if os.path.isdir(path):
                dir_synced[path] = t
                continue
            st = files.setdefault(path, FileState())
            st.synced_size, st.synced_at, st.writes = st.size, t, []
        elif call in ("write", "writev", "pwrite64"):
            st = files.setdefault(path, FileState(name_at=t))
            if call == "pwrite64":
                start = int(args.rsplit(",", 1)[1])
            else:
                start = offsets.get((int(pid), fd), st.size)
                offsets[(int(pid), fd)] = start + ret
            st.size = max(st.size, start + ret)
            st.last_write = t
            st.writes.append((t, start + ret))
        elif call == "ftruncate":
            st = files.setdefault(path, FileState())
            st.size = int(args.rsplit(",", 1)[1])
    for path, st in files.items():
        synced = dir_synced.get(os.path.dirname(path))
        st.name_synced = synced is not None and synced >= st.name_at
    return files, dir_synced


def simulate(os_view: Path, live: Path, files: dict[str, FileState], killed_at: float, deadline_s: float | None) -> dict:
    """Put the disk back at the live path as the OS saw it after the kill (stored paths point there), then take
    back what a power cut could lose. deadline_s None = worst case; else data and names older than
    killed_at - deadline_s are kept too."""
    shutil.rmtree(live, ignore_errors=True)
    shutil.copytree(os_view, live, symlinks=True)
    lost = {"names": 0, "bytes": 0, "files_cut": 0}
    if deadline_s == "os":
        return lost
    for path, st in files.items():
        target = Path(path)
        if not target.is_file() or target.is_symlink() or not inside(path, str(live)):
            continue
        old_enough = deadline_s is not None and st.name_at <= killed_at - deadline_s
        if not st.name_synced and not old_enough:
            target.unlink()
            lost["names"] += 1
            continue
        keep = st.synced_size
        if deadline_s is not None:
            keep = max([keep] + [end for t, end in st.writes if t <= killed_at - deadline_s])
        if target.stat().st_size > keep and not path.endswith(".sqlite"):
            # The main database file only gets checkpoint pages that are still in the WAL, so it is left as is.
            lost["bytes"] += target.stat().st_size - keep
            lost["files_cut"] += 1
            with target.open("r+b") as f:
                f.truncate(keep)
    return lost


def count(root: Path, before: datetime) -> dict:
    """Events from before the cut (the restart adds new ones) and how many of them have a playable clip."""
    db = root / "db" / "homeguard.sqlite"
    if not db.exists():
        return {"database": "missing"}
    try:
        c = sqlite3.connect(db)
        cut = before.strftime("%Y-%m-%d %H:%M:%S.%f")
        out = {"integrity": c.execute("pragma integrity_check").fetchone()[0],
               "events": c.execute("select count(*) from events where edge='fired' and time <= ?", (cut,)).fetchone()[0]}
        clips = [r[0] for r in c.execute("select clip from events where clip is not null and edge='fired' and time <= ?", (cut,))]
        c.close()
    except sqlite3.DatabaseError as e:
        return {"database": f"unreadable: {e}"}
    playable = 0
    for p in clips:
        cap = cv2.VideoCapture(p)
        playable += bool(cap.read()[0])
        cap.release()
    out["events_with_playable_clip"] = playable
    return out


def run_system(root: Path, cmd: list[str], seconds: float, trace: Path | None, kill: bool) -> float:
    env = dict(os.environ, HG_DATA_DIR=str(root))
    if SYSTEM_SRC:  # run another version of HomeGuard (e.g. the code before a fix), same simulator
        env["PYTHONPATH"] = SYSTEM_SRC
    full = (["strace", "-f", "-qq", "-y", "-s", "0", "-tt", "-e", f"trace={SYSCALLS}", "-o", str(trace)] if trace else []) + cmd
    proc = subprocess.Popen(full, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    log = root / "logs" / "homeguard_main.log"
    offset = log.stat().st_size if log.exists() else 0  # a restored disk holds the old log: wait for a NEW start
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline and not (log.exists() and b"running [" in log.read_bytes()[offset:]):
        time.sleep(0.5)
    time.sleep(seconds)
    killed = time.time()
    os.killpg(proc.pid, signal.SIGKILL if kill else signal.SIGTERM)
    try:
        proc.wait(120)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)  # a clean stop that hangs is reported in the log, not fatal here
        proc.wait(60)
    return killed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=60.0, help="run time before the cut (longer than the 35 s writeback deadline)")
    parser.add_argument("--profile", default="nvidia_tensorrt")
    parser.add_argument("--system-src", help="src folder of another HomeGuard checkout to test (git worktree)")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    global SYSTEM_SRC
    SYSTEM_SRC = args.system_src
    deadline = (int(Path("/proc/sys/vm/dirty_expire_centisecs").read_text()) +
                int(Path("/proc/sys/vm/dirty_writeback_centisecs").read_text())) / 100
    base = data_dir() / "tmp" / "power_cut"
    cmd = [sys.executable, "-m", "homeguard.main", "--cameras", "mot02", "mot04", "mot09", "replay", "--profile", args.profile,
           "--bot-dry-run", "--dashboard-port", "0", "--rules", str(REPO_ROOT / "configs/eval/bench_rules.yaml"),
           "--zones", str(REPO_ROOT / "configs/eval/mot17_zones.yaml")]
    rounds = []
    for n in range(args.rounds):
        shutil.rmtree(base, ignore_errors=True)
        live = base / "live"
        live.mkdir(parents=True)
        (live / "weights").symlink_to(data_dir() / "weights")
        trace = base / "trace.txt"
        killed = run_system(live, cmd, args.seconds, trace, kill=True)
        files, _ = parse(trace, str(live))
        clock = datetime.fromtimestamp(killed)
        killed_s = clock.hour * 3600 + clock.minute * 60 + clock.second + clock.microsecond / 1e6
        row = {"round": n, "ran_s": args.seconds, "files_traced": len(files),
               "fsynced_files": sum(st.synced_at is not None for st in files.values()),
               "names_with_folder_fsync": sum(st.name_synced for st in files.values())}
        log_text = (live / "logs" / "homeguard_main.log").read_text(errors="replace")
        row["events_logged_before_cut"] = log_text.count(" EVENT [")
        os_view = base / "os_view"
        shutil.copytree(live, os_view, symlinks=True)
        for name, dl in (("process_kill", "os"), ("power_cut_typical", deadline), ("power_cut_worst", None)):
            lost = simulate(os_view, live, files, killed_s, dl)
            run_system(live, cmd, 15.0, None, kill=False)  # restart: start-up recovery runs, then a clean stop
            row[name] = {"lost_before_restart": lost, **count(live, clock)}
        rounds.append(row)
        print(json.dumps(row), flush=True)
    result = {"date": datetime.now().isoformat(timespec="seconds"), "profile": args.profile, "writeback_deadline_s": deadline,
              "rounds": rounds}
    result["system_src"] = args.system_src or "this checkout"
    out = data_dir() / "logs" / f"power_cut_sim_{datetime.now():%Y%m%d_%H%M%S}{args.label}.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
