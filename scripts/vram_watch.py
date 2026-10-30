"""Run a command and record its peak GPU memory as nvidia-smi sees it.

PyTorch's max_memory_allocated() counts only tensors. The real cost on the card also includes
the CUDA context, cuDNN/cuBLAS workspaces and PyTorch's cached-but-free blocks. nvidia-smi's
per-process number includes all of that, so it is the one to compare with the 5 GB budget.

    uv run python scripts/vram_watch.py -- uv run python scripts/run_detect_live.py --headless --seconds 60
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

import psutil


def process_tree_vram_mb(root_pid: int) -> float:
    """Sum nvidia-smi memory for the command and all its children (uv run starts a child python)."""
    try:
        pids = {root_pid} | {c.pid for c in psutil.Process(root_pid).children(recursive=True)}
    except psutil.NoSuchProcess:
        return 0.0
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10,
    ).stdout
    total = 0.0
    for line in out.strip().splitlines():
        pid, used = (x.strip() for x in line.split(","))
        if int(pid) in pids:
            total += float(used)
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--interval", type=float, default=0.5, help="seconds between samples")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="command to run, after --")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("give a command after --")

    proc = subprocess.Popen(command)
    samples: list[float] = []
    while proc.poll() is None:
        samples.append(process_tree_vram_mb(proc.pid))
        time.sleep(args.interval)
    nonzero = [s for s in samples if s > 0]
    if nonzero:
        steady = sorted(nonzero)[len(nonzero) // 2]
        print(f"[vram_watch] nvidia-smi per-process VRAM: peak {max(nonzero):.0f} MB, "
              f"median {steady:.0f} MB over {len(nonzero)} samples ({args.interval} s apart)")
    else:
        print("[vram_watch] process never showed up in nvidia-smi")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
