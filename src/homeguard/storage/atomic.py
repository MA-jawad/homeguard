"""Files that are either complete or absent, even if the process dies or the power goes mid-write.

Writing straight to the final name is dangerous: after a hard kill a half-written clip, snapshot,
config or TensorRT engine sits there looking finished. So every such file is written to
`<name>.part<suffix>` first and renamed at the end. A rename within one folder is atomic: other
programs see the old file or the new one, never a mix. Leftover .part files are removed at the next start.

The suffix stays last (clip.part.mp4) because OpenCV and ffmpeg choose the format from the extension.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

PART = ".part"


def part_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}{PART}{path.suffix}")


def fsync_dir(folder: Path) -> None:
    """Make the NAMES in a folder durable (a new file, a rename). fsync of a file only saves its bytes; the
    entry pointing at it lives in the folder. Without this the simulated power cut (scripts/power_cut_sim.py)
    lost most finished clips. Not available on Windows, where NTFS journals names itself: skipped there."""
    if os.name != "posix":
        return
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(tmp: Path, path: Path) -> None:
    """Make a finished temporary file the real one, durably: fsync the data, rename, then fsync the folder
    (and its parent, which holds the folder's own name if it was just created, e.g. a new day's clip folder)."""
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)
    fsync_dir(path.parent.parent)


def write_bytes(path: Path, data: bytes) -> None:
    tmp = part_path(path)
    tmp.write_bytes(data)
    publish(tmp, path)


def write_text(path: Path, text: str) -> None:
    write_bytes(path, text.encode("utf-8"))


def clean_partials(folder: Path) -> int:
    """Delete leftovers of writes that never finished. Only at start-up: while running, a .part file
    may be a write in progress."""
    if not folder.exists():
        return 0
    leftovers = [p for p in folder.rglob(f"*{PART}.*") if p.is_file()]
    for p in leftovers:
        p.unlink()
    return len(leftovers)


def repair_jsonl(path: Path) -> int:
    """Cut an incomplete last line off an append-only JSON-lines log; returns the bytes removed.
    If left there, the next append would continue that line and spoil the new record too."""
    if not path.exists() or path.stat().st_size == 0:
        return 0
    data = path.read_bytes()
    end = data.rfind(b"\n") + 1  # 0 when the file has no complete line at all
    last = data[end:]
    if last:
        try:
            json.loads(last)
            with path.open("ab") as f:  # complete record, only the newline is missing
                f.write(b"\n")
            return 0
        except ValueError:
            pass
        with path.open("r+b") as f:
            f.truncate(end)
    return len(last)
