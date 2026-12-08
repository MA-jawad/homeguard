"""Watch <data>/datasets/incoming/ and take in anything the owner drops there (batch 2026-12, task 4).

    uv run --no-sync python training/watch_incoming.py            # runs for ever (queue_watch); checks every 5 min
    uv run --no-sync python training/watch_incoming.py --once     # one pass, then exit
    uv run --no-sync python training/watch_incoming.py --wait-for llvip   # block until that dataset has arrived

For each new file or folder: wait until its size has not changed for 2 minutes (a copy or download still going),
record its SHA-256 (files) in incoming/manifest.json, recognise the dataset by its name and unpack it into
<data>/datasets/<dataset>/ (zip / tar; a folder is linked). Recognised names (docs/data_requests.md checklist):
  LLVIP*        -> llvip          (night detector retrain + the clock-router rule; marker runs/queue/incoming_llvip.done)
  bdd100k*      -> bdd100k        (router accuracy: timeofday labels)
  XD-Violence*, xd_violence* -> xd_violence
  CamNuvem*     -> camnuvem
  Wall*Security*, wall_security* -> wall_security
anything else -> datasets/incoming_unpacked/<name>/ and a note in the manifest: nothing is trained on it until a rule
is written for it. A marker file runs/queue/incoming_<dataset>.done lets queue jobs wait for a dataset (`after:`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import tarfile
import time
import zipfile
from datetime import datetime
from pathlib import Path

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

log = logging.getLogger("watch_incoming")
INCOMING = data_dir() / "datasets" / "incoming"
KNOWN = [(re.compile(r"^llvip", re.I), "llvip"), (re.compile(r"^bdd100k", re.I), "bdd100k"),
         (re.compile(r"^xd[-_ ]?violence", re.I), "xd_violence"), (re.compile(r"^camnuvem", re.I), "camnuvem"),
         (re.compile(r"^wall[-_ ]?security", re.I), "wall_security")]
STABLE_S = 120


def dataset_of(name: str) -> str | None:
    for pattern, ds in KNOWN:
        if pattern.search(name):
            return ds
    return None


def size_of(p: Path) -> int:
    return p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def take_in(item: Path) -> dict:
    ds = dataset_of(item.name)
    dest = data_dir() / "datasets" / (ds or f"incoming_unpacked/{item.stem}")
    dest.mkdir(parents=True, exist_ok=True)
    record = {"name": item.name, "bytes": size_of(item), "dataset": ds, "unpacked_to": str(dest),
              "date": datetime.now().isoformat(timespec="seconds")}
    if item.is_file():
        record["sha256"] = sha256(item)
        if zipfile.is_zipfile(item):
            with zipfile.ZipFile(item) as z:
                z.extractall(dest)
        elif tarfile.is_tarfile(item):
            with tarfile.open(item) as t:
                t.extractall(dest, filter="data")  # "data": refuses absolute paths and links out of dest
        else:
            shutil.copy2(item, dest / item.name)
    else:
        link = dest / item.name
        if not link.exists():
            link.symlink_to(item.resolve())
    if ds:
        (data_dir() / "runs" / "queue" / f"incoming_{ds}.done").write_text(record["date"] + "\n")
    else:
        record["note"] = "unknown dataset: not used until a rule is written for it"
    return record


def one_pass(seen_sizes: dict[str, tuple[int, float]]) -> list[dict]:
    INCOMING.mkdir(parents=True, exist_ok=True)
    manifest_file = INCOMING / "manifest.json"
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
    done = []
    for item in sorted(INCOMING.iterdir()):
        if item.name == "manifest.json" or item.name in manifest or item.name.endswith((".part", ".crdownload")):
            continue
        size, now = size_of(item), time.time()
        last = seen_sizes.get(item.name)
        if last is None or last[0] != size:
            seen_sizes[item.name] = (size, now)  # still growing (or first seen): look again later
            continue
        if now - last[1] < STABLE_S:
            continue
        log.info("taking in %s (%.2f GB)", item.name, size / 1e9)
        rec = take_in(item)
        manifest[item.name] = rec
        manifest_file.write_text(json.dumps(manifest, indent=1))
        done.append(rec)
        log.info("done: %s", rec)
    return done


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--every", type=float, default=300.0)
    ap.add_argument("--wait-for", help="only wait until this dataset's marker exists (for a queue step), then exit")
    args = ap.parse_args()
    if args.wait_for:
        marker = data_dir() / "runs" / "queue" / f"incoming_{args.wait_for}.done"
        while not marker.exists():
            time.sleep(args.every)
        return
    seen: dict[str, tuple[int, float]] = {}
    while True:
        one_pass(seen)
        if args.once:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
