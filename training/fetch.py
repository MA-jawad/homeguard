"""Resumable downloads for large public datasets (tens of GB), used by the accuracy batch.

Why our own helper: the big archives (COCO train2017 18 GB, CrowdHuman, NightOwls) take hours on the shared lab
link, and the lab PC can be shut down at any time. An interrupted download keeps its `.part` file and the next run
asks the server for the remaining bytes only (HTTP Range). When a file is complete its SHA-256 is written next to it
(`<file>.sha256`) so later runs and reports can quote the exact bytes that were used.

    uv run python training/fetch.py <url> <dest_file>          # one file
    uv run python training/fetch.py --list training/downloads/coco_train.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import yaml

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

log = logging.getLogger("fetch")

CHUNK = 4 * 1024 * 1024
USER_AGENT = "homeguard-dataset-fetch/1.0"
STALL_WINDOW_S = 180
STALL_MIN_BYTES = 1_000_000  # less than this per window = stalled


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _remote_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            size = resp.headers.get("Content-Length")
            return int(size) if size else None
    except (urllib.error.URLError, TimeoutError):
        return None


def download(url: str, dest: Path, retries: int = 20, expected_sha256: str | None = None) -> Path:
    """Download url to dest, resuming a .part file. Retries with back-off: the lab link drops sometimes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        log.info("already complete: %s", dest)
        return dest
    part = dest.with_name(dest.name + ".part")
    total = _remote_size(url)
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if total is not None and have == total:
            break
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                # 206 = the server honoured the range; 200 = it sent everything again, so start over.
                mode = "ab" if (have and resp.status == 206) else "wb"
                if mode == "wb":
                    have = 0
                last_log = window_start = time.monotonic()
                window_bytes = 0
                with part.open(mode) as out:
                    # read1 returns what has arrived; read(4 MB) can block for ever on a server that trickles bytes.
                    while block := resp.read1(CHUNK):
                        out.write(block)
                        have += len(block)
                        window_bytes += len(block)
                        if time.monotonic() - window_start > STALL_WINDOW_S:
                            if window_bytes < STALL_MIN_BYTES:  # stuck: drop the connection, resume with a Range
                                raise TimeoutError(f"only {window_bytes} bytes in {STALL_WINDOW_S} s")
                            window_start, window_bytes = time.monotonic(), 0
                        if time.monotonic() - last_log > 60:
                            pct = f"{100 * have / total:.1f} %" if total else "?"
                            log.info("%s: %.2f GB (%s)", dest.name, have / 1e9, pct)
                            last_log = time.monotonic()
            if total is None or have >= total:
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            wait = min(300, 10 * attempt)
            log.warning("%s: attempt %d failed (%s); retry in %d s", dest.name, attempt, exc, wait)
            time.sleep(wait)
    else:
        raise RuntimeError(f"gave up on {url} after {retries} attempts")
    digest = sha256_of(part)
    if expected_sha256 and digest != expected_sha256:
        raise RuntimeError(f"{dest.name}: SHA-256 {digest} != expected {expected_sha256}")
    part.rename(dest)
    dest.with_name(dest.name + ".sha256").write_text(f"{digest}  {dest.name}\n")
    log.info("done: %s (%.2f GB, sha256 %s)", dest, dest.stat().st_size / 1e9, digest[:16])
    return dest


def extract_zip(archive: Path, out_dir: Path) -> None:
    """Extract once; a marker file says the extraction finished (a half-extracted folder is redone)."""
    marker = out_dir / f".extracted_{archive.name}"
    if marker.exists():
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("extracting %s -> %s", archive.name, out_dir)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(out_dir)
    marker.write_text("ok\n")


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?")
    ap.add_argument("dest", nargs="?", help="destination, relative to the data folder")
    ap.add_argument("--list", type=Path, help="yaml with items: [{url, dest, sha256?, extract_to?}]")
    args = ap.parse_args()
    items = yaml.safe_load(args.list.read_text())["items"] if args.list else [{"url": args.url, "dest": args.dest}]
    for item in items:
        dest = data_dir() / item["dest"]
        download(item["url"], dest, expected_sha256=item.get("sha256"))
        if item.get("extract_to") and dest.suffix == ".zip":
            extract_zip(dest, data_dir() / item["extract_to"])


if __name__ == "__main__":
    main()
