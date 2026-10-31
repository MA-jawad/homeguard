"""Resumable file download used by the dataset and model scripts (MOT17, LFW, face models)."""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

# Some hosts (figshare's S3 links) refuse Python's default User-Agent with 403.
HEADERS = {"User-Agent": "Mozilla/5.0 (homeguard dataset download)"}


def download(url: str, dest: Path) -> None:
    """Download with resume: a .part file keeps the bytes so far, a restart asks for the rest."""
    if dest.exists():
        log.info("already downloaded: %s", dest.name)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    have = tmp.stat().st_size if tmp.exists() else 0
    headers = dict(HEADERS, Range=f"bytes={have}-") if have else HEADERS
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as resp:
        if have and resp.status != 206:  # server ignored Range: start over
            log.warning("server does not support resume; restarting download")
            have = 0
        total = have + int(resp.headers.get("Content-Length", 0))
        log.info("downloading %s (%.0f MB, resuming at %.0f MB)", url, total / 1e6, have / 1e6)
        next_report = (have / total) if total else 0.0
        with tmp.open("ab" if have else "wb") as out:
            done = have
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if total and done / total >= next_report:
                    log.info("  %s: %3.0f%% of %.0f MB", dest.name, 100 * done / total, total / 1e6)
                    next_report += 0.05
    if total and tmp.stat().st_size != total:
        raise OSError(f"incomplete download: {tmp.stat().st_size} of {total} bytes; re-run to resume")
    tmp.rename(dest)


def sha256(path: Path) -> str:
    """Hash of a downloaded file, logged so a later download can be checked against it."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()
