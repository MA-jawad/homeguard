"""Download MOT17 and extract the TRAIN sequences (images + ground truth) for tracking evaluation.

Stored in ~/hg-data/datasets/MOT17 (override with HG_DATA_DIR), never in the repo.
MOT17 is a public pedestrian-tracking benchmark: 7 train sequences with full ground truth.

MOT17.zip (5.9 GB) stores every sequence 3 times, once per public detector (DPM, FRCNN, SDP);
the images and gt are identical. We use our own YOLO26 detections, so we only extract the
-FRCNN copy of each train sequence (about 1/6 of the archive) and name it MOT17-02 etc.

    uv run python training/download_mot17.py
The download resumes if interrupted (HTTP Range); finished steps are skipped on a re-run.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

log = logging.getLogger("download_mot17")

URL = "https://motchallenge.net/data/MOT17.zip"
VARIANT = "FRCNN"  # any of the 3 copies works; we only need images + gt


def download(url: str, dest: Path) -> None:
    """Download with resume: a .part file keeps the bytes so far, a restart asks for the rest."""
    if dest.exists():
        log.info("already downloaded: %s", dest.name)
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    have = tmp.stat().st_size if tmp.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(request, timeout=60) as resp:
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


def extract_train(archive: Path, root: Path) -> list[str]:
    """Extract train/MOT17-XX-FRCNN/{img1,gt,seqinfo.ini} into root/train/MOT17-XX/."""
    sequences = set()
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            parts = Path(member.filename).parts  # ('MOT17', 'train', 'MOT17-02-FRCNN', 'img1', '000001.jpg')
            if len(parts) < 4 or parts[1] != "train" or not parts[2].endswith(f"-{VARIANT}"):
                continue
            if parts[3] == "det" or member.is_dir():
                continue  # the public detections are not used
            seq = parts[2].removesuffix(f"-{VARIANT}")
            target = root / "train" / seq / Path(*parts[3:])
            if target.exists() and target.stat().st_size == member.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            sequences.add(seq)
    return sorted({p.name for p in (root / "train").iterdir() if p.is_dir()})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=data_dir() / "datasets" / "MOT17")
    parser.add_argument("--keep-zip", action="store_true", help="keep the 5.9 GB archive after extracting")
    args = parser.parse_args()
    setup_logging(log_file=data_dir() / "logs" / "download_mot17.log")

    archive = args.root / "downloads" / "MOT17.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    try:
        download(URL, archive)
    except Exception as e:
        log.error("download failed: %s", e)
        return 1
    log.info("extracting train sequences (%s copy)", VARIANT)
    sequences = extract_train(archive, args.root)
    for seq in sequences:
        n = len(list((args.root / "train" / seq / "img1").glob("*.jpg")))
        log.info("  %s: %d frames, gt %s", seq, n, (args.root / "train" / seq / "gt" / "gt.txt").exists())
    if not args.keep_zip:
        archive.unlink()
        log.info("removed archive to save space")
    log.info("done: %d sequences in %s", len(sequences), args.root / "train")
    return 0


if __name__ == "__main__":
    sys.exit(main())
