"""NightOwls night pedestrians -> YOLO labels, reading only the chosen frames out of the remote zips (HTTP Range).

    uv run --no-sync python training/prepare_nightowls.py

Why remote reads: the Oxford server gives us ~0.3 MB/s in total, so the 135 + 50 GB zips would take a week. A zip has
its file list at the END, so we read that list once (cached as json), then fetch each chosen PNG with one Range
request (local header + data), check its CRC-32 and write it. Re-running skips frames already on disk.

Which frames and which split: configs/eval/accuracy_splits.yaml (amendment 2026-11-10), decided from the annotation
json before any image was downloaded. Terms: non-commercial use, no redistribution (docs/licenses.md).
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import io
import json
import logging
import struct
import time
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

log = logging.getLogger("prepare_nightowls")

BASE = "https://thor.robots.ox.ac.uk/nightowls/python/"
ROOT = data_dir() / "datasets" / "nightowls"
PERSON_CATS = {1, 2, 3}  # pedestrian, bicycledriver, motorbikedriver
SEQ_GAP_US = 10_000_000  # 10 s between frames = a new sequence (timestamps are microseconds)


def hash_pct(key: str) -> int:
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 100


def http_range(url: str, start: int, length: int, retries: int = 8) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}",
                                                       "User-Agent": "homeguard-dataset-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if len(data) == length:
                return data
        except OSError as exc:
            log.debug("range %d+%d failed: %s", start, length, exc)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"range {start}+{length} of {url} failed")


class HttpFile(io.RawIOBase):
    """Just enough of a seekable file over HTTP Range for zipfile to read the central directory."""

    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.pos = url, size, 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, buf) -> int:
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        buf[:n] = http_range(self.url, self.pos, n)
        self.pos += n
        return n


def member_index(split: str) -> dict[str, list[int]]:
    """basename -> [header_offset, compress_size, method, crc, name_len], cached next to the downloads."""
    cache = ROOT / "downloads" / f"nightowls_{split}_zipindex.json"
    if cache.exists():
        return json.loads(cache.read_text())
    url = BASE + f"nightowls_{split}.zip"
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as resp:
        size = int(resp.headers["Content-Length"])
    zf = zipfile.ZipFile(io.BufferedReader(HttpFile(url, size), buffer_size=16 * 1024 * 1024))
    index = {Path(i.filename).name: [i.header_offset, i.compress_size, i.compress_type, i.CRC, len(i.filename.encode())]
             for i in zf.infolist() if not i.is_dir()}
    cache.write_text(json.dumps(index))
    log.info("%s zip: %d members", split, len(index))
    return index


def fetch_member(url: str, info: list[int], dest: Path) -> None:
    offset, csize, method, crc, name_len = info
    # Local header is 30 bytes + name + extra; the extra field is usually short, so read 512 bytes of slack at once.
    blob = http_range(url, offset, 30 + name_len + 512 + csize)
    sig, *_rest = struct.unpack("<I", blob[:4])
    assert sig == 0x04034B50, "not a zip local header"
    n_len, x_len = struct.unpack("<HH", blob[26:30])
    start = 30 + n_len + x_len
    if start + csize > len(blob):
        blob += http_range(url, offset + len(blob), start + csize - len(blob))
    raw = blob[start:start + csize]
    data = raw if method == zipfile.ZIP_STORED else zlib.decompress(raw, -15)
    if zlib.crc32(data) != crc:
        raise RuntimeError(f"CRC mismatch for {dest.name}")
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(dest)


def select(split: str) -> tuple[list[dict], dict[int, list[str]], dict[int, str]]:
    """Chosen images, their YOLO label lines and their val/test half (validation only)."""
    d = json.loads((ROOT / "downloads" / f"nightowls_{split}.json").read_text())
    ims = sorted(d["images"], key=lambda i: i["id"])
    labels: dict[int, list[str]] = defaultdict(list)
    by_id = {im["id"]: im for im in ims}
    for a in d["annotations"]:
        if a["category_id"] not in PERSON_CATS or a.get("ignore") == 1:
            continue
        im = by_id[a["image_id"]]
        x, y, w, h = a["bbox"]
        W, H = im["width"], im["height"]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            labels[im["id"]].append(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
    half: dict[int, str] = {}
    seq_first, prev_ts = None, None
    for im in ims:
        if prev_ts is None or im["timestamp"] - prev_ts > SEQ_GAP_US or im["timestamp"] < prev_ts:
            seq_first = im["id"]
        prev_ts = im["timestamp"]
        half[im["id"]] = "val" if hash_pct(str(seq_first)) < 50 else "test"
    chosen, n_pos, n_neg = [], 0, 0
    for im in ims:
        if im["id"] in labels:
            n_pos += 1
            if n_pos % 3 == 1:
                chosen.append(im)
        else:
            n_neg += 1
            if n_neg % 30 == 1:
                chosen.append(im)
    return chosen, labels, half


def main() -> None:
    setup_logging()
    for split in ("validation", "training"):  # validation first: it gives the clean night test soonest
        chosen, labels, half = select(split)
        index = member_index(split)
        url = BASE + f"nightowls_{split}.zip"
        jobs = []
        for im in chosen:
            part = "train" if split == "training" else half[im["id"]]
            img = ROOT / "yolo" / "images" / part / im["file_name"]
            lab = ROOT / "yolo" / "labels" / part / (Path(im["file_name"]).stem + ".txt")
            img.parent.mkdir(parents=True, exist_ok=True)
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text("\n".join(labels.get(im["id"], [])) + "\n")
            if not img.exists():
                jobs.append((index[im["file_name"]], img))
        log.info("%s: %d frames chosen (%d with people), %d still to fetch", split, len(chosen),
                 sum(1 for im in chosen if im["id"] in labels), len(jobs))
        done, t0 = 0, time.time()
        with cf.ThreadPoolExecutor(8) as ex:
            for fut in cf.as_completed([ex.submit(fetch_member, url, info, img) for info, img in jobs]):
                fut.result()
                done += 1
                if done % 200 == 0:
                    log.info("%s: %d / %d frames (%.0f frames/min)", split, done, len(jobs),
                             done / max(1e-6, (time.time() - t0) / 60))
        for part in ("train",) if split == "training" else ("val", "test"):
            files = sorted(str(p) for p in (ROOT / "yolo" / "images" / part).glob("*.png"))
            (ROOT / "yolo" / f"{part}.txt").write_text("\n".join(files) + "\n")
            log.info("list %s: %d images", part, len(files))
        log.info("%s done in %.1f h", split, (time.time() - t0) / 3600)


if __name__ == "__main__":
    main()
