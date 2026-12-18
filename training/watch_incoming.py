"""Watch <data>/datasets/incoming/ and take in anything the owner drops there (batch 2026-12, task 4).

    uv run --no-sync python training/watch_incoming.py            # runs for ever (queue_watch); checks every 5 min
    uv run --no-sync python training/watch_incoming.py --once     # one pass, then exit
    uv run --no-sync python training/watch_incoming.py --wait-for llvip   # block until that dataset has arrived

For each new file or folder: wait until its size has not changed for 2 minutes (a copy or download still going),
record its SHA-256 (files) in incoming/manifest.json, recognise the dataset by its name and unpack it into
<data>/datasets/<dataset>/ (zip / tar; a folder is linked).

Zips are checked while they are unpacked (2026-12-14: four XD-Violence parts arrived cut short although the browser
said "finished"): every member's CRC-32 is checked and only members that pass are kept. A zip without its end
(central directory) was cut short: its members are then walked from the start through their local headers and every
member that arrived whole is kept ("salvaged"); the manifest says how many, and where the cut is. Parts of one dataset
(CamNuvem_part1..4.zip) land in the same folder; an archive whose members do not share one top folder gets its own
sub-folder (<dataset>/<archive name>/), so loose files from different archives never mix; so does one that would
overwrite a file another archive put there. Reads are rate-limited and
drop their page cache: the datasets sit on the spinning disk the detector trains from.

Recognised names (docs/data_requests.md checklist):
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
import os
import re
import shutil
import struct
import tarfile
import time
import zipfile
import zlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

log = logging.getLogger("watch_incoming")
INCOMING = data_dir() / "datasets" / "incoming"
KNOWN = [(re.compile(r"^llvip", re.I), "llvip"), (re.compile(r"^bdd100k", re.I), "bdd100k"),
         (re.compile(r"^xd[-_ ]?violence", re.I), "xd_violence"), (re.compile(r"^camnuvem", re.I), "camnuvem"),
         (re.compile(r"^wall[-_ ]?security", re.I), "wall_security")]
STABLE_S = 120
MAX_READ_MBPS = 60.0       # leaves the disk's other ~60-100 MB/s to the detector reading its training images
CHUNK = 1 << 22            # 4 MiB
DROP_EVERY = 256 << 20     # forget the page cache of what was read every 256 MiB (memory pressure: systemd-oomd)


def dataset_of(name: str) -> str | None:
    for pattern, ds in KNOWN:
        if pattern.search(name):
            return ds
    return None


def size_of(p: Path) -> int:
    return p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


class Reader:
    """Reads one file at no more than MAX_READ_MBPS and drops its page cache as it goes."""

    def __init__(self, f, max_mbps: float = MAX_READ_MBPS):
        self.f, self.max_bps, self.t0, self.read_bytes, self.since_drop = f, max_mbps * 1e6, time.time(), 0, 0

    def read(self, n: int) -> bytes:
        data = self.f.read(n)
        self.account(len(data))
        return data

    def account(self, n: int) -> None:
        """Count n bytes read from the file (by read() or by zipfile reading it directly)."""
        self.read_bytes += n
        self.since_drop += n
        if self.since_drop >= DROP_EVERY:
            drop_cache(self.f.fileno())
            self.since_drop = 0
        ahead = self.read_bytes / self.max_bps - (time.time() - self.t0)
        if ahead > 0:
            time.sleep(ahead)  # reading faster than allowed: wait until the average is back at the limit


def drop_cache(fd: int) -> None:
    if hasattr(os, "posix_fadvise"):  # Linux / macOS have it; Windows does not, and there it is not needed
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        r = Reader(f)
        for block in iter(lambda: r.read(CHUNK), b""):
            h.update(block)
        drop_cache(f.fileno())
    return h.hexdigest()


@dataclass
class Member:
    """One file inside a zip, as its local header describes it."""
    name: str
    method: int          # 0 = stored, 8 = deflate
    crc: int
    csize: int           # bytes in the archive
    usize: int           # bytes once unpacked
    data_at: int         # offset of its data in the archive
    encrypted: bool = False


LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")  # signature, version, flags, method, time, date, crc, sizes, name/extra lengths


def local_members(path: Path) -> tuple[list[Member], int]:
    """Walk a zip from its start through the local headers. Returns the members that are complete on disk, and the
    offset where the walk stopped (the file's size for a whole archive: its central directory starts there)."""
    size = path.stat().st_size
    members, pos = [], 0
    with path.open("rb") as f:
        while pos + LOCAL_HEADER.size <= size:
            f.seek(pos)
            sig, _v, flags, method, _t, _d, crc, csize, usize, nlen, xlen = LOCAL_HEADER.unpack(f.read(LOCAL_HEADER.size))
            if sig != 0x04034B50:     # not a local header: the central directory, or nothing more that makes sense
                break
            if flags & 0x08:          # sizes written only after the data: the walk cannot find where this member ends
                break
            name = f.read(nlen).decode("utf-8" if flags & 0x800 else "cp437")
            extra = f.read(xlen)
            if 0xFFFFFFFF in (csize, usize):  # ZIP64: the real sizes are in extra field 0x0001
                usize, csize = zip64_sizes(extra, usize, csize)
            data_at = pos + LOCAL_HEADER.size + nlen + xlen
            if data_at + csize > size:  # this member was cut by the end of the file
                break
            members.append(Member(name, method, crc, csize, usize, data_at, encrypted=bool(flags & 0x01)))
            pos = data_at + csize
    return members, pos


def zip64_sizes(extra: bytes, usize: int, csize: int) -> tuple[int, int]:
    i = 0
    while i + 4 <= len(extra):
        tag, n = struct.unpack("<HH", extra[i:i + 4])
        if tag == 0x0001:
            vals = list(struct.unpack(f"<{n // 8}Q", extra[i + 4:i + 4 + n - n % 8]))
            if usize == 0xFFFFFFFF and vals:
                usize = vals.pop(0)
            if csize == 0xFFFFFFFF and vals:
                csize = vals.pop(0)
            break
        i += 4 + n
    return usize, csize


def safe_target(dest: Path, name: str) -> Path | None:
    """Where a member may be written: never outside dest (no absolute paths, no '..')."""
    parts = [p for p in PurePosixPath(name.replace("\\", "/")).parts if p not in ("", ".", "/")]
    if not parts or ".." in parts or ":" in parts[0]:
        return None
    return dest.joinpath(*parts)


def write_checked(chunks, target: Path, crc: int, usize: int) -> bool:
    """Write a member to target.partial, keep it only if its CRC-32 and size match the archive's record."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".partial")
    got_crc, got_size = 0, 0
    try:
        with tmp.open("wb") as out:
            for chunk in chunks:
                out.write(chunk)
                got_crc, got_size = zlib.crc32(chunk, got_crc), got_size + len(chunk)
            if got_size >= 64 << 20:  # a large file: write it out and drop it from memory (oomd pressure)
                out.flush()
                os.fdatasync(out.fileno())
                drop_cache(out.fileno())
    except (zipfile.BadZipFile, zlib.error, EOFError):  # zipfile checks the CRC itself and raises at the end
        tmp.unlink(missing_ok=True)
        return False
    if got_crc != crc or got_size != usize:
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(target)
    return True


def counted(r: Reader, src):
    """Chunks of one member as zipfile unpacks it; zipfile reads the archive itself, so count them for the limit."""
    for chunk in iter(lambda: src.read(CHUNK), b""):
        r.account(len(chunk))  # unpacked bytes: close to the bytes read for videos and JPEGs, which do not compress
        yield chunk


def stored_or_deflated(r: Reader, f, m: Member):
    """The unpacked bytes of one member read straight from the archive (salvage: no central directory)."""
    f.seek(m.data_at)
    inflate = zlib.decompressobj(-15) if m.method == 8 else None  # -15: raw deflate, as zip stores it
    left = m.csize
    while left:
        block = r.read(min(CHUNK, left))
        if not block:
            raise EOFError
        left -= len(block)
        yield inflate.decompress(block) if inflate else block
    if inflate:
        yield inflate.flush()


def zip_dest(dest: Path, item: Path, names: list[str], again: bool = False) -> Path:
    """Members under one top folder go straight into dest (LLVIP/..., videos/...); loose ones into dest/<archive>/.
    An archive that would overwrite a file already there also gets dest/<archive>/: BDD100K's info and labels zips
    both hold 100k/val/<video>.json (2026-12-19), and parts of one set (CamNuvem) never share a file name. A redone
    download of the same archive (`again`) overwrites its own earlier files, so it goes where it went before."""
    tops = {PurePosixPath(n).parts[0] for n in names if PurePosixPath(n).parts}
    one_folder = len(tops) == 1 and any("/" in n.strip("/") for n in names)
    clash = not again and any((dest / n).is_file() for n in names if not n.endswith("/"))
    return dest if one_folder and not clash else dest / item.stem


def unpack_zip(item: Path, dest: Path, again: bool = False) -> dict:
    """Unpack a zip member by member, keeping only members whose CRC-32 checks out. See the module docstring."""
    ok, bad, skipped = 0, [], []
    whole = zipfile.is_zipfile(item)  # False when the end of the file (the central directory) is missing
    with item.open("rb") as f:
        r = Reader(f)
        if whole:
            with zipfile.ZipFile(f) as z:
                infos = z.infolist()
                out_dir = zip_dest(dest, item, [i.filename for i in infos], again)
                for info in infos:
                    target = safe_target(out_dir, info.filename)
                    if target is None:
                        skipped.append(info.filename)
                    elif info.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        with z.open(info) as src:
                            if write_checked(counted(r, src), target, info.CRC, info.file_size):
                                ok += 1
                            else:
                                bad.append(info.filename)
            cut_at = None
        else:
            members, cut_at = local_members(item)
            out_dir = zip_dest(dest, item, [m.name for m in members], again)
            for m in members:
                target = safe_target(out_dir, m.name)
                if target is None or m.encrypted or m.method not in (0, 8):
                    skipped.append(m.name)
                elif m.name.endswith("/"):
                    target.mkdir(parents=True, exist_ok=True)
                elif write_checked(stored_or_deflated(r, f, m), target, m.crc, m.usize):
                    ok += 1
                else:
                    bad.append(m.name)
        drop_cache(f.fileno())
    rec = {"unpacked_to": str(out_dir), "complete": whole and not bad and not skipped, "files_ok": ok,
           "files_bad_crc": len(bad), "bad_crc": bad[:50], "skipped": skipped[:50]}
    if not whole:
        rec |= {"cut_short": True, "cut_at_bytes": cut_at,
                "note": "no central directory (download cut short): members that arrived whole were kept"}
    return rec


def take_in(item: Path, again: bool = False) -> dict:
    ds = dataset_of(item.name)
    dest = data_dir() / "datasets" / (ds or f"incoming_unpacked/{item.stem}")
    dest.mkdir(parents=True, exist_ok=True)
    record = {"name": item.name, "bytes": size_of(item), "dataset": ds, "unpacked_to": str(dest),
              "date": datetime.now().isoformat(timespec="seconds")}
    complete = True
    if item.is_file():
        record["sha256"] = sha256(item)
        if item.suffix.lower() == ".zip" or zipfile.is_zipfile(item):  # a cut-short zip is no longer "a zip" to zipfile
            record |= unpack_zip(item, dest, again)
            complete = record["complete"]
        elif tarfile.is_tarfile(item):
            with tarfile.open(item) as t:
                t.extractall(dest, filter="data")  # "data": refuses absolute paths and links out of dest
        else:
            shutil.copy2(item, dest / item.name)
    else:
        link = dest / item.name
        if not link.exists():
            link.symlink_to(item.resolve())
    if ds and complete:  # a queue job waiting for this dataset only starts on a whole archive
        (data_dir() / "runs" / "queue" / f"incoming_{ds}.done").write_text(record["date"] + "\n")
    elif ds:
        record["marker"] = "not written: the archive is incomplete (see files_bad_crc / cut_short)"
    else:
        record["dataset_note"] = "unknown dataset: not used until a rule is written for it"
    return record


def one_pass(seen_sizes: dict[str, tuple[int, float]]) -> list[dict]:
    INCOMING.mkdir(parents=True, exist_ok=True)
    manifest_file = INCOMING / "manifest.json"
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
    done = []
    for item in sorted(INCOMING.iterdir()):
        if item.name == "manifest.json" or item.name.endswith((".part", ".crdownload")):
            continue
        if item.name in manifest and manifest[item.name]["bytes"] == size_of(item):
            continue  # taken in already; a file of the same name and a NEW size (a download redone) is taken in again
        size, now = size_of(item), time.time()
        last = seen_sizes.get(item.name)
        if last is None or last[0] != size:
            seen_sizes[item.name] = (size, now)  # still growing (or first seen): look again later
            continue
        if now - last[1] < STABLE_S:
            continue
        log.info("taking in %s (%.2f GB)", item.name, size / 1e9)
        rec = take_in(item, again=item.name in manifest)
        if item.name in manifest:
            rec["previous"] = {k: manifest[item.name].get(k) for k in ("bytes", "sha256", "date", "files_ok")}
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
