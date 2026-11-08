"""Local backup and restore: one .tar file with a checksum manifest. Nothing is uploaded anywhere.

    uv run homeguard backup                      # -> ~/hg-data/backups/homeguard_<stamp>.tar
    uv run homeguard backup --out /media/usb/hg.tar
    uv run homeguard restore /media/usb/hg.tar   # into an empty machine; --force to replace existing files

What goes in (only what cannot be downloaded or rebuilt):
- database:  the SQLite file, copied with SQLite's online backup (a consistent snapshot even while HomeGuard runs);
             it holds events, people, guests and the ENCRYPTED face / body embeddings;
- configs:   configs/*.yaml (cameras, zones, rules, pipeline, ...): your drawn zones and choices;
- private:   <data>/private/ (the enrolled face gallery and anything else you enrolled);
- weights:   <data>/weights/actions/ (models trained here, e.g. the fight GRU). Public models (YOLO, OSNet,
             InsightFace) are downloaded again, and TensorRT / ONNX / OpenVINO exports are rebuilt per machine.
NOT in it, on purpose: `.env`. It holds the bot token and HG_EMBEDDING_KEY. Keep that key in a password manager:
without it the embeddings in the backup cannot be decrypted; with it, anyone holding the archive could.

MANIFEST.json (first member of the archive): format version, creation time, HomeGuard git commit if known, and per
file: archive path, kind, size and SHA-256. Restore checks every checksum BEFORE writing anything, refuses paths
that would escape the target folders, and never overwrites an existing file without --force (then the old one is
kept as <name>.before-restore).
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path, PurePosixPath

from homeguard.config import CONFIG_DIR, REPO_ROOT, data_dir
from homeguard.storage import atomic

FORMAT = 1


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def collect(data: Path, configs: Path, db_path: Path, workdir: Path) -> list[tuple[str, str, Path]]:
    """(archive path, kind, file on disk) of everything to back up. The database is snapshotted into workdir."""
    items: list[tuple[str, str, Path]] = []
    if db_path.exists():
        snap = workdir / "homeguard.sqlite"
        src, dst = sqlite3.connect(db_path), sqlite3.connect(snap)
        with dst:
            src.backup(dst)  # consistent even while the live system writes (WAL)
        src.close()
        dst.close()
        items.append(("database/homeguard.sqlite", "database", snap))
    items += [(f"configs/{p.name}", "config", p) for p in sorted(configs.glob("*.yaml"))]
    for kind, folder, prefix in (("private", data / "private", "private"),
                                 ("weights", data / "weights" / "actions", "weights/actions")):
        if folder.is_dir():
            items += [(f"{prefix}/{p.relative_to(folder).as_posix()}", kind, p)
                      for p in sorted(folder.rglob("*")) if p.is_file() and not p.is_symlink()]
    return items


def backup(out: Path | None = None, data: Path | None = None, configs: Path = CONFIG_DIR,
           db_path: Path | None = None) -> Path:
    data = data or data_dir()
    db_path = db_path or data / "db" / "homeguard.sqlite"
    out = out or data / "backups" / f"homeguard_{datetime.now():%Y%m%d_%H%M%S}.tar"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        items = collect(data, configs, db_path, Path(tmp))
        manifest = {"format": FORMAT, "created": datetime.now().isoformat(timespec="seconds"), "homeguard_commit": _commit(),
                    "not_included": [".env (bot token, HG_EMBEDDING_KEY: keep the key safe separately)",
                                     "public models (downloaded again)", "exported engines (rebuilt per machine)"],
                    "files": [{"path": arc, "kind": kind, "bytes": p.stat().st_size, "sha256": sha256(p)}
                              for arc, kind, p in items]}
        part = atomic.part_path(out)
        with tarfile.open(part, "w") as tar:
            blob = json.dumps(manifest, indent=1).encode()
            info = tarfile.TarInfo("MANIFEST.json")
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))
            for arc, _, p in items:
                tar.add(p, arcname=arc, recursive=False)
        atomic.publish(part, out)  # a half-written backup never carries the real name
    return out


def _target(arc: str, data: Path, configs: Path) -> Path:
    parts = PurePosixPath(arc).parts
    if PurePosixPath(arc).is_absolute() or ".." in parts or len(parts) < 2:
        raise ValueError(f"unsafe path in archive: {arc}")
    head, rest = parts[0], Path(*parts[1:])
    roots = {"database": data / "db", "configs": configs, "private": data / "private", "weights": data / "weights"}
    if head not in roots:
        raise ValueError(f"unknown folder in archive: {arc}")
    return roots[head] / rest


def verify(archive: Path) -> dict:
    """Read the manifest and check every file's size and SHA-256. Raises ValueError on any mismatch."""
    with tarfile.open(archive, "r") as tar:
        manifest = json.load(tar.extractfile("MANIFEST.json"))
        if manifest.get("format") != FORMAT:
            raise ValueError(f"unknown backup format {manifest.get('format')}")
        names = {m.name for m in tar.getmembers() if m.isfile()} - {"MANIFEST.json"}
        listed = {f["path"] for f in manifest["files"]}
        if names != listed:
            raise ValueError(f"archive and manifest disagree: {sorted(names ^ listed)}")
        for f in manifest["files"]:
            h = hashlib.sha256()
            stream = tar.extractfile(f["path"])
            for block in iter(lambda: stream.read(1 << 20), b""):
                h.update(block)
            if h.hexdigest() != f["sha256"]:
                raise ValueError(f"checksum mismatch: {f['path']}")
    return manifest


def restore(archive: Path, data: Path | None = None, configs: Path = CONFIG_DIR, force: bool = False) -> list[Path]:
    """Verify everything first, then write each file atomically. Returns the files written."""
    data = data or data_dir()
    manifest = verify(archive)
    targets = {f["path"]: _target(f["path"], data, configs) for f in manifest["files"]}
    existing = [t for t in targets.values() if t.exists()]
    if existing and not force:
        raise FileExistsError(f"{len(existing)} file(s) already exist (e.g. {existing[0]}); use --force to replace "
                              "them (the old ones are kept as <name>.before-restore)")
    written = []
    with tarfile.open(archive, "r") as tar:
        for arc, target in targets.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                shutil.copy2(target, target.with_name(target.name + ".before-restore"))
            if arc.startswith("database/"):
                for side in ("-wal", "-shm"):  # a stale WAL beside a restored database would be replayed into it
                    target.with_name(target.name + side).unlink(missing_ok=True)
            atomic.write_bytes(target, tar.extractfile(arc).read())
            written.append(target)
    return written
