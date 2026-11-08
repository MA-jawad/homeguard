"""Backup and restore: restore into an EMPTY machine (new data folder, new config folder) and get the same system back.

Random vectors and a test key only: no faces, nothing private (lab PC rules).
"""

from __future__ import annotations

import json
import tarfile
from datetime import datetime

import numpy as np
import pytest
from cryptography.fernet import Fernet

from homeguard.backup import backup, restore, verify
from homeguard.storage.crypto import EmbeddingCipher
from homeguard.storage.db import Database

NOW = datetime(2026, 11, 8, 12, 0)


@pytest.fixture
def machine(tmp_path):
    """A used installation: database with a family member and her encrypted vectors, configs, a gallery file,
    a trained model, plus public models and exports that must NOT be backed up."""
    data, configs = tmp_path / "old" / "data", tmp_path / "old" / "configs"
    configs.mkdir(parents=True)
    (configs / "zones.yaml").write_text("cameras: {gate: {zones: {porch: [[0, 0], [1, 0], [1, 1]]}}}\n")
    (configs / "rules.yaml").write_text("rules: []\n")
    key = Fernet.generate_key()
    db = Database(data / "db" / "homeguard.sqlite", EmbeddingCipher(key))
    pid = db.add_person("Alice", "family", NOW)
    vectors = [np.random.default_rng(0).normal(size=512).astype(np.float32) for _ in range(3)]
    db.add_embeddings(vectors, "face", NOW, person_id=pid)
    db.engine.dispose()
    (data / "private").mkdir(parents=True)
    (data / "private" / "face_gallery.npz").write_bytes(b"gallery-bytes")
    (data / "weights" / "actions").mkdir(parents=True)
    (data / "weights" / "actions" / "fight_gru_hardneg.pt").write_bytes(b"trained" * 100)
    (data / "weights" / "yolo26m.pt").write_bytes(b"public model")                        # downloadable: skipped
    (data / "weights" / "exports").mkdir()
    (data / "weights" / "exports" / "yolo26m.engine").write_bytes(b"per machine")          # rebuilt: skipped
    return data, configs, key, vectors


def test_restore_into_an_empty_machine_gives_the_same_system(machine, tmp_path):
    data, configs, key, vectors = machine
    archive = backup(tmp_path / "hg.tar", data=data, configs=configs)
    new_data, new_configs = tmp_path / "new" / "data", tmp_path / "new" / "configs"   # nothing exists yet
    written = restore(archive, data=new_data, configs=new_configs)
    assert len(written) == 5
    assert (new_configs / "zones.yaml").read_text() == (configs / "zones.yaml").read_text()
    assert (new_data / "private" / "face_gallery.npz").read_bytes() == b"gallery-bytes"
    assert (new_data / "weights" / "actions" / "fight_gru_hardneg.pt").read_bytes() == b"trained" * 100
    assert not (new_data / "weights" / "yolo26m.pt").exists() and not (new_data / "weights" / "exports").exists()
    db = Database(new_data / "db" / "homeguard.sqlite", EmbeddingCipher(key))      # same key, from the user's .env
    assert db.integrity_ok()
    restored = db.gallery("face", NOW)["Alice"]
    assert all(np.allclose(a, b) for a, b in zip(restored, vectors))


def test_manifest_lists_every_file_with_its_checksum(machine, tmp_path):
    data, configs, _, _ = machine
    archive = backup(tmp_path / "hg.tar", data=data, configs=configs)
    manifest = verify(archive)
    assert {f["kind"] for f in manifest["files"]} == {"database", "config", "private", "weights"}
    assert all(len(f["sha256"]) == 64 for f in manifest["files"])
    assert any(".env" in note for note in manifest["not_included"])


def test_a_damaged_backup_is_refused_before_anything_is_written(machine, tmp_path):
    data, configs, _, _ = machine
    archive = backup(tmp_path / "hg.tar", data=data, configs=configs)
    raw = bytearray(archive.read_bytes())
    i = raw.find(b"trained")
    raw[i] ^= 0xFF  # one flipped byte inside the trained model
    archive.write_bytes(bytes(raw))
    new_data = tmp_path / "new"
    with pytest.raises(ValueError, match="checksum"):
        restore(archive, data=new_data, configs=tmp_path / "newcfg")
    assert not new_data.exists()


def test_existing_files_are_not_overwritten_without_force(machine, tmp_path):
    data, configs, _, _ = machine
    archive = backup(tmp_path / "hg.tar", data=data, configs=configs)
    with pytest.raises(FileExistsError):
        restore(archive, data=data, configs=configs)
    (configs / "zones.yaml").write_text("changed\n")
    restore(archive, data=data, configs=configs, force=True)
    assert (configs / "zones.yaml.before-restore").read_text() == "changed\n"
    assert (configs / "zones.yaml").read_text().startswith("cameras")


def test_paths_escaping_the_target_are_refused(tmp_path):
    archive = tmp_path / "evil.tar"
    manifest = {"format": 1, "files": [{"path": "configs/../../x", "kind": "config", "bytes": 1,
                                        "sha256": __import__("hashlib").sha256(b"x").hexdigest()}]}
    with tarfile.open(archive, "w") as tar:
        for name, blob in (("MANIFEST.json", json.dumps(manifest).encode()), ("configs/../../x", b"x")):
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            tar.addfile(info, __import__("io").BytesIO(blob))
    with pytest.raises(ValueError, match="unsafe"):
        restore(archive, data=tmp_path / "d", configs=tmp_path / "c")
    assert not (tmp_path / "x").exists()


def test_cli_backup_then_restore_on_an_empty_data_folder(machine, tmp_path, monkeypatch, capsys):
    from homeguard.cli import main
    data, configs, _, _ = machine
    monkeypatch.setenv("HG_DATA_DIR", str(data))
    archive = tmp_path / "cli.tar"
    assert main(["backup", "--out", str(archive), "--config-dir", str(configs)]) == 0
    assert main(["restore", str(archive), "--verify-only"]) == 0
    monkeypatch.setenv("HG_DATA_DIR", str(tmp_path / "empty"))
    assert main(["restore", str(archive), "--config-dir", str(tmp_path / "empty_cfg")]) == 0
    assert (tmp_path / "empty" / "db" / "homeguard.sqlite").exists()
    assert "HG_EMBEDDING_KEY" in capsys.readouterr().out
