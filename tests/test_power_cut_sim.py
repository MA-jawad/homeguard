"""The power-cut simulator rewrites files to model data loss. It must never touch a file outside its test folder,
even one reached through a link (on 2026-11-08 a first version truncated and deleted real model weights that way)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from power_cut_sim import FileState, inside, simulate  # noqa: E402


def test_paths_through_a_link_are_outside(tmp_path):
    real = tmp_path / "weights"
    real.mkdir()
    (real / "model.pt").write_bytes(b"x" * 100)
    root = tmp_path / "live"
    root.mkdir()
    (root / "weights").symlink_to(real)
    (root / "db.sqlite-wal").write_bytes(b"y" * 10)
    assert not inside(str(root / "weights" / "model.pt"), str(root))
    assert inside(str(root / "db.sqlite-wal"), str(root))


def test_simulate_leaves_linked_files_alone(tmp_path):
    real = tmp_path / "weights"
    real.mkdir()
    (real / "model.pt").write_bytes(b"x" * 100)
    os_view = tmp_path / "os_view"
    os_view.mkdir()
    (os_view / "weights").symlink_to(real)
    (os_view / "clip.mp4").write_bytes(b"z" * 50)
    live = tmp_path / "live"
    files = {str(live / "weights" / "model.pt"): FileState(), str(live / "clip.mp4"): FileState(size=50)}
    simulate(os_view, live, files, killed_at=1000.0, deadline_s=None)
    assert (real / "model.pt").read_bytes() == b"x" * 100     # untouched through the link
    assert not (live / "clip.mp4").exists()                    # never fsynced, name never synced: lost
