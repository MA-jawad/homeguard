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


def test_calls_split_by_other_threads_are_joined(tmp_path):
    from power_cut_sim import parse
    root = tmp_path / "live"
    (root / "db").mkdir(parents=True)
    f = root / "db" / "x.sqlite-wal"
    trace = tmp_path / "trace.txt"
    trace.write_text(
        f'11 10:00:00.000001 openat(AT_FDCWD, "{f}", O_RDWR|O_CREAT, 0644) = 5<{f}>\n'
        f'11 10:00:00.000002 pwrite64(5<{f}>, ""..., 4096, 0 <unfinished ...>\n'
        f'12 10:00:00.000003 write(1</dev/null>, ""..., 1) = 1\n'
        f'11 10:00:00.000004 <... pwrite64 resumed>) = 4096\n'
        f'11 10:00:00.000005 fsync(5<{f}> <unfinished ...>\n'
        f'11 10:00:00.000009 <... fsync resumed>) = 0\n')
    files, _ = parse(trace, str(root))
    assert files[str(f)].size == 4096 and files[str(f)].synced_size == 4096
