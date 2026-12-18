"""The incoming-folder watcher: waits for a file to stop growing, records it, unpacks it where its dataset belongs."""

import json
import os
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))


def test_llvip_zip_is_taken_in_once_it_stops_growing(tmp_path, monkeypatch):
    monkeypatch.setenv("HG_DATA_DIR", str(tmp_path))
    import importlib

    import watch_incoming
    importlib.reload(watch_incoming)  # INCOMING is computed from the data folder at import
    incoming = tmp_path / "datasets" / "incoming"
    incoming.mkdir(parents=True)
    (tmp_path / "runs" / "queue").mkdir(parents=True)
    with zipfile.ZipFile(incoming / "LLVIP.zip", "w") as z:
        z.writestr("LLVIP/visible/train/010001.jpg", b"jpeg")
    clock = [1000.0]
    monkeypatch.setattr(watch_incoming.time, "time", lambda: clock[0])
    seen = {}
    assert watch_incoming.one_pass(seen) == []          # first sight: maybe still copying
    clock[0] += 60
    assert watch_incoming.one_pass(seen) == []          # stable for only 60 s
    clock[0] += 120
    done = watch_incoming.one_pass(seen)
    assert [d["dataset"] for d in done] == ["llvip"]
    assert (tmp_path / "datasets" / "llvip" / "LLVIP" / "visible" / "train" / "010001.jpg").exists()
    assert (tmp_path / "runs" / "queue" / "incoming_llvip.done").exists()
    assert json.loads((incoming / "manifest.json").read_text())["LLVIP.zip"]["sha256"]
    assert watch_incoming.one_pass(seen) == []          # recorded: never taken in twice


def test_unknown_files_are_kept_apart_and_not_marked(tmp_path, monkeypatch):
    monkeypatch.setenv("HG_DATA_DIR", str(tmp_path))
    import importlib

    import watch_incoming
    importlib.reload(watch_incoming)
    assert watch_incoming.dataset_of("bdd100k_images_100k.zip") == "bdd100k"
    assert watch_incoming.dataset_of("XD-Violence_test.zip") == "xd_violence"
    assert watch_incoming.dataset_of("holiday.zip") is None


def _watcher(tmp_path, monkeypatch):
    monkeypatch.setenv("HG_DATA_DIR", str(tmp_path))
    import importlib

    import watch_incoming
    importlib.reload(watch_incoming)
    (tmp_path / "runs" / "queue").mkdir(parents=True, exist_ok=True)
    incoming = tmp_path / "datasets" / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    return watch_incoming, incoming


def _zip(path, members, method=zipfile.ZIP_STORED):
    with zipfile.ZipFile(path, "w", compression=method) as z:
        for name, data in members.items():
            z.writestr(name, data)


def test_a_cut_short_zip_keeps_the_members_that_arrived_whole(tmp_path, monkeypatch):
    # The XD-Violence case: the browser said "finished" but the file stops in the middle of a member.
    wi, incoming = _watcher(tmp_path, monkeypatch)
    for method in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        name = f"XD-Violence_train_{method}.zip"
        _zip(incoming / name, {"a.mp4": b"A" * 5000, "b.mp4": bytes(range(256)) * 40, "c.mp4": os.urandom(9000)}, method)  # random: deflate cannot shrink it
        whole = (incoming / name).read_bytes()
        cut = whole.index(b"c.mp4") + 40      # inside c.mp4's data
        (incoming / name).write_bytes(whole[:cut])
        rec = wi.take_in(incoming / name)
        out = Path(rec["unpacked_to"])
        assert rec["cut_short"] and not rec["complete"] and rec["files_ok"] == 2
        assert (out / "a.mp4").read_bytes() == b"A" * 5000 and (out / "b.mp4").read_bytes() == bytes(range(256)) * 40
        assert not (out / "c.mp4").exists() and not list(out.glob("*.partial"))
    assert not (tmp_path / "runs" / "queue" / "incoming_xd_violence.done").exists()  # incomplete: nothing may start


def test_a_member_with_a_wrong_crc_is_not_kept(tmp_path, monkeypatch):
    wi, incoming = _watcher(tmp_path, monkeypatch)
    _zip(incoming / "CamNuvem_part1.zip", {"videos/1.mp4": b"x" * 3000, "videos/2.mp4": b"y" * 3000})
    raw = bytearray((incoming / "CamNuvem_part1.zip").read_bytes())
    raw[raw.index(b"y" * 3000) + 100] = ord("z")   # one flipped byte in 2.mp4: its CRC no longer matches
    (incoming / "CamNuvem_part1.zip").write_bytes(bytes(raw))
    rec = wi.take_in(incoming / "CamNuvem_part1.zip")
    assert rec["files_ok"] == 1 and rec["bad_crc"] == ["videos/2.mp4"] and not rec["complete"]
    assert (tmp_path / "datasets" / "camnuvem" / "videos" / "1.mp4").exists()
    assert not (tmp_path / "datasets" / "camnuvem" / "videos" / "2.mp4").exists()


def test_parts_merge_into_one_folder_and_loose_files_get_their_own(tmp_path, monkeypatch):
    wi, incoming = _watcher(tmp_path, monkeypatch)
    _zip(incoming / "CamNuvem_part1.zip", {"videos/samples/test/anomaly/1.mp4": b"1"})
    _zip(incoming / "CamNuvem_part2.zip", {"videos/labels/test.txt": b"1.mp4 0.1 0.5"})
    _zip(incoming / "BDD100K_labels.zip", {"train/x.jpg": b"j", "val/y.jpg": b"k"})   # two top folders
    recs = [wi.take_in(incoming / n) for n in ("CamNuvem_part1.zip", "CamNuvem_part2.zip", "BDD100K_labels.zip")]
    cam = tmp_path / "datasets" / "camnuvem" / "videos"
    assert (cam / "samples" / "test" / "anomaly" / "1.mp4").exists() and (cam / "labels" / "test.txt").exists()
    assert recs[0]["complete"] and recs[1]["complete"]
    assert (tmp_path / "datasets" / "bdd100k" / "BDD100K_labels" / "train" / "x.jpg").exists()
    assert (tmp_path / "runs" / "queue" / "incoming_camnuvem.done").exists()


def test_members_never_land_outside_the_dataset_folder(tmp_path, monkeypatch):
    wi, _ = _watcher(tmp_path, monkeypatch)
    dest = tmp_path / "d"
    assert wi.safe_target(dest, "../../etc/passwd") is None
    assert wi.safe_target(dest, "/abs/x.jpg") == dest / "abs" / "x.jpg"
    assert wi.safe_target(dest, "C:/x.jpg") is None


def test_a_redone_download_of_the_same_name_is_taken_in_again(tmp_path, monkeypatch):
    wi, incoming = _watcher(tmp_path, monkeypatch)
    _zip(incoming / "XD-Violence_test_videos.zip", {"videos/a.mp4": os.urandom(3000), "videos/b.mp4": os.urandom(3000)})
    full = (incoming / "XD-Violence_test_videos.zip").read_bytes()
    (incoming / "XD-Violence_test_videos.zip").write_bytes(full[:full.index(b"videos/b.mp4") + 60])   # cut short
    clock = [1000.0]
    monkeypatch.setattr(wi.time, "time", lambda: clock[0])
    seen = {}
    wi.one_pass(seen)
    clock[0] += 300
    assert [r["files_ok"] for r in wi.one_pass(seen)] == [1]
    clock[0] += 300
    assert wi.one_pass(seen) == []                       # same file, same size: not again
    (incoming / "XD-Violence_test_videos.zip").write_bytes(full)  # the owner downloads it again, whole this time
    wi.one_pass(seen)
    clock[0] += 300
    done = wi.one_pass(seen)
    assert done[0]["complete"] and done[0]["files_ok"] == 2 and done[0]["previous"]["files_ok"] == 1
    assert (tmp_path / "datasets" / "xd_violence" / "videos" / "b.mp4").exists()


def test_an_archive_that_would_overwrite_another_gets_its_own_folder(tmp_path, monkeypatch):
    # BDD100K: the labels zip and the info zip both hold 100k/val/<video>.json, different files with the same name.
    wi, incoming = _watcher(tmp_path, monkeypatch)
    _zip(incoming / "bdd100k_labels.zip", {"100k/val/a.json": b'{"label": 1}'})
    _zip(incoming / "bdd100k_info.zip", {"100k/val/a.json": b'{"gps": 2}', "100k/val/b.json": b"{}"})
    first = Path(wi.take_in(incoming / "bdd100k_labels.zip")["unpacked_to"])
    second = Path(wi.take_in(incoming / "bdd100k_info.zip")["unpacked_to"])
    assert first == tmp_path / "datasets" / "bdd100k" and second == first / "bdd100k_info"
    assert (first / "100k/val/a.json").read_bytes() == b'{"label": 1}'      # not overwritten
    assert (second / "100k/val/a.json").read_bytes() == b'{"gps": 2}'
    # parts of one set with different file names still share one folder
    _zip(incoming / "CamNuvem_part1.zip", {"videos/x.mp4": b"x"})
    _zip(incoming / "CamNuvem_part2.zip", {"videos/y.mp4": b"y"})
    assert {Path(wi.take_in(incoming / n)["unpacked_to"]) for n in ("CamNuvem_part1.zip", "CamNuvem_part2.zip")} \
        == {tmp_path / "datasets" / "camnuvem"}
