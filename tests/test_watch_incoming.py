"""The incoming-folder watcher: waits for a file to stop growing, records it, unpacks it where its dataset belongs."""

import json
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
