"""The parts of the long-training tools that must work unattended: checkpoint checks, the safe copy, the batch
choice on a shared GPU, and the "is this queue already running" check. No GPU and no training needed."""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))  # the training scripts are not a package

import make_accuracy_splits  # noqa: E402
import start_background  # noqa: E402
import train_detector  # noqa: E402


def make_checkpoint(path: Path) -> None:
    """A stand-in for a .pt file: torch.save writes a zip, and so do we."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("archive/data.pkl", os.urandom(50_000))


def test_checkpoint_ok_accepts_a_whole_file_and_rejects_a_cut_one(tmp_path):
    whole = tmp_path / "last.pt"
    make_checkpoint(whole)
    assert train_detector.checkpoint_ok(whole)
    cut = tmp_path / "cut.pt"
    cut.write_bytes(whole.read_bytes()[:20_000])  # what a power cut in the middle of a write leaves behind
    assert not train_detector.checkpoint_ok(cut)
    assert not train_detector.checkpoint_ok(tmp_path / "missing.pt")


def test_safe_copy_is_identical_and_leaves_no_temp_file(tmp_path):
    last = tmp_path / "last.pt"
    make_checkpoint(last)
    train_detector.keep_safe_copy(last)
    assert (tmp_path / "last_ok.pt").read_bytes() == last.read_bytes()
    assert not (tmp_path / "last_ok.pt.tmp").exists()


def test_batch_stays_as_written_without_a_fallback_rule():
    assert train_detector.pick_batch({"train": {"batch": 4}})[0] == 4


@pytest.mark.parametrize("free_gb, expected", [(12.0, 4), (8.9, 2)])
def test_batch_follows_the_free_vram(monkeypatch, free_gb, expected):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (int(free_gb * 1e9), int(16e9)))
    cfg = {"train": {"batch": 4}, "batch_needs_gb": 11.0, "fallback_batch": 2}
    batch, why = train_detector.pick_batch(cfg)
    assert batch == expected
    assert "GB" in why  # the reason goes into the training log


def test_reserved_room_for_other_users_keeps_the_small_batch(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (int(15.7e9), int(16e9)))  # the other process is unloaded
    cfg = {"train": {"batch": 4}, "batch_needs_gb": 11.0, "fallback_batch": 2, "reserve_gb": 7.0}
    assert train_detector.pick_batch(cfg)[0] == 2


def test_progress_line_reads_the_losses_as_a_dict():
    # Ultralytics keeps the running losses as {name: tensor}; reading it as a list crashed the first version.
    import torch

    line = train_detector.progress_line(3, 30, 16105, 64421, 4.4, {"box_loss": torch.tensor(1.115), "cls_loss": torch.tensor(1.35)})
    assert "epoch 3/30" in line and "(25 %)" in line and "box_loss 1.115" in line and "~3.1 h" in line


def test_a_pid_file_alone_does_not_count_as_running(tmp_path, monkeypatch):
    monkeypatch.setenv("HG_DATA_DIR", str(tmp_path))
    assert start_background.running_pid("queue_detector") is None  # no pid file
    marks = tmp_path / "runs" / "queue"
    marks.mkdir(parents=True)
    # After a reboot the old pid can belong to any program: here, to pytest itself, which is not a queue runner.
    (marks / "queue_detector.pid").write_text(f"{os.getpid()}\n")
    assert start_background.running_pid("queue_detector") is None
    (marks / "queue_detector.pid").write_text("not a number\n")
    assert start_background.running_pid("queue_detector") is None


def test_pseudo_labels_are_replaced_not_added_twice_on_a_rerun():
    # The night data step can be cut by a shutdown and run again: the second run must not double the pseudo boxes.
    person = "0 0.5 0.5 0.1 0.3"
    first = make_accuracy_splits.merge_pseudo([person], ["2 0.2 0.2 0.1 0.1"])
    second = make_accuracy_splits.merge_pseudo(first.splitlines(), ["2 0.2 0.2 0.1 0.1"])
    assert second == first == person + "\n2 0.2 0.2 0.1 0.1\n"


def test_every_step_of_the_detector_chain_waits_for_the_one_before():
    # A step that crashed on all retries is skipped by the queue; the next step must then wait, not run on its output.
    import yaml

    jobs = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "train" / "queue_detector.yaml").read_text())["jobs"]
    names = [j["name"] for j in jobs]
    for before, job in zip(names[1:], jobs[2:]):   # from decide_day on (prep_day and day_x960 start the chain)
        assert job.get("after") == before, f"{job['name']} must wait for {before}"


def test_best_epoch_is_taken_over_the_whole_run_not_since_the_restart(tmp_path):
    csv_file = tmp_path / "results.csv"
    csv_file.write_text("epoch,time,metrics/mAP50-95(B)\n1,100,0.57496\n2,200,0.56907\n")
    assert train_detector.best_so_far(csv_file, 3, 0.5605) == (0.57496, 1)   # epoch 1 is still the best
    assert train_detector.best_so_far(csv_file, 3, 0.6) == (0.6, 3)
    assert train_detector.best_so_far(tmp_path / "none.csv", 1, 0.5) == (0.5, 1)


def test_training_budget_stops_on_epochs_patience_or_deadline():
    from datetime import datetime

    budget = {"max_epochs": 8, "patience": 3, "deadline": "2026-11-15 21:20"}
    now, hour = datetime(2026, 11, 14, 21, 20), 3600.0
    three = {1: 0.575, 2: 0.569, 3: 0.560}
    assert train_detector.budget_reached(three, budget, now, 4 * hour) is None            # 2 epochs since the best
    assert "patience 3" in train_detector.budget_reached(three | {4: 0.570}, budget, now, 4 * hour)
    improving = {e: 0.5 + e / 100 for e in range(1, 8)}
    assert train_detector.budget_reached(improving, budget, now, 4 * hour) is None        # 7 epochs, still improving
    assert "8 of 8" in train_detector.budget_reached(improving | {8: 0.6}, budget, now, 4 * hour)
    late = datetime(2026, 11, 15, 18, 0)                                                  # 3 h 20 left, epoch needs 4 h
    assert "deadline" in train_detector.budget_reached(improving, budget, late, 4 * hour)
    assert train_detector.budget_reached(improving, None, late, 4 * hour) is None         # no budget block: no limit


def test_a_paused_job_is_not_a_failure_and_runs_again_once_resumed(tmp_path, monkeypatch):
    """Exit code 75 = the job stopped itself for its PAUSE file. The runner must not count it as a failed attempt,
    must not start it while the file exists, and must run it again (it resumes) once the file is gone."""
    import run_queue

    monkeypatch.setenv("HG_DATA_DIR", str(tmp_path))
    marks = tmp_path / "runs" / "queue"
    pause = marks / "PAUSE_job"
    script = tmp_path / "job.py"
    # First run: pauses itself (creates the PAUSE file, exits 75). Second run: finishes.
    script.write_text(f"import pathlib, sys\nmark = pathlib.Path(r'{tmp_path}') / 'ran_once'\n"
                      f"if not mark.exists():\n    mark.touch(); pathlib.Path(r'{pause}').touch(); sys.exit(75)\n")
    queue = tmp_path / "queue.yaml"
    queue.write_text(f"jobs:\n  - name: job\n    retries: 0\n    cmd: {sys.executable} {script}\n")
    sleeps = []

    def fake_sleep(seconds):  # the owner (or the other queue) resumes the job while the runner waits
        sleeps.append(seconds)
        assert pause.exists(), "the runner only waits while the job is paused"
        pause.unlink()

    monkeypatch.setattr(run_queue.time, "sleep", fake_sleep)
    monkeypatch.setattr(sys, "argv", ["run_queue.py", str(queue)])
    run_queue.main()
    assert (marks / "job.done").exists() and len(sleeps) == 1


def test_train_and_val_lists_get_different_label_caches(tmp_path, monkeypatch):
    # Ultralytics sorts a list and names its label cache after the first image's labels folder: train and val both
    # started in COCO train2017 and overwrote one cache (a full re-scan per restart). Views give val its own cache.
    from ultralytics.data.utils import img2label_paths

    ds = tmp_path / "datasets"
    for d, names in (("coco/images/train2017", ["a", "b", "x"]), ("ch/yolo/images/val", ["y"])):
        (ds / d).mkdir(parents=True)
        (ds / d.replace("images", "labels")).mkdir(parents=True)
        for n in names:
            (ds / d / f"{n}.jpg").write_bytes(b"jpg " + n.encode())
            (ds / d.replace("images", "labels") / f"{n}.txt").write_text(f"0 0.5 0.5 0.1 0.1 {n}\n")
    monkeypatch.setattr(make_accuracy_splits, "DS", ds)
    monkeypatch.setattr(make_accuracy_splits, "OUT", ds / "accuracy_det")
    train = [str(ds / "coco/images/train2017/a.jpg"), str(ds / "coco/images/train2017/b.jpg")]
    val_real = [str(ds / "coco/images/train2017/x.jpg"), str(ds / "ch/yolo/images/val/y.jpg")]
    val = make_accuracy_splits.cache_view("val", val_real)

    def cache_of(files):  # what Ultralytics does (ultralytics/data/dataset.py get_labels)
        return Path(img2label_paths(sorted(files))[0]).parent.with_suffix(".cache")

    assert cache_of(train) != cache_of(val)
    assert [Path(f).read_bytes() for f in val] == [Path(f).read_bytes() for f in val_real]  # same images
    assert [Path(f).read_text() for f in img2label_paths(val)] == [Path(f).read_text() for f in img2label_paths(val_real)]
    assert make_accuracy_splits.cache_view("val", val_real) == val  # running it again changes nothing


def test_only_the_detector_queue_asks_oomd_to_pick_another_unit(tmp_path, monkeypatch):
    import start_background as sb

    calls = []
    monkeypatch.setenv("HG_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(sb, "have_systemd_user", lambda: True)
    monkeypatch.setattr(sb, "unit_pid", lambda q: 123)
    monkeypatch.setattr(sb.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    for q in ("queue_detector", "queue_actions"):
        sb.start(q)
    runs = [c for c in calls if c[0] == "systemd-run"]
    assert "ManagedOOMPreference=avoid" in runs[0] and "ManagedOOMPreference=avoid" not in runs[1]


def test_the_incoming_watcher_runs_at_idle_disk_priority(tmp_path, monkeypatch):
    import start_background as sb

    calls = []
    monkeypatch.setenv("HG_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(sb, "have_systemd_user", lambda: True)
    monkeypatch.setattr(sb, "unit_pid", lambda q: 123)
    monkeypatch.setattr(sb.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    for q in ("queue_watch", "queue_detector"):
        sb.start(q)
    runs = [c for c in calls if c[0] == "systemd-run"]
    assert "IOSchedulingClass=idle" in runs[0] and "IOSchedulingClass=idle" not in runs[1]


def test_follow_ups_run_only_when_the_fine_tune_shipped(tmp_path, monkeypatch):
    import json as _json

    import if_shipped

    monkeypatch.setattr(if_shipped, "data_dir", lambda: tmp_path)
    run = tmp_path / "runs" / "train" / "r"
    run.mkdir(parents=True)
    marker = tmp_path / "ran"
    cmd = ["r", "--", sys.executable, "-c", f"open({str(marker)!r}, 'w')"]
    (run / "decision.json").write_text(_json.dumps({"ships": "stock"}))
    assert if_shipped.main(cmd) == 0 and not marker.exists()
    (run / "decision.json").write_text(_json.dumps({"ships": "finetuned"}))
    assert if_shipped.main(cmd) == 0 and marker.exists()


def test_a_job_can_wait_for_several_jobs():
    import run_queue

    assert run_queue.waits_for({"after": "a"}) == ["a"]
    assert run_queue.waits_for({"after": ["a", "b"]}) == ["a", "b"]
    assert run_queue.waits_for({}) == []


def test_bdd100k_router_test_reads_time_and_place_as_pre_registered(tmp_path):
    import json
    from datetime import datetime, timezone

    import router_bdd100k as rb
    noon_ny = int(datetime(2017, 6, 1, 16, 0, tzinfo=timezone.utc).timestamp() * 1000)     # 12:00 in New York
    night_ny = int(datetime(2017, 6, 2, 4, 0, tzinfo=timezone.utc).timestamp() * 1000)     # 00:00 in New York
    fix = lambda t, lat=40.7, lon=-74.0: {"timestamp": t, "latitude": lat, "longitude": lon}  # noqa: E731
    # the frame is startTime + its offset; the nearest fix gives the place
    when, lat, lon = rb.capture({"startTime": noon_ny - 10_000, "locations": [fix(noon_ny + 500)]}, 10_000)
    assert when == datetime(2017, 6, 1, 16, 0, tzinfo=timezone.utc) and (lat, lon) == (40.7, -74.0)
    assert rb.capture({"startTime": noon_ny, "locations": [fix(noon_ny + 120_000)]}, 0) == "no GPS fix within 60 s"
    assert rb.capture({"startTime": noon_ny, "locations": [fix(noon_ny, 0, 0)]}, 0) == "no GPS fix"
    assert rb.capture({"locations": [fix(noon_ny)]}, 0) == "no start time"
    labels, info = tmp_path / "labels", tmp_path / "info"
    labels.mkdir(), info.mkdir()
    cases = {"a": ("daytime", noon_ny), "b": ("night", night_ny), "c": ("night", noon_ny), "d": ("dawn/dusk", noon_ny)}
    for name, (tod, t) in cases.items():
        (labels / f"{name}.json").write_text(json.dumps({"attributes": {"timeofday": tod}, "frames": [{"timestamp": 0}]}))
        (info / f"{name}.json").write_text(json.dumps({"startTime": t, "locations": [fix(t)]}))
    r = rb.evaluate(labels, info)
    assert (r["kept"], r["correct"], r["left_out"]) == (3, 2, {"timeofday dawn/dusk": 1})
    assert r["night"] == {"images": 2, "routed_night": 1, "rate": 0.5} and [m["image"] for m in r["misses"]] == ["c"]
