"""Tests for the staged-recording evaluation kit: label CSV writing and event matching."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from eval_events import Label, match, read_labels  # noqa: E402
from label_events import append  # noqa: E402


def test_labels_roundtrip(tmp_path):
    csv_path = tmp_path / "labels.csv"
    append(csv_path, {"clip": "c1_night.mp4", "event_type": "climb", "start_s": 3.0, "end_s": 7.5, "light": "night", "notes": ""})
    append(csv_path, {"clip": "c2.mp4", "event_type": "normal", "start_s": 0, "end_s": 20, "light": "day", "notes": ""})
    labels = read_labels(csv_path)
    assert [(lab.clip, lab.event_type, lab.light) for lab in labels] == [("c1_night.mp4", "climb", "night"),
                                                                          ("c2.mp4", "normal", "day")]


def test_match_counts_correct_missed_false_and_repeats():
    labels = [Label("c", "climb", 3.0, 7.0, "day"), Label("c", "fall", 10.0, 12.0, "day")]
    events = [("c", "climb", 4.0),      # inside the climb interval: correct
              ("c", "climb", 5.0),      # same interval again: a repeat, not a false alarm
              ("c", "crouch", 4.5),     # nothing labelled crouch: false
              ("c", "fall", 20.0)]      # fall outside its interval (+2 s tolerance): false, and the fall is missed
    out = match(labels, events, tolerance=2.0)
    assert out["climb"] == {"correct": 1, "missed": 0, "false": 0}
    assert out["crouch"] == {"correct": 0, "missed": 0, "false": 1}
    assert out["fall"] == {"correct": 0, "missed": 1, "false": 1}


def test_normal_clips_only_produce_false_alarms():
    labels = [Label("n", "normal", 0, 30, "night")]
    out = match(labels, [("n", "fight", 12.0)], tolerance=2.0)
    assert out["fight"] == {"correct": 0, "missed": 0, "false": 1} and "normal" not in out


def test_tolerance_allows_slightly_late_detection():
    labels = [Label("c", "run", 3.0, 5.0, "day")]
    assert match(labels, [("c", "run", 6.5)], tolerance=2.0)["run"]["correct"] == 1
    assert match(labels, [("c", "run", 7.5)], tolerance=2.0)["run"]["false"] == 1
