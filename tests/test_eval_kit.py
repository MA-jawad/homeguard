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


# ---- one-command kit: label checks, per-rule numbers, metrics.md section --------------------------

from types import SimpleNamespace  # noqa: E402

from eval_events import evaluate  # noqa: E402

from homeguard.evaluation import Fired, check_labels, per_rule_table, write_metrics_section  # noqa: E402


def test_check_labels_finds_problems(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"x")
    labels = [Label("a.mp4", "climb", 1, 2, "day"), Label("b.mp4", "jump", 3, 1, "dusk"),
              Label("a.mp4", "normal", 0, 9, "night")]
    problems = "\n".join(check_labels(labels, tmp_path))
    assert "'b.mp4' not found" in problems and "unknown event type 'jump'" in problems
    assert "before start" in problems and "light must be day or night" in problems
    assert "labelled both day and night" in problems
    assert check_labels(labels[:1], tmp_path) == []


def test_per_rule_precision_recall_and_inactive_rules():
    rules = [SimpleNamespace(id="climbing", type="action", action="climb", when="always"),
             SimpleNamespace(id="running_at_night", type="action", action="run", when="night")]
    labels = [Label("c1.mp4", "climb", 2, 6, "day"), Label("c2.mp4", "climb", 1, 4, "day"),
              Label("n1.mp4", "normal", 0, 60, "day"), Label("r1.mp4", "run", 0, 5, "day")]
    fired = [Fired("c1.mp4", "climbing", "climb", "high", 3.0),     # correct
             Fired("n1.mp4", "climbing", "climb", "high", 20.0)]    # false alarm on a look-alike
    rows = {(r["rule"], r["light"]): r for r in evaluate(labels, fired, rules, tolerance=1.0)}
    climb = rows[("climbing", "day")]
    assert (climb["correct"], climb["missed"], climb["false"]) == (1, 1, 1)
    assert climb["precision"] == 0.5 and climb["recall"] == 0.5
    assert rows[("running_at_night", "day")]["note"] == "rule only active at night"  # not counted as a miss


def test_per_rule_table_separates_review_from_alerts():
    fired = [Fired("x", "fight", "fight", "review", 1), Fired("x", "fight", "fight", "high", 9),
             Fired("x", "loiter", None, "low", 5)]
    rows = {r["rule"]: r for r in per_rule_table(fired, seconds=1800)}
    assert rows["fight"]["review"] == 1 and rows["fight"]["alerts_high"] == 1
    assert rows["fight"]["alerts_per_hour"] == 2.0 and rows["fight"]["review_per_hour"] == 2.0
    assert rows["loiter"]["alerts_low"] == 1


def test_rules_that_never_fired_are_listed_with_zero():
    rows = {r["rule"]: r for r in per_rule_table([Fired("x", "fight", "fight", "review", 1)], 3600, ["fight", "climbing"])}
    assert rows["climbing"]["alerts_per_hour"] == 0.0 and rows["climbing"]["review"] == 0
    assert rows["fight"]["review"] == 1


def test_metrics_section_is_replaced_not_duplicated(tmp_path):
    metrics = tmp_path / "metrics.md"
    metrics.write_text("# Metrics\n\nolder text\n")
    write_metrics_section(metrics, "your_clips", "Your clips", "first run")
    write_metrics_section(metrics, "your_clips", "Your clips", "second run")
    text = metrics.read_text()
    assert "older text" in text and "second run" in text and "first run" not in text
    assert text.count("<!-- auto:your_clips start -->") == 1
