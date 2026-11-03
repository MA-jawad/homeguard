"""Tests for line counting: directions, classes, jitter, daily totals, database and daily summary."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

from cryptography.fernet import Fernet

from homeguard.bot.alerts import AlertBot
from homeguard.bot.transport import FakeTransport
from homeguard.events.counting import CountLine, LineCounter, load_count_lines
from homeguard.storage.crypto import EmbeddingCipher
from homeguard.storage.db import Database

W = H = 1000
T0 = datetime(2026, 11, 1, 9, 0)
GATE = CountLine("cam", "gate", (0.2, 0.8), (0.8, 0.8), "left", ("person", "car"))  # left = up the image


def box(x, y):  # 40x100 px box with its bottom centre at normalised (x, y)
    return (x * W - 20, y * H - 100, x * W + 20, y * H)


def walk(counter, tid, cls, ys, start=T0):
    out = []
    for i, y in enumerate(ys):
        out += counter.update("cam", start + timedelta(seconds=i), W, H, [(tid, cls, box(0.5, y))])
    return out


def test_in_and_out_and_totals():
    c = LineCounter([GATE])
    assert [x.direction for x in walk(c, 1, "person", [0.9, 0.85, 0.75, 0.7])] == ["in"]
    assert [x.direction for x in walk(c, 2, "person", [0.7, 0.9])] == ["out"]
    walk(c, 3, "car", [0.95, 0.6])
    assert c.day_totals(T0.date()) == {("cam", "gate", "person"): {"in": 1, "out": 1},
                                        ("cam", "gate", "car"): {"in": 1, "out": 0}}


def test_jitter_and_other_classes_do_not_count():
    c = LineCounter([GATE])
    assert walk(c, 1, "person", [0.81, 0.79, 0.81, 0.79, 0.805]) == []   # on the line, inside the band
    assert walk(c, 2, "bicycle", [0.9, 0.7]) == []                      # not a counted class


def test_every_crossing_counts_no_cooldown():
    c = LineCounter([GATE])
    assert len(walk(c, 1, "person", [0.9, 0.7, 0.9, 0.7])) == 3        # in, out, in


def test_count_lines_from_zones_yaml(tmp_path):
    z = tmp_path / "zones.yaml"
    z.write_text("cameras:\n  cam:\n    lines:\n      gate: {a: [0, 0.5], b: [1, 0.5], in_side: left, count: [person]}\n"
                 "      fence: {a: [0, 0.2], b: [1, 0.2], in_side: left}\n")
    assert [ln.name for ln in load_count_lines(z)] == ["gate"]


def test_database_totals_and_daily_summary():
    db = Database(":memory:", EmbeddingCipher(Fernet.generate_key()))
    c = LineCounter([GATE])
    db.add_crossings(walk(c, 1, "person", [0.9, 0.7]) + walk(c, 2, "person", [0.9, 0.7]) + walk(c, 3, "person", [0.7, 0.9]))
    rows = {(r.class_name, r.direction): r.count for r in db.line_totals("2026-11-01")}
    assert rows == {("person", "in"): 2, ("person", "out"): 1}

    from homeguard.hub import EventHub
    transport = FakeTransport()
    hub = EventHub(SimpleNamespace(cfg=SimpleNamespace(daily_summary_at="21:00")), db, None, None)
    hub.bot = AlertBot(transport, db, 5)
    assert not hub.maybe_send_summary(datetime(2026, 11, 1, 20, 59))
    assert hub.maybe_send_summary(datetime(2026, 11, 1, 21, 0))
    assert not hub.maybe_send_summary(datetime(2026, 11, 1, 22, 0))     # once a day
    text = transport.sent[-1].text
    assert "cam / gate / person: IN 2" in text and "OUT 1" in text



def test_summary_mentions_the_review_list():
    db = Database(":memory:", EmbeddingCipher(Fernet.generate_key()))
    transport = FakeTransport()
    AlertBot(transport, db, 5).daily_summary("2026-11-03", [], {"high": 2, "review": 3})
    text = transport.sent[-1].text
    assert "Alerts: 2 high" in text and "3 detection(s) waiting for review" in text
