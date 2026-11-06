"""Who gets told what. One table, so the promise to the owner is easy to read and to test.

    HIGH   -> instant Telegram alert (a person may need to act now)
    LOW    -> daily digest only (one line per rule in the evening summary, nothing during the day)
    REVIEW -> dashboard only (weak detector: the fight model; the digest only says how many wait)

Every event is stored and visible on the dashboard, whatever its route. Why LOW is not a notification:
on 1.33 h of normal public footage, "person in the driveway by day" and "loitering" gave 44 pings
per hour (docs/metrics.md, false alarm budget), and a phone that pings all day gets muted.
An unknown severity counts as HIGH: better one needless alert than a silent one.
"""

from __future__ import annotations

INSTANT, DIGEST, DASHBOARD = "instant", "digest", "dashboard"
ROUTES = {"high": INSTANT, "low": DIGEST, "review": DASHBOARD}


def route(severity: str) -> str:
    return ROUTES.get(severity, INSTANT)
