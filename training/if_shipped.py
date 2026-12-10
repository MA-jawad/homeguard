"""Run a command only if a detector fine-tune shipped (its decide step chose "finetuned"); otherwise do nothing.

    uv run --no-sync python training/if_shipped.py day_x960_full -- uv run --no-sync python scripts/eval_tracking.py ...

Why: the follow-up evaluations (tracking, line counting, event replay) only mean something when the accuracy profile's
detector changed. If the stock detector stayed, their 2026-11-15/16 results are still the current ones, and re-running
them would only spend GPU hours. The decision file is written by training/decide_day.py <run>.
"""

from __future__ import annotations

import json
import subprocess
import sys

from homeguard.config import data_dir


def shipped(run: str) -> bool:
    decision = data_dir() / "runs" / "train" / run / "decision.json"
    if not decision.exists():
        raise SystemExit(f"no decision for {run} yet ({decision}): run training/decide_day.py {run} first")
    return json.loads(decision.read_text())["ships"] == "finetuned"


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] != "--":
        raise SystemExit(__doc__)
    run, cmd = argv[0], argv[2:]
    if not shipped(run):
        print(f"{run}: the fine-tune did not ship; skipped: {' '.join(cmd)}")
        return 0
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
