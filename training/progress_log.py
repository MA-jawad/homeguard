"""Keep docs/training_log.md up to date from long background jobs, and commit + push it.

Why: training runs last hours to days on a shared lab PC that can be shut down, and the Claude session that started
them can end (usage limit). Each job writes its own row (one per run name) after every epoch and at the end, so the
latest real numbers are always in Git, even if nobody is watching. Only this one file is committed by jobs
(`git commit -- docs/training_log.md`), so a job never commits someone's half-finished edits to other files.
"""

from __future__ import annotations

import fcntl
import logging
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
LOG_FILE = REPO / "docs" / "training_log.md"
HEADER = """# Training log (auto-written)

Written by the training jobs themselves (`training/progress_log.py`) after every epoch and at the end, then
committed and pushed, so a shutdown never loses a result. Machine: lab PC (RTX 2000 Ada 16 GB, shared with other
users) unless a row says otherwise. Val numbers are on the pre-registered val splits (`configs/eval/accuracy_splits.yaml`)
and are for selection only; test numbers are in `docs/metrics.md`.

| Run | Status | Epoch | Updated | Latest | Best so far | Notes |
|---|---|---|---|---|---|---|
"""


def _row(name: str, status: str, epoch: str, latest: str, best: str, notes: str) -> str:
    return f"| {name} | {status} | {epoch} | {datetime.now():%Y-%m-%d %H:%M} | {latest} | {best} | {notes} |"


def update(name: str, status: str, epoch: str = "", latest: str = "", best: str = "", notes: str = "",
           push: bool = True) -> None:
    """Replace (or add) the row for `name`, then commit and push the file. Never raises: a failed push must not
    kill a training run that has been going for two days."""
    if os.environ.get("HG_TRAINING_LOG") == "0":  # smoke tests: do not write or commit anything
        return
    lock_path = REPO / ".git" / "training_log.lock"
    try:
        with lock_path.open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # several jobs may finish at once
            text = LOG_FILE.read_text() if LOG_FILE.exists() else HEADER
            row = _row(name, status, epoch, latest, best, notes)
            pattern = re.compile(rf"^\| {re.escape(name)} \|.*$", re.M)
            text = pattern.sub(row, text) if pattern.search(text) else text.rstrip("\n") + "\n" + row + "\n"
            LOG_FILE.write_text(text)
            _commit(f"Training log: {name} {status} {epoch}".strip(), push)
    except Exception as exc:  # noqa: BLE001 - logging must never stop training
        log.warning("training log update failed: %s", exc)


def _commit(message: str, push: bool) -> None:
    rel = str(LOG_FILE.relative_to(REPO))
    for attempt in range(5):  # git's index.lock may be held by a commit happening in the same second
        add = subprocess.run(["git", "-C", str(REPO), "add", rel], capture_output=True, text=True)
        res = subprocess.run(["git", "-C", str(REPO), "commit", "-m",
                              message + "\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>", "--", rel],
                             capture_output=True, text=True)
        if add.returncode == 0 and (res.returncode == 0 or "nothing to commit" in res.stdout):
            break
        time.sleep(3 + 5 * attempt)
    if push:
        subprocess.run(["git", "-C", str(REPO), "push", "-q"], capture_output=True, text=True, timeout=120)
