"""Remove secrets (bot tokens, RTSP passwords, keys) from existing log files, in place.

    uv run python scripts/scrub_logs.py                 # ~/hg-data/logs and ~/hg-data/events/*.jsonl
    uv run python scripts/scrub_logs.py --dry-run

Uses the same patterns as the live logging filter (homeguard.logging_setup.redact). Prints only
file names and counts, never the secrets themselves.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from homeguard.config import data_dir
from homeguard.logging_setup import redact

SUFFIXES = {".log", ".out", ".err", ".txt", ".json", ".jsonl"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    roots = [data_dir() / "logs", data_dir() / "events"]
    scanned = changed = 0
    for root in roots:
        for path in (p for p in root.rglob("*") if p.is_file() and p.suffix in SUFFIXES):
            scanned += 1
            text = path.read_text(encoding="utf-8", errors="replace")
            clean = redact(text)
            if clean != text:
                changed += 1
                print(f"{'would scrub' if args.dry_run else 'scrubbed'}: {path}")
                if not args.dry_run:
                    path.write_text(clean, encoding="utf-8")
    print(f"{scanned} files scanned, {changed} contained secrets")


if __name__ == "__main__":
    main()
