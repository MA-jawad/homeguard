"""Pre-register the FRESH held-out MEVA set (2026-11-08) before any of its footage is downloaded or looked at.

    uv run python training/make_meva_fresh_split.py      # adds "fresh" to configs/eval/meva_splits.yaml

The old test split was spent in the 2026-11-06 batch (its numbers were looked at, and a bug it showed was fixed),
so the fixed system is measured once more on days nobody has seen: 2018-03-09, 03-11, 03-12 and 03-13.
Rule, from S3 file names and sizes only (no frames, no annotations, no results):
- cameras that already have zones in configs/eval/meva_zones.yaml (drawn before any run on them), so no zone is
  drawn after seeing fresh footage;
- per day and camera, the files of at least 20 MB (smaller ones are mostly blank IR streams), in name order, and
  of those the MIDDLE one (so not always the first morning clip).
The system was frozen at commit 370e805 before this file was written. Nothing is tuned on "fresh" afterwards.
"""

from __future__ import annotations

import re
import sys

import yaml

from homeguard.config import CONFIG_DIR, load_yaml

sys.path.insert(0, str(CONFIG_DIR.parent / "training"))
from make_meva_splits import videos  # noqa: E402  (same S3 listing code as the first split)

FRESH_DAYS = ("2018-03-09", "2018-03-11", "2018-03-12", "2018-03-13")


def main() -> None:
    zoned = sorted(load_yaml(CONFIG_DIR / "eval" / "meva_zones.yaml")["cameras"])
    chosen = []
    for day in FRESH_DAYS:
        vids = videos(day)
        for cam in zoned:
            stems = sorted(s for s, (_, size) in vids.items() if s.endswith("." + cam) and size >= 20 * 2**20)
            if stems:
                s = stems[len(stems) // 2]
                chosen.append({"stem": s, "key": vids[s][0], "bytes": vids[s][1]})
    path = CONFIG_DIR / "eval" / "meva_splits.yaml"
    text = path.read_text()
    text = re.sub(r"\n# FRESH.*", "", text, flags=re.S).rstrip() + "\n"
    text += ("# FRESH held-out set, pre-registered 2026-11-08 by training/make_meva_fresh_split.py with the system frozen\n"
             "# at 370e805. Run ONCE, never tuned on.\n") + yaml.safe_dump({"fresh": chosen}, sort_keys=False)
    path.write_text(text)
    print(len(chosen), "clips", f"{sum(c['bytes'] for c in chosen) / 2**30:.1f} GB",
          sorted({c['stem'].split('.')[-1] for c in chosen}), sorted({c['stem'][:10] for c in chosen}))


if __name__ == "__main__":
    main()
