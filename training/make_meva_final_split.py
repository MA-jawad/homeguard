"""Pre-register the FINAL clean MEVA test set (2026-11-15) before any of its footage is downloaded or looked at.

    uv run --no-sync python training/make_meva_final_split.py      # writes configs/eval/meva_final_split.yaml

Every MEVA split used so far (dev 2018-03-07, test 2018-03-15, fresh 03-09/11/12/13) has been looked at, some of
them many times. The public bucket holds two more recording days that this project never downloaded, ran or opened:
2018-03-05 and 2018-03-14. They are reserved here for ONE run of the finished system, for the final report.
Rule, from S3 file names and sizes only (no frames, no annotations, no results):
- the 15 cameras that already have zones in configs/eval/meva_zones.yaml (drawn before any run on them), so no
  zone is drawn after seeing this footage;
- per day and camera, the files of at least 20 MB (smaller ones are mostly blank IR streams), in name order, and
  of those the ones at 1/5, 2/5, 3/5 and 4/5 of the list (four clips spread over the day; fewer if the camera has
  fewer files).
How the "four" was chosen, from file COUNTS only: 2018-03-14 turned out to hold a single video file, so the set is
in practice one day, 2018-03-05 (14 zoned cameras with 8 to 30 files each; G638 has none). Two clips per camera gave
2.4 h, less than the 4-5 h asked for; four give about 4.7 h. No frame was downloaded or seen for this choice.
The list lives in its OWN file, not in meva_splits.yaml, so that no existing script can run on it by a split name;
tests/test_meva_final_split.py checks that it shares no clip and no day with the used splits.
Nothing is downloaded by this script. Until the final report: do not download, cache, replay or look at these clips.
"""

from __future__ import annotations

import sys
from datetime import datetime

import yaml

from homeguard.config import CONFIG_DIR, load_yaml

sys.path.insert(0, str(CONFIG_DIR.parent / "training"))
from make_meva_splits import videos  # noqa: E402  (same S3 listing code as the other splits)

FINAL_DAYS = ("2018-03-05", "2018-03-14")
OUT = CONFIG_DIR / "eval" / "meva_final_split.yaml"


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT.name} already exists: the final set is registered once and not redrawn")
    zoned = sorted(load_yaml(CONFIG_DIR / "eval" / "meva_zones.yaml")["cameras"])
    chosen = []
    for day in FINAL_DAYS:
        vids = videos(day)
        for cam in zoned:
            stems = sorted(s for s, (_, size) in vids.items() if s.endswith("." + cam) and size >= 20 * 2**20)
            for i in sorted({len(stems) * k // 5 for k in (1, 2, 3, 4)}) if stems else []:
                chosen.append({"stem": stems[i], "key": vids[stems[i]][0], "bytes": vids[stems[i]][1]})
    header = (f"# FINAL clean MEVA test set, pre-registered {datetime.now():%Y-%m-%d %H:%M} by training/make_meva_final_split.py\n"
              "# from S3 file names and sizes only. NOT downloaded, NOT run, NOT looked at. For ONE run of the finished\n"
              "# system in the final report; never tuned on. Days: " + ", ".join(FINAL_DAYS) + " (never used before).\n")
    OUT.write_text(header + yaml.safe_dump({"final": chosen}, sort_keys=False))
    print(len(chosen), "clips", f"{sum(c['bytes'] for c in chosen) / 2**30:.1f} GB to download later",
          "cameras", sorted({c['stem'].split('.')[-1] for c in chosen}),
          {d: sum(c['stem'].startswith(d) for c in chosen) for d in FINAL_DAYS})


if __name__ == "__main__":
    main()
