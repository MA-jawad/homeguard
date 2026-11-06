"""Fix the MEVA dev / test split BEFORE any rule is changed, and write it to configs/eval/meva_splits.yaml.

    uv run python training/make_meva_splits.py

Split by day AND camera, so a number from a test split comes from footage no rule was tuned on:
- dev: everything recorded on 2018-03-07. That is the 16 clips already hand-checked, plus annotated clips
  of cameras with many sit / pick-up labels. All tuning and looking at frames happens here.
- test_unseen: 2018-03-15, cameras that appear NOWHERE in dev.
- test_seen_cameras: 2018-03-15, cameras that also appear in dev (same chairs, other people and times).
  Harder for the sit-vs-crouch problem, but not independent of the scene: reported separately.
Clips are taken in sorted name order from the annotated ones that have video, so the choice involves
no looking at pipeline results.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

import yaml

from homeguard.config import REPO_ROOT, data_dir

BUCKET = "https://mevadata-public-01.s3.amazonaws.com"
DEV_DAY, TEST_DAY = "2018-03-07", "2018-03-15"
DEV_EXTRA = {"G331": 5, "G508": 4, "G341": 4, "G506": 5}
TEST_UNSEEN = {"G421": 4, "G638": 3, "G339": 3, "G424": 2, "G505": 2, "G336": 2, "G328": 2}
TEST_SEEN = {"G331": 2, "G508": 3, "G341": 3, "G436": 3, "G340": 3}
ANNOTATIONS = data_dir() / "datasets" / "meva_annotations" / "repo" / "annotation"


def videos(day: str) -> dict[str, tuple[str, int]]:
    """stem -> (S3 key, bytes) of every .avi of one day."""
    out, token = {}, ""
    while True:
        url = f"{BUCKET}/?list-type=2&prefix=drops-123-r13/{day}/" + (f"&continuation-token={urllib.request.quote(token)}" if token else "")
        text = urllib.request.urlopen(url).read().decode()
        for key, size in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", text):
            if key.endswith(".avi"):
                out[Path(key).name.split(".r13")[0]] = (key, int(size))
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", text)
        if not m:
            return out
        token = m.group(1)


def annotated(day: str) -> list[str]:
    return sorted({p.name.split(".activities")[0] for p in ANNOTATIONS.rglob(f"{day}.*.activities.yml")})


def pick(day: str, want: dict[str, int], exclude: set[str]) -> list[dict]:
    vids, chosen = videos(day), []
    for cam, n in want.items():
        stems = [s for s in annotated(day) if s.endswith("." + cam) and s in vids and s not in exclude
                 and vids[s][1] >= 20 * 2**20]
        chosen += [{"stem": s, "key": vids[s][0], "bytes": vids[s][1]} for s in stems[:n]]
    return chosen


def main() -> None:
    meva = data_dir() / "datasets" / "meva"
    seen = [{"stem": Path(c["key"]).name.split(".r13")[0], "key": c["key"], "bytes": c["bytes"]}
            for c in json.loads((meva / "clips.json").read_text())]
    splits = {"dev_seen": seen,
              "dev_labelled": pick(DEV_DAY, DEV_EXTRA, {c["stem"] for c in seen}),
              "test_unseen": pick(TEST_DAY, TEST_UNSEEN, set()),
              "test_seen_cameras": pick(TEST_DAY, TEST_SEEN, set())}
    dev_cams = {c["stem"].split(".")[-1] for k in ("dev_seen", "dev_labelled") for c in splits[k]}
    unseen_cams = {c["stem"].split(".")[-1] for c in splits["test_unseen"]}
    assert not dev_cams & unseen_cams, dev_cams & unseen_cams
    head = "# MEVA split, fixed 2026-11-06 before any rule change (training/make_meva_splits.py). Never tune on test_*.\n"
    (REPO_ROOT / "configs" / "eval" / "meva_splits.yaml").write_text(head + yaml.safe_dump(splits, sort_keys=False))
    for k, v in splits.items():
        print(k, len(v), "clips", f"{sum(c['bytes'] for c in v) / 2**30:.1f} GB", sorted({c["stem"].split(".")[-1] for c in v}))


if __name__ == "__main__":
    main()
