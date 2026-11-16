"""Download about an hour of PUBLIC surveillance footage from MEVA (CC BY 4.0) for false-alarm tests.

    uv run python training/download_meva.py            # 12 clips x 5 min -> ~/hg-data/datasets/meva/

MEVA (Multiview Extended Video with Activities, Kitware / IARPA DIVA) is ground-camera video of a
test facility (bus station, school, hospital, admin building, parking lots) with people and
vehicles moving around, recorded with consent under IRB approval, released under CC BY 4.0 on the
AWS Open Data bucket `mevadata-public-01` (no account, no agreement). Licence: docs/licenses.md.

Why MEVA and not VIRAT: VIRAT ground video needs a signed Data Set Protection Agreement
(docs/data_requests.md); MEVA does not.

Which clips: from two hours of one day (11:00 and 17:00), the first `--per-site` 5-minute clips of
each site whose file is at least 20 MB (the ~3 MB files are mostly blank IR/thermal streams).
The choice is made by sorted file name only, so it is the same on every machine and was fixed
before any pipeline result was seen. The list and the S3 ETags are written to clips.json.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from homeguard.config import CONFIG_DIR, data_dir, load_yaml

BUCKET = "https://mevadata-public-01.s3.amazonaws.com"
FOLDERS = ["drops-123-r13/2018-03-07/11/", "drops-123-r13/2018-03-07/17/"]
SITES = ("bus", "school", "hospital", "admin")


def list_folder(prefix: str) -> list[tuple[str, int, str]]:
    """(key, size, etag) of every file under the prefix (one S3 listing page is enough here)."""
    with urllib.request.urlopen(f"{BUCKET}/?list-type=2&prefix={prefix}") as r:
        text = r.read().decode()
    items = re.findall(r"<Key>(.*?)</Key>.*?<ETag>(.*?)</ETag><Size>(\d+)</Size>", text)
    return [(k, int(s), e.replace("&quot;", "").strip('"')) for k, e, s in items]


def choose(per_site: int) -> list[tuple[str, int, str]]:
    chosen = []
    for folder in FOLDERS:
        files = sorted(f for f in list_folder(folder) if f[0].endswith(".avi") and f[1] >= 20 * 2**20)
        for site in SITES:
            chosen += [f for f in files if f".{site}." in f[0]][:per_site]
    return chosen


def fetch_one(key: str, size: int, out: Path) -> None:
    target = out / Path(key).name
    if target.exists() and target.stat().st_size == size:
        return
    tmp = target.with_suffix(".part")
    urllib.request.urlretrieve(f"{BUCKET}/{key}", tmp)
    if tmp.stat().st_size != size:
        raise SystemExit(f"{key}: size {tmp.stat().st_size} != {size}")
    tmp.rename(target)


def fetch_all(clips: list[tuple[str, int]], out: Path) -> None:
    """Several at a time: S3 gives each connection a modest speed. Re-run to finish after an interruption."""
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda c: fetch_one(c[0], c[1], out), clips))
    print(f"{len(clips)} clips in {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-site", type=int, default=2, help="clips per site per hour folder (2 -> 16 clips)")
    parser.add_argument("--splits", action="store_true", help="also fetch every clip of configs/eval/meva_splits.yaml")
    parser.add_argument("--file", type=Path, help="fetch every clip listed in this split file (e.g. the clean final "
                        "set, configs/eval/meva_final_split.yaml: only when its one run is about to be made)")
    args = parser.parse_args()
    out = data_dir() / "datasets" / "meva"
    out.mkdir(parents=True, exist_ok=True)
    if args.file:
        listed = [c for v in load_yaml(args.file).values() for c in v]
        fetch_all([(c["key"], c["bytes"]) for c in listed], out)
        return
    if args.splits:
        split_clips = [c for v in load_yaml(CONFIG_DIR / "eval" / "meva_splits.yaml").values() for c in v]
        fetch_all([(c["key"], c["bytes"]) for c in split_clips], out)
        return
    clips = choose(args.per_site)
    for key, size, etag in clips:
        target = out / Path(key).name
        if target.exists() and target.stat().st_size == size:
            continue
        print(f"downloading {key} ({size / 2**20:.0f} MB)")
        tmp = target.with_suffix(".part")
        urllib.request.urlretrieve(f"{BUCKET}/{key}", tmp)
        if tmp.stat().st_size != size:
            raise SystemExit(f"{key}: size {tmp.stat().st_size} != {size}")
        tmp.rename(target)
    (out / "clips.json").write_text(json.dumps([{"key": k, "bytes": s, "etag": e} for k, s, e in clips], indent=1))
    print(f"{len(clips)} clips, {sum(s for _, s, _ in clips) / 2**30:.1f} GB in {out}")


if __name__ == "__main__":
    main()
