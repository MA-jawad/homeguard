"""Fetch the public models HomeGuard needs before the first run, with retries and a plain error when it fails.

    uv run homeguard models            # the detector and pose model for the profile this machine picks

Why a separate step: on a fresh machine the first `homeguard run` used to download the models itself, through
Ultralytics (3 quick retries). When GitHub's release server answered 504 for a few minutes (it did on
2026-11-08 during the fresh-clone test), the run died with a 60-line traceback. Here a download is resumable
(.part file), tried from two official sources, retried with growing waits, checked by SHA-256, and a failure ends with one line that says what to do.

Only PUBLIC models are fetched (Ultralytics YOLO26, AGPL-3.0). Models trained on this project's datasets
(weights/actions/: fight GRU, fall GRU) are not distributed; without them fight and fall use the rules alone.
"""

from __future__ import annotations

import logging
import time
import urllib.error
from pathlib import Path

from homeguard.download import download, sha256

log = logging.getLogger(__name__)

# Where to get them, in order. Both are Ultralytics' own: the GitHub release (what Ultralytics itself uses) and the
# Ultralytics organisation on Hugging Face. On 2026-11-08 GitHub answered 504 for >30 min; the Hugging Face files
# were checked byte-identical (SHA-256 below) to the GitHub v8.4.0 ones.
SOURCES = ("https://github.com/ultralytics/assets/releases/download/v8.4.0/",
           "https://huggingface.co/Ultralytics/YOLO26/resolve/main/")

# SHA-256 of the official files, so a mirror can never hand us a different model.
KNOWN_SHA256 = {
    "yolo26n.pt": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
    "yolo26s.pt": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
    "yolo26m.pt": "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7",
    "yolo26n-pose.pt": "eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9",
    "yolo26s-pose.pt": "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646",
    # Accuracy profile (2026-11-10). From the Hugging Face copy; SHA-256 = the repo's LFS ids.
    "yolo26l.pt": "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26",
    "yolo26x.pt": "9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92",
    "yolo26m-pose.pt": "2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4",
    "yolo26l-pose.pt": "ad33da8a29ea5772318c4c980844e47b56792d2b63815ad4e8e09c078c7d1abf",
    "yolo26x-pose.pt": "08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d",
}


class ModelDownloadError(RuntimeError):
    pass


def needed(detector_model: str, pose_model: str | None) -> list[str]:
    """Public .pt files for this profile. Exports (.engine, OpenVINO, ONNX) are built from them locally."""
    names = [detector_model] + ([pose_model] if pose_model else [])
    return [n for n in dict.fromkeys(names) if n.endswith(".pt")]


def fetch(name: str, weights_dir: Path, retries: int = 3, first_wait_s: float = 5.0, sleep=time.sleep) -> Path:
    """Download one model into weights_dir unless it is there; every source is tried in each round.
    Raises ModelDownloadError with a readable message."""
    dest = weights_dir / name
    if dest.is_file():
        return dest
    wait, last = first_wait_s, None
    for attempt in range(1, retries + 1):
        for source in SOURCES:
            try:
                download(source + name, dest)
            except (urllib.error.URLError, OSError, TimeoutError) as e:  # HTTPError is a URLError
                last = e
                log.warning("%s from %s failed: %s", name, source.split("/")[2], e)
                continue
            want = KNOWN_SHA256.get(name)
            if want and sha256(dest) != want:
                dest.unlink()
                raise ModelDownloadError(f"{name} from {source} does not match the official file (SHA-256); deleted")
            return dest
        if attempt < retries:
            log.warning("%s: all sources failed; retry %d/%d in %.0f s", name, attempt, retries - 1, wait)
            sleep(wait)
            wait *= 2
    raise ModelDownloadError(
        f"could not download {name} ({last}). Usually the file servers are briefly down: run "
        f"`uv run homeguard models` again later (finished bytes are kept), or copy {name} from another machine "
        f"into {weights_dir}/")


def fetch_for_profile(profile, pose_model: str | None, weights_dir: Path, **kw) -> list[Path]:
    return [fetch(n, weights_dir, **kw) for n in needed(profile.detector.get("model", ""), pose_model)]
