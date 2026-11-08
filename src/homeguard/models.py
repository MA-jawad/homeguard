"""Fetch the public models HomeGuard needs before the first run, with retries and a plain error when it fails.

    uv run homeguard models            # the detector and pose model for the profile this machine picks

Why a separate step: on a fresh machine the first `homeguard run` used to download the models itself, through
Ultralytics (3 quick retries). When GitHub's release server answered 504 for a few minutes (it did on
2026-11-08 during the fresh-clone test), the run died with a 60-line traceback. Here a download is resumable
(.part file), retried with growing waits, and a failure ends with one line that says what to do.

Only PUBLIC models are fetched (Ultralytics YOLO26, AGPL-3.0). Models trained on this project's datasets
(weights/actions/: fight GRU, fall GRU) are not distributed; without them fight and fall use the rules alone.
"""

from __future__ import annotations

import logging
import time
import urllib.error
from pathlib import Path

from homeguard.download import download

log = logging.getLogger(__name__)

ULTRALYTICS_ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"


class ModelDownloadError(RuntimeError):
    pass


def needed(detector_model: str, pose_model: str | None) -> list[str]:
    """Public .pt files for this profile. Exports (.engine, OpenVINO, ONNX) are built from them locally."""
    names = [detector_model] + ([pose_model] if pose_model else [])
    return [n for n in dict.fromkeys(names) if n.endswith(".pt")]


def fetch(name: str, weights_dir: Path, retries: int = 5, first_wait_s: float = 5.0, sleep=time.sleep) -> Path:
    """Download one model into weights_dir unless it is there. Raises ModelDownloadError with a readable message."""
    dest = weights_dir / name
    if dest.is_file():
        return dest
    wait, last = first_wait_s, None
    for attempt in range(1, retries + 1):
        try:
            download(ULTRALYTICS_ASSETS + name, dest)
            return dest
        except (urllib.error.URLError, OSError, TimeoutError) as e:  # HTTPError is a URLError
            last = e
            if attempt < retries:
                log.warning("%s: download failed (%s); retry %d/%d in %.0f s", name, e, attempt, retries - 1, wait)
                sleep(wait)
                wait *= 2
    raise ModelDownloadError(
        f"could not download {name} ({last}). Usually GitHub's file server is briefly down: run "
        f"`uv run homeguard models` again later (finished bytes are kept), or copy {name} from another machine "
        f"into {weights_dir}/")


def fetch_for_profile(profile, pose_model: str | None, weights_dir: Path, **kw) -> list[Path]:
    return [fetch(n, weights_dir, **kw) for n in needed(profile.detector.get("model", ""), pose_model)]
