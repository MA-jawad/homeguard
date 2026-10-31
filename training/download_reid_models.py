"""Download pretrained OSNet person ReID weights from the author's Hugging Face repo.

Stored in ~/hg-data/weights/osnet/ (override with HG_DATA_DIR), never in the repo.
Source: huggingface.co/kaiyangzhou/osnet (Kaiyang Zhou, author of OSNet and torchreid; MIT licence).

We use the weights trained on MSMT17 ("combineall": all of MSMT17's 4,101 people), NOT on
Market-1501. Evaluating them on Market-1501 is therefore a cross-domain test (new cameras, new
place, new people), which is closer to what happens at home than a same-dataset score.
No DukeMTMC-trained weights are used (that dataset was withdrawn over privacy).

    uv run python training/download_reid_models.py
"""

from __future__ import annotations

import logging
import sys

from homeguard.config import data_dir
from homeguard.download import download, sha256
from homeguard.logging_setup import setup_logging

log = logging.getLogger("download_reid_models")

BASE = "https://huggingface.co/kaiyangzhou/osnet/resolve/main/"
# local name -> (file in the repo, sha256 from the repo's Git LFS listing)
FILES = {
    "osnet_x1_0_msmt17.pth": (
        "osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth",
        "48df972f72887b95"),
    "osnet_x0_25_msmt17.pth": (
        "osnet_x0_25_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth",
        "cf55163d78fc44c6"),
    "osnet_ain_x1_0_msmt17.pth": (
        "osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth",
        "8a07e8da38946f7c"),
}


def main() -> int:
    setup_logging(log_file=data_dir() / "logs" / "download_reid_models.log")
    target = data_dir() / "weights" / "osnet"
    for local, (remote, sha_prefix) in FILES.items():
        dest = target / local
        try:
            download(BASE + remote, dest)
        except Exception as e:
            log.error("download of %s failed: %s", remote, e)
            return 1
        digest = sha256(dest)
        if not digest.startswith(sha_prefix):
            log.error("%s: sha256 %s does not start with %s; deleting", local, digest, sha_prefix)
            dest.unlink()
            return 1
        log.info("%s ok (sha256 %s)", local, digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
