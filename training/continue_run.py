"""Continue a stopped YOLO training run in a NEW run folder, from its last full checkpoint, with a changed patience.

    uv run --no-sync python training/continue_run.py day_x960 day_x960_full --patience 100

Why a script: a run that was stopped by a budget has a stripped last.pt (no optimizer, epoch -1), so Ultralytics
cannot resume it. Its last_ok.pt (written by train_detector.py after every epoch) still has the optimizer, the EMA,
the epoch counter and the early-stopping state. This copies that checkpoint into a new run folder and changes only:
- the folder names inside the checkpoint (so the continued run writes into the new folder, not the old one);
- Ultralytics' patience (it is restored from the checkpoint on a resume, so the yaml cannot change it).
Everything else (data, recipe, learning-rate schedule position, seed) carries over. The old run is left untouched.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

from homeguard.config import data_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--patience", type=int, required=True)
    args = ap.parse_args()
    old, new = data_dir() / "runs" / "train" / args.old, data_dir() / "runs" / "train" / args.new
    if (new / "weights" / "last.pt").exists():
        print(f"{new} already prepared: nothing to do")
        return
    ckpt = torch.load(old / "weights" / "last_ok.pt", map_location="cpu", weights_only=False)
    if ckpt.get("optimizer") is None or ckpt.get("epoch", -1) < 0:
        raise SystemExit("last_ok.pt has no optimizer state: cannot continue")
    a = ckpt["train_args"]
    a["name"], a["save_dir"], a["patience"] = args.new, str(new), args.patience
    a["resume"] = a["model"] = str(new / "weights" / "last.pt")
    (new / "weights").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(old / "results.csv", new / "results.csv")  # Ultralytics appends the new epochs to it
    shutil.copyfile(old / "weights" / "best.pt", new / "weights" / "best.pt")  # best so far (epoch 1) stays comparable
    torch.save(ckpt, new / "weights" / "last.pt.tmp")
    (new / "weights" / "last.pt.tmp").rename(new / "weights" / "last.pt")
    (new / "CONTINUED_FROM").write_text(f"{old / 'weights' / 'last_ok.pt'} (epoch {ckpt['epoch'] + 1} done); patience -> {args.patience}\n")
    print(f"prepared {new}: continues after epoch {ckpt['epoch'] + 1}, patience {args.patience}")


if __name__ == "__main__":
    main()
