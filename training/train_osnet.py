"""Fine-tune OSNet-AIN (body ReID) on public ReID data, resumable, with a held-out val split (accuracy batch).

    uv run --no-sync python training/train_osnet.py --name osnet_ain_market            # Market-1501 only
    uv run --no-sync python training/train_osnet.py --name osnet_ain_market_rp --randperson

Start: the MSMT17-trained osnet_ain_x1_0 already in use. Pre-registered split (configs/eval/accuracy_splits.yaml):
Market-1501 TRAIN identities with hash_pct(pid) < 10 are held out as VAL (query = one image per camera, gallery =
the rest), the other ~675 identities train. The official Market query/gallery and MEVID stay TEST.

Recipe (the OSNet papers' fine-tune, nothing searched): softmax with label smoothing + triplet (margin 0.3),
batches of 16 identities x 4 images, Adam lr 0.0015, cosine schedule, flip + random erasing + colour jitter,
classifier-only for the first 5 epochs (torchreid's fixbase, the usual transfer step),
256x128 crops. Every `--eval-every` epochs: val Rank-1/mAP, a checkpoint, MLflow, docs/training_log.md.
Re-running the same command resumes from the newest checkpoint. The best val-mAP epoch is copied to
<data>/weights/osnet/<name>.pth at the end.

RandPerson (synthetic people, no real faces or bodies) can be added as a second training source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
import progress_log

log = logging.getLogger("train_osnet")

MARKET = data_dir() / "datasets" / "market1501" / "Market-1501-v15.09.15"
NAME_RE = re.compile(r"^(-?\d+)_c(\d)")


def hash_pct(key: str) -> int:
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 100


def market_split() -> tuple[list, list, list]:
    """(train, val_query, val_gallery) as torchreid tuples (path, pid, camid) from Market's bounding_box_train."""
    by_pid: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for p in sorted((MARKET / "bounding_box_train").glob("*.jpg")):
        pid, cam = (int(x) for x in NAME_RE.match(p.name).groups())
        by_pid[pid].append((str(p), cam - 1))
    train_pids = sorted(p for p in by_pid if hash_pct(str(p)) >= 10)
    val_pids = sorted(p for p in by_pid if hash_pct(str(p)) < 10)
    relabel = {pid: i for i, pid in enumerate(train_pids)}
    train = [(path, relabel[pid], cam) for pid in train_pids for path, cam in by_pid[pid]]
    query, gallery = [], []
    for pid in val_pids:
        seen_cams: set[int] = set()
        for path, cam in by_pid[pid]:
            (gallery if cam in seen_cams else query).append((path, pid, cam))
            seen_cams.add(cam)
    log.info("Market train: %d ids / %d images; val: %d ids, %d query, %d gallery",
             len(train_pids), len(train), len(val_pids), len(query), len(gallery))
    return train, query, gallery


def randperson_items(offset: int) -> list:
    """RandPerson subset: file names <pid>_s<scene>_c<cam>_f<frame>.jpg (checked on download)."""
    root = data_dir() / "datasets" / "randperson" / "raw" / "randperson_subset" / "randperson_subset"
    files = sorted(root.rglob("*.jpg"))
    pids = sorted({int(f.name.split("_")[0]) for f in files})
    relabel = {p: offset + i for i, p in enumerate(pids)}
    cam_re = re.compile(r"_c(\d+)")
    items = [(str(f), relabel[int(f.name.split("_")[0])], int(cam_re.search(f.name).group(1))) for f in files]
    log.info("RandPerson: %d ids / %d images", len(pids), len(items))
    return items


def build(args):
    import torchreid
    from torchreid.data import ImageDataset

    train, query, gallery = market_split()
    if args.randperson:
        train += randperson_items(offset=max(t[1] for t in train) + 1)

    class Split(ImageDataset):
        def __init__(self, **kwargs):
            super().__init__(train, query, gallery, **kwargs)

    torchreid.data.register_image_dataset("hg_reid_split", Split)
    dm = torchreid.data.ImageDataManager(
        root=str(data_dir() / "datasets"), sources="hg_reid_split", targets="hg_reid_split",
        height=256, width=128, batch_size_train=64, batch_size_test=256, workers=8,
        transforms=["random_flip", "random_erase", "color_jitter"], train_sampler="RandomIdentitySampler",
        num_instances=4, norm_mean=[0.485, 0.456, 0.406], norm_std=[0.229, 0.224, 0.225])
    model = torchreid.models.build_model("osnet_ain_x1_0", num_classes=dm.num_train_pids, loss="triplet",
                                         pretrained=False).cuda()
    torchreid.utils.load_pretrained_weights(model, str(data_dir() / "weights" / "osnet" / "osnet_ain_x1_0_msmt17.pth"))
    optim = torchreid.optim.build_optimizer(model, optim="adam", lr=0.0015)
    sched = torchreid.optim.build_lr_scheduler(optim, lr_scheduler="cosine", max_epoch=args.epochs)
    engine = torchreid.engine.ImageTripletEngine(dm, model, optimizer=optim, scheduler=sched, margin=0.3,
                                                 weight_t=1.0, weight_x=1.0, label_smooth=True)
    return dm, model, optim, sched, engine


@torch.no_grad()
def val_metrics(engine) -> dict:
    """Rank-1 and mAP on the held-out val ids (cosine distance, like the live system)."""
    from torchreid.metrics import compute_distance_matrix, evaluate_rank

    engine.set_model_mode("eval")
    loaders = engine.test_loader["hg_reid_split"]

    def feats(loader):
        out, pids, cams = [], [], []
        for data in loader:
            imgs, pid, cam = data["img"].cuda(), data["pid"], data["camid"]
            out.append(torch.nn.functional.normalize(engine.model(imgs), dim=1).cpu())
            pids.extend(pid.tolist()), cams.extend(cam.tolist())
        return torch.cat(out), np.array(pids), np.array(cams)

    qf, qp, qc = feats(loaders["query"])
    gf, gp, gc = feats(loaders["gallery"])
    dist = compute_distance_matrix(qf, gf, metric="cosine").numpy()
    cmc, mAP = evaluate_rank(dist, qp, gp, qc, gc, max_rank=10)
    return {"val_rank1": float(cmc[0]), "val_map": float(mAP)}


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--randperson", action="store_true")
    args = ap.parse_args()
    out = data_dir() / "runs" / "reid" / args.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        log.info("already done: %s", (out / "DONE").read_text())
        return
    torch.manual_seed(0)
    np.random.seed(0)
    dm, model, optim, sched, engine = build(args)

    from torchreid.utils import resume_from_checkpoint

    start = 0
    ckpts = sorted(out.glob("model/model.pth.tar-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
    if ckpts:
        start = resume_from_checkpoint(str(ckpts[-1]), model, optim, sched)
        log.info("resumed from %s (epoch %d)", ckpts[-1].name, start)
    history_file = out / "history.json"
    history = json.loads(history_file.read_text()) if history_file.exists() else []

    import mlflow

    from mlflow_setup import start_run

    start_run(args.name, out, {"model": "osnet_ain_x1_0", "epochs": args.epochs, "randperson": args.randperson,
                               "lr": 0.0015, "loss": "softmax(ls)+triplet0.3", "batch": "16x4"})
    if not history:  # epoch 0 = the MSMT17 weights before fine-tuning, so "before vs after" uses the same val
        history.append({"epoch": 0, **val_metrics(engine)})
        history_file.write_text(json.dumps(history, indent=1))
    t0 = time.time()
    engine.max_epoch = args.epochs
    for epoch in range(start, args.epochs):
        engine.epoch = epoch
        # First 5 epochs: only the new classifier learns, so its random start cannot wreck the pretrained features.
        engine.train(print_freq=50, fixbase_epoch=5, open_layers=["classifier"])
        # A checkpoint after EVERY epoch (30 MB each): the 2026-11-11 shutdown hit at epoch 3 of a run that saved
        # only every 5th, so it had nothing to resume from. Val still runs every 5th epoch (it is the slow part).
        engine.save_model(epoch, 0.0, str(out))
        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            m = val_metrics(engine) | {"epoch": epoch + 1}
            history.append(m)
            history_file.write_text(json.dumps(history, indent=1))
            mlflow.log_metrics({k: v for k, v in m.items() if k != "epoch"}, step=epoch + 1)
            best = max(history, key=lambda h: h["val_map"])
            progress_log.update(args.name, "running", f"{epoch + 1}/{args.epochs}",
                                latest=f"val R1 {m['val_rank1']:.3f} mAP {m['val_map']:.3f}",
                                best=f"mAP {best['val_map']:.3f} @ ep {best['epoch']} (ep 0 = MSMT17 weights: "
                                     f"{history[0]['val_map']:.3f})",
                                notes=f"{(time.time() - t0) / 3600:.2f} h this session")
    best = max(history, key=lambda h: h["val_map"])
    dest = data_dir() / "weights" / "osnet" / f"{args.name}.pth"
    if best["epoch"] == 0:
        log.warning("fine-tuning never beat the starting weights on val; nothing exported")
    else:
        shutil.copy(out / "model" / f"model.pth.tar-{best['epoch']}", dest)
    mlflow.end_run()
    (out / "DONE").write_text(json.dumps({"best": best, "weights": str(dest) if best["epoch"] else None}) + "\n")
    progress_log.update(args.name, "done", f"{args.epochs}/{args.epochs}", best=json.dumps(best))


if __name__ == "__main__":
    main()
