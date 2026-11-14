"""Train (or resume) one YOLO26 detector job described by a yaml in configs/train/.

    uv run --group train python training/train_detector.py configs/train/day_l960.yaml

Built for multi-day runs on a shared PC that may be switched off:
- RESUMABLE: if <data>/runs/train/<name>/weights/last.pt exists and the run has not finished, it resumes from it
  (Ultralytics restores optimizer, schedule and epoch). Running the same command again is always safe.
- MLFLOW: one MLflow run per job, kept across resumes (its id is stored next to the weights), tracking store in
  <data>/mlruns. Every epoch's losses and val metrics are logged with the epoch as step.
- PROGRESS: after every epoch the job writes its row in docs/training_log.md and commits + pushes it.
- DONE MARKER: <run>/DONE is written when training ends (finished or early-stopped), so a job queue skips it.
- SHARED GPU: the batch size is chosen at every (re)start from the VRAM that is free right then (`batch_needs_gb`,
  `fallback_batch` in the yaml), so the job fits next to someone else's process instead of crashing or evicting it.
- SAFE CHECKPOINT: after every epoch last.pt is copied to last_ok.pt (written fully, then renamed). If a shutdown
  cuts last.pt in half, the next start resumes from last_ok.pt.
- TAIL: one plain line every few minutes in <data>/logs/progress_<name>.log (`tail -f` it; the job log is full of
  progress-bar characters).

The yaml holds Ultralytics train() arguments under `train:` plus `name`, `model` (start weights) and `notes`.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import shutil
import time
import zipfile
from pathlib import Path

import yaml

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
import progress_log
from mlflow_setup import start_run

log = logging.getLogger("train_detector")


def run_dir(name: str) -> Path:
    return data_dir() / "runs" / "train" / name


def checkpoint_ok(path: Path) -> bool:
    """A .pt file is a zip: check every member's checksum, which catches a file cut short by a shutdown."""
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


def keep_safe_copy(last: Path) -> None:
    """Copy last.pt to last_ok.pt without ever leaving a half-written last_ok.pt: write a temp file, flush it to
    disk, then rename (a rename is all-or-nothing)."""
    tmp = last.with_name("last_ok.pt.tmp")
    shutil.copyfile(last, tmp)
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, last.with_name("last_ok.pt"))


def progress_line(epoch: int, epochs: int, batches: int, total: int, speed: float, losses: dict) -> str:
    """One line for the tail-able progress file. `losses` is Ultralytics' running mean per loss (name -> tensor)."""
    left_h = (total - batches) / max(speed, 1e-9) / 3600
    loss_text = " ".join(f"{name} {float(value):.3f}" for name, value in losses.items())
    return (f"epoch {epoch}/{epochs}  batch {batches}/{total} ({100 * batches / total:.0f} %)  "
            f"{speed:.2f} it/s  epoch ends in ~{left_h:.1f} h  {loss_text}")


def best_so_far(results_csv: Path, epoch: int, value: float) -> tuple[float, int]:
    """(best val mAP50-95, its epoch) over every epoch in Ultralytics' results.csv and the epoch just finished."""
    rows = {epoch: value}
    if results_csv.exists():
        with results_csv.open() as f:
            for row in csv.DictReader(f):
                row = {k.strip(): v for k, v in row.items()}
                rows.setdefault(int(float(row["epoch"])), float(row["metrics/mAP50-95(B)"]))
    at = max(rows, key=lambda e: rows[e])
    return rows[at], at


def pick_batch(cfg: dict) -> tuple[int, str]:
    """The batch size for this session and the reason, from the VRAM free right now (the GPU is shared).

    `batch_needs_gb` is the measured need of the yaml's batch size. With less free memory we use `fallback_batch`.
    `reserve_gb` is room left for another user's process that comes and goes (it may be unloaded at the moment we
    start and want its memory back an hour later). Gradients are accumulated to the same nominal batch of 64 either
    way, so the learning-rate recipe is unchanged; only the batch-norm statistics see fewer images at once."""
    want = int(cfg["train"]["batch"])
    needs, fallback = cfg.get("batch_needs_gb"), cfg.get("fallback_batch")
    if needs is None or fallback is None:
        return want, "fixed in the yaml"
    reserve = float(cfg.get("reserve_gb", 0))
    import torch

    if not torch.cuda.is_available():
        return want, "no GPU seen"
    free_gb = torch.cuda.mem_get_info()[0] / 1e9
    if free_gb >= needs + reserve:
        return want, f"{free_gb:.1f} GB VRAM free >= {needs} GB needed + {reserve:g} GB reserved"
    return int(fallback), (f"{free_gb:.1f} GB VRAM free, batch {want} needs {needs} GB + {reserve:g} GB reserved "
                           f"for other users: GPU shared")


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    name = cfg["name"]
    data = Path(cfg["train"]["data"])
    cfg["train"]["data"] = str(data if data.is_absolute() else data_dir() / data)  # no hard-coded home paths
    out = run_dir(name)
    if (out / "DONE").exists():
        log.info("%s already finished: %s", name, (out / "DONE").read_text().strip())
        return

    # Ultralytics' own MLflow hook would open a new MLflow run on every resume; we log ourselves instead.
    # Fewer fragmented blocks: batch 6 at 960 reserves ~14.8 of 16 GB, and the GPU is shared.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from ultralytics import YOLO, settings

    settings.update({"mlflow": False, "tensorboard": False, "wandb": False})
    import mlflow

    last = out / "weights" / "last.pt"
    safe = last.with_name("last_ok.pt")
    if last.exists() and not checkpoint_ok(last) and safe.exists():
        log.warning("last.pt is damaged (cut by a shutdown?): resuming from last_ok.pt, one epoch older at most")
        shutil.copyfile(safe, last)
    resuming = last.exists()
    batch, batch_why = pick_batch(cfg)
    log.info("batch %d: %s", batch, batch_why)
    progress_file = data_dir() / "logs" / f"progress_{name}.log"
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    tick = {"batches": 0, "last_time": time.time(), "last_batches": 0}

    def say(line: str) -> None:
        with progress_file.open("a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M')}  {line}\n")
    model = YOLO(str(last) if resuming else str(data_dir() / "weights" / cfg["model"]))
    best_fitness = {"value": None, "epoch": None}
    started = time.time()

    def on_fit_epoch_end(trainer) -> None:
        # Logging must never stop a multi-day run (a first version crashed here after epoch 1 and the job resumed).
        try:
            log_epoch(trainer)
        except Exception as exc:  # noqa: BLE001
            log.warning("epoch logging failed: %s", exc)

    def log_epoch(trainer) -> None:
        epoch = trainer.epoch + 1
        metrics = {k.replace("(B)", "").replace("/", "_"): float(v) for k, v in trainer.metrics.items()}
        losses = {k.replace("/", "_"): float(v) for k, v in trainer.label_loss_items(trainer.tloss, prefix="train").items()}
        mlflow.log_metrics(metrics | losses | {"lr": float(trainer.optimizer.param_groups[0]["lr"])}, step=epoch)
        m = metrics.get("metrics_mAP50-95", float("nan"))
        # Best over the WHOLE run, from results.csv plus this epoch: a counter kept in memory only knows the epochs
        # since the last restart (after the 2026-11-14 restart the log said "best @ ep 3" while epoch 1 was better).
        value, at = best_so_far(out / "results.csv", epoch, m)
        best_fitness.update(value=value, epoch=at)
        hours = (time.time() - started) / 3600
        progress_log.update(
            name, "running", f"{epoch}/{trainer.epochs}",
            latest=f"val mAP50-95 {m:.4f}", best=f"val mAP50-95 {best_fitness['value']:.4f} @ ep {best_fitness['epoch']}",
            notes=f"{cfg.get('notes', '')}; batch {batch} ({hours:.1f} h this session)")

    def on_train_epoch_start(trainer) -> None:
        tick.update(batches=0, last_time=time.time(), last_batches=0)

    def on_train_batch_end(trainer) -> None:
        # One readable line every 5 minutes: where we are, how fast, and when this epoch should end.
        tick["batches"] += 1
        now = time.time()
        if now - tick["last_time"] < 300:
            return
        try:
            total = len(trainer.train_loader)
            speed = (tick["batches"] - tick["last_batches"]) / (now - tick["last_time"])
            say(progress_line(trainer.epoch + 1, trainer.epochs, tick["batches"], total, speed, trainer.tloss))
        except Exception as exc:  # noqa: BLE001 - a progress line must never stop training
            log.warning("progress line failed: %s", exc)
        tick.update(last_time=now, last_batches=tick["batches"])

    def on_model_save(trainer) -> None:
        try:
            keep_safe_copy(trainer.last)
            say(f"epoch {trainer.epoch + 1}/{trainer.epochs} checkpoint saved (last.pt + last_ok.pt), "
                f"val mAP50-95 {float(trainer.metrics.get('metrics/mAP50-95(B)', float('nan'))):.4f}, "
                f"best fitness {float(trainer.best_fitness or 0):.4f}")
        except Exception as exc:  # noqa: BLE001
            log.warning("safe checkpoint copy failed: %s", exc)

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    model.add_callback("on_train_epoch_start", on_train_epoch_start)
    model.add_callback("on_train_batch_end", on_train_batch_end)
    model.add_callback("on_model_save", on_model_save)
    with start_run(name, out, cfg["train"] | {"start_model": cfg["model"]}):
        progress_log.update(name, "resumed" if resuming else "started",
                            notes=f"{cfg.get('notes', '')}; batch {batch} ({batch_why})")
        say(f"{'resumed' if resuming else 'started'} {name}, batch {batch}: {batch_why}")
        if resuming:
            log.info("resuming %s from %s", name, last)
            model.train(resume=True, batch=batch)  # Ultralytics lets a resume change the batch size, little else
        else:
            model.train(**(cfg["train"] | {"batch": batch}), project=str(out.parent), name=name, exist_ok=True)
        best = out / "weights" / "best.pt"
        mlflow.log_metric("train_hours_last_session", (time.time() - started) / 3600)
        results_csv = out / "results.csv"
        if results_csv.exists():
            mlflow.log_artifact(str(results_csv))
    summary = {"finished": time.strftime("%Y-%m-%d %H:%M"), "best": str(best),
               "best_fitness": best_fitness, "epochs_csv": str(results_csv)}
    (out / "DONE").write_text(json.dumps(summary) + "\n")
    say(f"DONE {name}: {summary}")
    progress_log.update(name, "done", notes=f"best.pt at {best_fitness}")


if __name__ == "__main__":
    main()
