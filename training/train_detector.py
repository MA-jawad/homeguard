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
- BUDGET (optional `budget:` in the yaml): a cap on total epochs, a wall-clock deadline and a patience, checked by
  this script after every epoch and at every start. Ultralytics' own early stopping cannot be changed on a resume
  (its counter and patience are restored from the checkpoint), and a deadline is not something it knows.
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
from datetime import datetime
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
    rows = read_epochs(results_csv) | {epoch: value}
    at = max(rows, key=lambda e: rows[e])
    return rows[at], at


def read_epochs(results_csv: Path) -> dict[int, float]:
    """epoch -> val mAP50-95 for every finished epoch (Ultralytics' results.csv; it survives restarts)."""
    rows: dict[int, float] = {}
    if results_csv.exists():
        with results_csv.open() as f:
            for row in csv.DictReader(f):
                row = {k.strip(): v for k, v in row.items()}
                rows[int(float(row["epoch"]))] = float(row["metrics/mAP50-95(B)"])
    return rows


def budget_reached(epochs: dict[int, float], budget: dict | None, now: datetime, epoch_seconds: float) -> str | None:
    """Why training must stop now, or None to go on. `epochs` = finished epochs (number -> val mAP50-95).

    Three limits, whichever comes first: a total number of epochs, no better epoch for `patience` epochs, and a
    deadline. For the deadline we do not START an epoch that cannot finish in time (`epoch_seconds` = how long the
    last one took), because an unfinished epoch is worth nothing."""
    if not budget or not epochs:
        return None
    done, best = max(epochs), max(epochs, key=lambda e: epochs[e])
    if done >= budget.get("max_epochs", float("inf")):
        return f"budget: {done} of {budget['max_epochs']} epochs done"
    if done - best >= budget.get("patience", float("inf")):
        return f"budget: no better epoch for {done - best} epochs (best is epoch {best}, patience {budget['patience']})"
    if budget.get("deadline"):
        deadline = datetime.fromisoformat(str(budget["deadline"]))
        if now.timestamp() + epoch_seconds > deadline.timestamp():
            return f"budget: the next epoch (~{epoch_seconds / 3600:.1f} h) would end after the deadline {deadline:%Y-%m-%d %H:%M}"
    return None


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
    stop_reason = {"why": "training ended (all epochs, or Ultralytics' early stopping)"}
    started = time.time()

    budget = cfg.get("budget")
    results_csv = out / "results.csv"

    def finish(reason: str) -> None:
        rows = read_epochs(results_csv)
        best_epoch = max(rows, key=lambda e: rows[e]) if rows else None
        summary = {"finished": time.strftime("%Y-%m-%d %H:%M"), "best": str(out / "weights" / "best.pt"),
                   "best_fitness": {"value": rows.get(best_epoch), "epoch": best_epoch}, "epochs_done": max(rows, default=0),
                   "stopped_because": reason, "epochs_csv": str(results_csv)}
        (out / "DONE").write_text(json.dumps(summary) + "\n")
        say(f"DONE {name}: {summary}")
        progress_log.update(name, "done", f"{summary['epochs_done']}/{cfg['train']['epochs']}",
                            best=f"val mAP50-95 {rows.get(best_epoch, float('nan')):.4f} @ ep {best_epoch}",
                            notes=f"{cfg.get('notes', '')}; stopped: {reason}")

    # The budget may already be used up when the job (re)starts, e.g. patience reached at the last checkpoint.
    if resuming and (why := budget_reached(read_epochs(results_csv), budget, datetime.now(), 0.0)):
        log.info("%s: nothing more to train: %s", name, why)
        finish(why)
        return

    def on_fit_epoch_end(trainer) -> None:
        # Ultralytics calls this once more at the very end, after re-validating best.pt, with the epoch number raised
        # by one. That is not an epoch (on 2026-11-15 it was logged as "epoch 5" with the numbers of the epoch-1
        # weights). A real epoch has just written its row to results.csv; the extra call has no row.
        if trainer.epoch + 1 not in read_epochs(results_csv):
            return
        # Logging must never stop a multi-day run (a first version crashed here after epoch 1 and the job resumed).
        try:
            log_epoch(trainer)
        except Exception as exc:  # noqa: BLE001
            log.warning("epoch logging failed: %s", exc)
        # Ultralytics breaks out of its epoch loop right after this callback when trainer.stop is set; the
        # checkpoint of this epoch is already saved.
        try:
            rows = read_epochs(results_csv) | {trainer.epoch + 1: float(trainer.fitness)}
            why = budget_reached(rows, budget, datetime.now(), float(trainer.epoch_time))
        except Exception as exc:  # noqa: BLE001 - if the check itself breaks, train on; the next start checks again
            log.warning("budget check failed: %s", exc)
            return
        # A PAUSE file (training/gpu_pause.py) frees the GPU for another job: stop now, while this epoch's
        # checkpoint is saved and before Ultralytics' end-of-training step strips the optimizer from last.pt.
        if (data_dir() / "runs" / "queue" / f"PAUSE_{name}").exists():
            say(f"paused after epoch {trainer.epoch + 1} (PAUSE_{name}); resumes when the file is removed")
            log.info("paused after epoch %d", trainer.epoch + 1)
            mlflow.end_run()
            os._exit(75)  # run_queue.PAUSED; os._exit: no clean-up that could touch the checkpoint
        if why:
            log.info("stopping after epoch %d: %s", trainer.epoch + 1, why)
            say(f"stopping after epoch {trainer.epoch + 1}: {why}")
            stop_reason["why"] = why
            trainer.stop = True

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
        mlflow.log_metric("train_hours_last_session", (time.time() - started) / 3600)
        if results_csv.exists():
            mlflow.log_artifact(str(results_csv))
    finish(stop_reason["why"])

if __name__ == "__main__":
    main()
