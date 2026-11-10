"""Train (or resume) one YOLO26 detector job described by a yaml in configs/train/.

    uv run --group train python training/train_detector.py configs/train/day_l960.yaml

Built for multi-day runs on a shared PC that may be switched off:
- RESUMABLE: if <data>/runs/train/<name>/weights/last.pt exists and the run has not finished, it resumes from it
  (Ultralytics restores optimizer, schedule and epoch). Running the same command again is always safe.
- MLFLOW: one MLflow run per job, kept across resumes (its id is stored next to the weights), tracking store in
  <data>/mlruns. Every epoch's losses and val metrics are logged with the epoch as step.
- PROGRESS: after every epoch the job writes its row in docs/training_log.md and commits + pushes it.
- DONE MARKER: <run>/DONE is written when training ends (finished or early-stopped), so a job queue skips it.

The yaml holds Ultralytics train() arguments under `train:` plus `name`, `model` (start weights) and `notes`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import yaml

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
import progress_log
from mlflow_setup import start_run

log = logging.getLogger("train_detector")


def run_dir(name: str) -> Path:
    return data_dir() / "runs" / "train" / name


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
    resuming = last.exists()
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
        if best_fitness["value"] is None or trainer.fitness >= best_fitness["value"]:
            best_fitness.update(value=float(trainer.fitness), epoch=epoch)
        m = metrics.get("metrics_mAP50-95", float("nan"))
        hours = (time.time() - started) / 3600
        progress_log.update(
            name, "running", f"{epoch}/{trainer.epochs}",
            latest=f"val mAP50-95 {m:.4f}", best=f"fitness {best_fitness['value']:.4f} @ ep {best_fitness['epoch']}",
            notes=f"{cfg.get('notes', '')} ({hours:.1f} h this session)")

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    with start_run(name, out, cfg["train"] | {"start_model": cfg["model"]}):
        progress_log.update(name, "resumed" if resuming else "started", notes=cfg.get("notes", ""))
        if resuming:
            log.info("resuming %s from %s", name, last)
            model.train(resume=True)
        else:
            model.train(**cfg["train"], project=str(out.parent), name=name, exist_ok=True)
        best = out / "weights" / "best.pt"
        mlflow.log_metric("train_hours_last_session", (time.time() - started) / 3600)
        results_csv = out / "results.csv"
        if results_csv.exists():
            mlflow.log_artifact(str(results_csv))
    summary = {"finished": time.strftime("%Y-%m-%d %H:%M"), "best": str(best),
               "best_fitness": best_fitness, "epochs_csv": str(results_csv)}
    (out / "DONE").write_text(json.dumps(summary) + "\n")
    progress_log.update(name, "done", notes=f"best.pt at {best_fitness}")


if __name__ == "__main__":
    main()
