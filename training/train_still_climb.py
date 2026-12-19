"""Train the still-image climbing-posture classifier and fix its threshold, as pre-registered in
configs/eval/still_image_climb.yaml (candidate_C). Data: training/still_climb_data.py (crops of people).

    uv run --no-sync python training/train_still_climb.py

Model: Ultralytics yolo26s-cls (ImageNet-pretrained), 224 px, 30 epochs, batch 64, seed 0, default augmentation;
Ultralytics keeps the epoch with the best val top-1 as best.pt. Then, on the VAL crops only:
    t = the smallest p(climbing) at which at most 2 % of the val negatives (COCO people) score >= t.
Nothing from the test files or the CCTV videos is read here. Result: ~/hg-data/runs/still_climb/model.json.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

from homeguard.config import data_dir

RUN = data_dir() / "runs" / "still_climb"
DATA = data_dir() / "datasets" / "still_climb_cls"
WEIGHTS = data_dir() / "weights" / "yolo26s-cls.pt"
MAX_FPR = 0.02
EXPERIMENT = "still_image_climb"
PARAMS = {"model": "yolo26s-cls.pt", "imgsz": 224, "epochs": 30, "batch": 64, "seed": 0}


def climb_scores(model, folder: Path) -> np.ndarray:
    """p(climbing) for every crop in folder, in sorted file order."""
    files = sorted(folder.glob("*.jpg"))
    idx = [k for k, v in model.names.items() if v == "climbing"][0]
    out = []
    for i in range(0, len(files), 128):
        for r in model.predict([str(f) for f in files[i:i + 128]], imgsz=224, verbose=False):
            out.append(float(r.probs.data[idx]))
    return np.array(out)


def threshold_at_fpr(neg: np.ndarray, max_fpr: float) -> float:
    """Smallest t with (neg >= t).mean() <= max_fpr: allow floor(max_fpr * n) negatives at or above t."""
    allowed = math.floor(max_fpr * len(neg))
    ranked = np.sort(neg)[::-1]
    return float(np.nextafter(ranked[allowed], 1.0)) if allowed < len(ranked) else 0.0


def log_results(mlflow, results: Path) -> None:
    """Ultralytics' per-epoch results.csv into the open MLflow run, one step per epoch."""
    if not results.exists():
        return
    import csv
    for row in csv.DictReader(results.open()):
        row = {k.strip(): v for k, v in row.items()}
        step = int(float(row["epoch"]))
        mlflow.log_metrics({k.replace("/", "_").replace("(", "").replace(")", ""): float(v)
                            for k, v in row.items() if k != "epoch" and v not in ("", None)}, step=step)


def main() -> None:
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow
    from ultralytics import YOLO, settings

    settings.update({"mlflow": False, "tensorboard": False, "wandb": False})  # we log ourselves, once
    mlflow.set_tracking_uri((data_dir() / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    RUN.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with mlflow.start_run(run_name="yolo26s-cls_still_climb"):
        mlflow.log_params(PARAMS | {"data": str(DATA), "rule": "configs/eval/still_image_climb.yaml",
                                    "max_val_fpr": MAX_FPR})
        model = YOLO(str(WEIGHTS) if WEIGHTS.exists() else PARAMS["model"])
        model.train(data=str(DATA), imgsz=PARAMS["imgsz"], epochs=PARAMS["epochs"], batch=PARAMS["batch"],
                    seed=PARAMS["seed"], deterministic=True, project=str(RUN), name="train", exist_ok=True,
                    workers=8, plots=False)
        log_results(mlflow, RUN / "train" / "results.csv")
        best = RUN / "train" / "weights" / "best.pt"
        clf = YOLO(str(best))
        pos = climb_scores(clf, DATA / "val" / "climbing")
        neg = climb_scores(clf, DATA / "val" / "other")
        t = threshold_at_fpr(neg, MAX_FPR)
        info = {"weights": str(best), "threshold": t, "val_positives": len(pos), "val_negatives": len(neg),
                "val_recall_at_t": float((pos >= t).mean()), "val_fpr_at_t": float((neg >= t).mean()),
                "train_minutes": round((time.time() - started) / 60, 1),
                "date": time.strftime("%Y-%m-%dT%H:%M:%S")}
        mlflow.log_metrics({"val_recall_at_t": info["val_recall_at_t"], "val_fpr_at_t": info["val_fpr_at_t"],
                            "threshold": t})
        (RUN / "model.json").write_text(json.dumps(info, indent=1))
        print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
