"""Train the still-image lock / break-in / other classifier and fix one threshold per cue, as pre-registered in
configs/eval/still_image_thief.yaml (candidate_C). Data: training/thief_data.py (crops of people).

    uv run --no-sync python training/train_still_thief.py

Model: Ultralytics yolo26s-cls (ImageNet-pretrained), 224 px, 30 epochs, batch 64, seed 0, default augmentation;
Ultralytics keeps the epoch with the best val top-1 as best.pt. Then, on the VAL crops only, for each cue k:
    t_k = the smallest p(k) at which at most 2 % of the val 'other' crops score >= t_k.
Nothing from the test scenes or the CCTV videos is read here. Result: ~/hg-data/runs/still_thief/model.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from homeguard.config import data_dir

sys.path.insert(0, str(Path(__file__).parent))
from train_still_climb import MAX_FPR, PARAMS, WEIGHTS, log_results, threshold_at_fpr  # noqa: E402

RUN = data_dir() / "runs" / "still_thief"
DATA = data_dir() / "datasets" / "still_thief_cls"
EXPERIMENT = "still_image_thief"
CUES = ("lock", "breakin")


def class_scores(model, folder: Path, cls: str) -> np.ndarray:
    """p(cls) for every crop in folder, in sorted file order."""
    files = sorted(folder.glob("*.jpg"))
    idx = [k for k, v in model.names.items() if v == cls][0]
    out = []
    for i in range(0, len(files), 128):
        for r in model.predict([str(f) for f in files[i:i + 128]], imgsz=224, verbose=False):
            out.append(float(r.probs.data[idx]))
    return np.array(out)


def main() -> None:
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow
    from ultralytics import YOLO, settings

    settings.update({"mlflow": False, "tensorboard": False, "wandb": False})  # we log ourselves, once
    mlflow.set_tracking_uri((data_dir() / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    RUN.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with mlflow.start_run(run_name="yolo26s-cls_still_thief"):
        mlflow.log_params(PARAMS | {"data": str(DATA), "rule": "configs/eval/still_image_thief.yaml",
                                    "max_val_fpr": MAX_FPR})
        model = YOLO(str(WEIGHTS) if WEIGHTS.exists() else PARAMS["model"])
        model.train(data=str(DATA), imgsz=PARAMS["imgsz"], epochs=PARAMS["epochs"], batch=PARAMS["batch"],
                    seed=PARAMS["seed"], deterministic=True, project=str(RUN), name="train", exist_ok=True,
                    workers=8, plots=False)
        log_results(mlflow, RUN / "train" / "results.csv")
        best = RUN / "train" / "weights" / "best.pt"
        clf = YOLO(str(best))
        info = {"weights": str(best), "thresholds": {}, "val": {},
                "train_minutes": round((time.time() - started) / 60, 1), "date": time.strftime("%Y-%m-%dT%H:%M:%S")}
        for cue in CUES:
            pos = class_scores(clf, DATA / "val" / cue, cue)
            neg = class_scores(clf, DATA / "val" / "other", cue)
            t = threshold_at_fpr(neg, MAX_FPR)
            info["thresholds"][cue] = t
            info["val"][cue] = {"positives": len(pos), "negatives": len(neg),
                                "recall_at_t": float((pos >= t).mean()) if len(pos) else None,
                                "fpr_at_t": float((neg >= t).mean())}
            mlflow.log_metrics({f"{cue}_threshold": t, f"{cue}_val_fpr_at_t": info["val"][cue]["fpr_at_t"]}
                               | ({f"{cue}_val_recall_at_t": info["val"][cue]["recall_at_t"]} if len(pos) else {}))
        (RUN / "model.json").write_text(json.dumps(info, indent=1))
        print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
