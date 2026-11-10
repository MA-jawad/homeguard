"""One MLflow run per training job, kept across resumes. Tracking store: <data>/mlruns (a plain folder).

MLflow 3.x calls the folder store "maintenance mode" and wants a database server or SQLite; for one person on one
lab PC a folder is simpler, needs no extra packages and is what `mlflow ui --backend-store-uri <data>/mlruns` reads.
So we opt out of that check explicitly (MLFLOW_ALLOW_FILE_STORE).

    uv run --group train mlflow ui --backend-store-uri ~/hg-data/mlruns     # browse the runs
"""

from __future__ import annotations

import os
from pathlib import Path

from homeguard.config import data_dir

EXPERIMENT = "homeguard-accuracy"


def start_run(name: str, run_folder: Path, params: dict | None = None):
    """Start a new run, or re-open the one whose id is stored in run_folder (after a shutdown)."""
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri((data_dir() / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    id_file = run_folder / "mlflow_run_id.txt"
    if id_file.exists():
        return mlflow.start_run(run_id=id_file.read_text().strip())
    run = mlflow.start_run(run_name=name)
    run_folder.mkdir(parents=True, exist_ok=True)
    id_file.write_text(run.info.run_id)
    if params:
        mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
    return run
