# Developing HomeGuard

## Set-up and tests

```bash
uv sync --extra tensorrt --extra openvino   # (--extra cpu instead of tensorrt on a machine without NVIDIA)
uv run pytest            # CPU-only tests also run on GitHub Actions
```

Layout: `src/homeguard/` (runtime, ingest, vision, events, storage, bot, pipeline, cli), `configs/`, `scripts/` (benchmarks and evaluations), `training/` (dataset preparation), `docs/` (decisions, metrics, concepts per phase).

Tests are CPU-only and run on GitHub Actions (`.github/workflows/tests.yml`). The project's working rules (pre-registered
splits, real numbers only, what may be committed) are in `CLAUDE.md`; every measurement is in `docs/metrics.md`.

## Shutdowns and long jobs

A hard kill or power cut should cost a few seconds of work, not your data. `homeguard run` recovers by itself at the next start:

- **Database:** SQLite's write-ahead log repairs it when it is opened. Committed events, line counts and queued alerts survive.
- **Alerts:** the outbox delivers what was left, oldest first. Delivery is at-least-once, so one alert may arrive twice after a kill. Alerts older than 24 h are marked failed instead of sent.
- **Clips, snapshots, configs and engines** are written to a `.part` file and renamed when complete, so a half-written file never looks finished. Leftovers are deleted at start-up.
- **Clips being recorded:** while an event records, its frames also go to a spool on disk. The next start rebuilds the clip, which ends at the kill. Rebuilding adds a few seconds to that start.
- **What a kill does lose:** events still waiting in the in-memory writer queue (2 of 449 in the test) and rule timers (a cooldown restarts, so a repeat alert is possible).

**Long jobs should be restartable.** The lab PC can go down at any time, so write new long jobs to resume, and commit finished work before starting the next long run. Today:

| Job | After an interruption |
|---|---|
| Dataset downloads (`training/download_*.py`, `prepare_night_mix.py`) | Re-run: finished files are skipped, partial ones are resumed or fetched again |
| TensorRT / ONNX exports | Re-run: an unfinished export is not reused |
| `training/finetune_*.py` (older night experiments) | **Starts over.** Ultralytics saves `last.pt` every epoch, so `YOLO("last.pt").train(resume=True)` can continue by hand |
| `scripts/eval_long_footage.py --name <run>` | Re-run: finished clips are kept and skipped |
| `scripts/eval_events.py` | **Starts over** from the first clip (results are written at the end) |
| `training/train_detector.py` and the queues (`training/start_background.py`) | Re-run: resumes from the last finished epoch |
| `scripts/bench_*.py` | Start over; each result file is written when its run ends |
