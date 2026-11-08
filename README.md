# HomeGuard

Open-source, self-hosted AI for home CCTV cameras. It watches your RTSP cameras and tells you on Telegram when something worth knowing happens:
- **people and vehicles** where they shouldn't be (zones, night hours, lines crossed into the property);
- **suspicious activity:** loitering, a parked bike or motorbike moved or taken, a camera covered, turned or offline. Fighting, climbing, falls, crouching at a lock and vandalism are in progress (see `docs/ROADMAP.md`);
- **counts:** people (or cars) IN and OUT per line, with a daily summary;
- **optional, off by default:** recognise family members and approved guests by face at the door, so they don't trigger low-risk alerts.

It runs on the hardware you have. A hardware probe picks a profile: NVIDIA GPU (TensorRT or CUDA), CPU only (OpenVINO or ONNX Runtime), or Apple Silicon (experimental). Everything stays on your machine; only the alerts you choose go to Telegram.

> Status: under active development (a final-year project growing into a product). Measured numbers are in `docs/metrics.md`, design choices in `docs/decisions.md`, the plan in `docs/ROADMAP.md`.

## Quick start

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). Linux is tested; Windows and Docker are on the roadmap.

```bash
git clone <this repo> homeguard && cd homeguard
uv sync                                  # CPU or NVIDIA via PyTorch
uv sync --extra openvino                 # optional: faster on Intel/AMD CPUs
uv sync --extra tensorrt                 # optional: fastest on NVIDIA GPUs (proprietary NVIDIA licence)

uv run homeguard doctor --no-cameras     # what hardware you have and which profile it picked, and why
uv run homeguard selftest --recall       # ~15 s: synthetic falls, climbs, crouches, bike thefts and look-alikes through your rules
uv run homeguard init                    # cameras, door camera, Telegram, opt-in recognition -> configs/ and .env
uv run homeguard doctor                  # now also checks every camera
uv run homeguard run                     # start (Ctrl-C stops cleanly)
uv run homeguard run --bot-dry-run       # try it without Telegram: alerts are written to the log
```

While it runs, the **dashboard** is at http://127.0.0.1:8090 (this machine only): live view, events with snapshot and clip, the review list (possible fights wait there instead of waking you), IN/OUT counts per line, known people and guests, zone/line drawing (saved to `configs/zones.yaml`), and `/health`. `--dashboard-port 0` turns it off.

Models are downloaded on first run into `~/hg-data` (or `HG_DATA_DIR`), never into the repository. TensorRT/OpenVINO versions are built on your machine on first use; building a TensorRT engine can take a few minutes.

Draw zones and lines in the dashboard (or `configs/zones.yaml`, normalised 0–1 coordinates), and choose the alerts and their severity in `configs/rules.yaml`.

## Hardware profiles

`homeguard doctor` shows the chosen profile. Profiles are tried top to bottom (`configs/profiles.yaml`):

| Profile | When | Detector | Notes |
|---|---|---|---|
| `nvidia_tensorrt` | NVIDIA GPU ≥ 4 GB + TensorRT | YOLO26m, 640, FP16, TensorRT | fastest |
| `nvidia_cuda` | NVIDIA GPU ≥ 4 GB | YOLO26m, 640, FP16, PyTorch | no extra install |
| `nvidia_small` | NVIDIA GPU ≥ 1.5 GB | YOLO26s, 640, FP16 | recognition off by default |
| `apple_mps` | Apple Silicon | YOLO26s, PyTorch MPS | untested (no Mac available) |
| `cpu_openvino` | CPU with ≥ 4 cores + OpenVINO | YOLO26 INT8, OpenVINO | see the benchmark |
| `cpu_onnx` | anything else | YOLO26n, ONNX Runtime | fallback |

Speed and accuracy for every profile on the development PC are measured in `docs/metrics.md` ("Runtime profiles").

## Privacy

- Recognition of known people is **opt-in and off by default**. When on, face/body embeddings are stored **encrypted** (key in `.env`), guests expire, and an unknown person's samples are deleted after 2 days unless you approve them. See the consent note in `docs/decisions.md`.
- Snapshots and clips are deleted after 14 days (or above 20 GB), configurable in `configs/storage.yaml`.
- Point cameras at your own property; avoid recording neighbours and the street.

## Licences

This project uses Ultralytics YOLO (AGPL-3.0). Several pretrained models and datasets used during development are for non-commercial research only. Read `docs/licenses.md` before any commercial use.

## What reaches your phone

| Severity | Examples | Telegram |
|---|---|---|
| HIGH | someone at the gate at night, crouching at a door, climbing, a fall, a parked bike taken, camera covered | Instant alert |
| LOW | a person in the driveway by day, loitering | Daily digest only (one line per rule) |
| REVIEW | possible fight (the model is weak) | Dashboard only; the digest says how many wait |

Every event is stored and shown on the dashboard, whatever its route. The table lives in `src/homeguard/events/policy.py`, and each rule's severity in `configs/rules.yaml`. The "allow as guest" buttons come with instant alerts only.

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
| `training/finetune_*.py` | **Starts over.** Ultralytics saves `last.pt` every epoch, so `YOLO("last.pt").train(resume=True)` can continue by hand |
| `scripts/eval_long_footage.py`, `scripts/eval_events.py` | **Start over** from the first clip (results are written at the end) |
| `scripts/bench_*.py` | Start over; each result file is written when its run ends |

## What to back up

```bash
uv run homeguard backup                       # -> ~/hg-data/backups/homeguard_<stamp>.tar (local only, never uploaded)
uv run homeguard restore <file>.tar --verify-only
uv run homeguard restore <file>.tar           # on a new machine; --force replaces existing files
```

| Back up | Why | In `homeguard backup` |
|---|---|---|
| database (`~/hg-data/db/homeguard.sqlite`) | events, people, guests, encrypted face/body vectors | yes (consistent snapshot, safe while running) |
| `configs/*.yaml` | your cameras, drawn zones and lines, rules | yes |
| `~/hg-data/private/` | the enrolled face gallery | yes |
| `~/hg-data/weights/actions/` | models trained on this machine | yes |
| **`.env`** | bot token and **HG_EMBEDDING_KEY** | **no, on purpose**: keep the key in a password manager. Without it the backed-up vectors cannot be read; with it, anyone holding the archive could read them |
| public models, TensorRT/ONNX/OpenVINO exports, clips | downloaded again / rebuilt per machine / large | no |

Every archive starts with `MANIFEST.json`: each file's path, size and SHA-256. Restore checks all of them before writing
anything, refuses paths outside its folders, and keeps any replaced file as `<name>.before-restore`.

## Development

```bash
uv sync --all-extras
uv run pytest            # CPU-only tests also run on GitHub Actions
```

Layout: `src/homeguard/` (runtime, ingest, vision, events, storage, bot, pipeline, cli), `configs/`, `scripts/` (benchmarks and evaluations), `training/` (dataset preparation), `docs/` (decisions, metrics, concepts per phase).
