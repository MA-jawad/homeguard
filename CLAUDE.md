# HomeGuard: AI Home CCTV

Self-hosted AI CCTV for my home: detect people and vehicles, recognise family and regular visitors, register guests through a Telegram bot, and alert on intruders, theft attempts and break-ins. This is my final-semester resume project, and I must be able to explain every line in interviews.

## How to work with me (most important)

- **Teach while building.** Before writing code for a new component, explain the concept, the alternatives, and why we pick this one, in a few short paragraphs.
- **I write the core logic.** For core CV/ML logic (tracking, matching, fusion, rules, training loops), give me a skeleton with TODOs and hints, then review what I write. Write boilerplate (configs, CLI, logging, tests scaffolding) yourself.
- **Small steps.** One component at a time; run it and show the result before moving on.
- **After each step**, ask me 2 to 3 interview-style questions about it and point out its failure cases.
- **Record everything.** After a benchmark or experiment, append results to `docs/metrics.md` and the choice + reason to `docs/decisions.md`.
- Never install packages with `sudo pip` or apt's `python3-torch`; use `uv add`.
- After each step works, commit with a clear message and `git push`. Show me the message first.

## Machines

- **Now (about 3 months):** college lab PC, Ubuntu, 16 GB VRAM GPU, 64 GB RAM. Used for training, experiments and development.
- **After graduation:** laptop, RTX 4060 8 GB VRAM, Windows + WSL2 Ubuntu-24.04. Runs the system 24/7 at home.
- Runtime must fit in **under 5 GB VRAM**. Training can use the full 16 GB on the lab PC.
- Code must run on both machines: use `pathlib`, configs in `configs/*.yaml`, no hard-coded paths, Python scripts instead of shell scripts.
- TensorRT engines are built per machine from the ONNX export; never commit `.engine` files.

## Privacy rules

- The lab PC is shared. Never store family photos, face embeddings or home footage here. Test face features with my own face and public datasets.
- No secrets in the repo: Telegram token and camera passwords go in `.env` (git-ignored).
- Datasets, weights, recordings and `.env` stay out of Git.

## Stack

- Python 3.12, managed with **uv** (`uv add`, `uv run`, `uv sync`).
- Video: OpenCV + ffmpeg, RTSP (phone IP Webcam app until real cameras exist).
- Detection: Ultralytics **YOLO26** (person, bicycle, motorcycle, car); fine-tuned later on night/CCTV-angle data.
- Tracking: ByteTrack via `supervision`.
- Faces: InsightFace (SCRFD + ArcFace), enrolment + cosine matching; door camera only.
- Body ReID: OSNet (torchreid), same-day identity carried from the door camera.
- Behaviour: YOLO26-pose keypoints + small classifier (climb, crouch, run).
- Events: rule engine driven by `configs/zones.yaml` and `configs/rules.yaml`.
- Alerts: python-telegram-bot, with the guest flow (Intruder / Allow as guest, name, relationship, expiry).
- Storage: SQLite via SQLAlchemy (Postgres later in Docker). API: FastAPI.
- Experiments: MLflow. Packaging (phase 9): Docker Compose + NVIDIA Container Toolkit.

## Repo layout

```
configs/            cameras.yaml, zones.yaml, rules.yaml
homeguard/ingest/   threaded RTSP readers, reconnect
homeguard/vision/   detect.py, track.py, face.py, reid.py, pose.py, identity.py
homeguard/events/   rule engine, tamper and offline checks
homeguard/storage/  DB models, clip saver, retention
homeguard/bot/      Telegram alerts + guest flow
homeguard/api/      FastAPI dashboard
training/           dataset prep, fine-tune, evaluation
tests/              unit tests + tests/videos for replay tests
docs/               decisions.md, metrics.md, concepts/
docker/             Dockerfiles, compose.yaml
```

## Phases (current phase is noted at the bottom)

0. Setup both machines, repo, YOLO26 runs on GPU
1. Video ingestion: threaded reader, latest frame, reconnect, latency
2. Detection: YOLO26 n/s/m benchmark (FPS, mAP, VRAM)
3. Tracking: ByteTrack, ID switches
4. Face recognition: enrolment, quality gate, ROC + threshold
5. Body ReID + identity fusion
6. Event engine: zones, lines, loitering, bike moved, tamper/offline
7. Telegram bot + database + guest flow
8. Own data + fine-tuning YOLO26 + pose behaviour classifier
9. Production: ONNX/TensorRT, Docker Compose, recording + retention, health checks, tests, run on laptop
10. Home deployment (after graduation)

## Commands

```bash
uv sync                              # install locked deps
uv run python -m homeguard.main      # run the pipeline (once it exists)
uv run pytest                        # tests
uv run mlflow ui                     # experiment dashboard
nvidia-smi                           # GPU and VRAM check
```

## Current status

Phase 0: not started.
