# HomeGuard: AI Home CCTV

Self-hosted AI CCTV for my home: detect people and vehicles, recognise family and regular visitors, register guests through a Telegram bot, and alert on intruders, theft attempts and break-ins. This is my final-semester resume project, and I must be able to explain every line in interviews.

## How to work with me (most important)

- **You write ALL the code**, including core CV/ML logic. I study it after each phase, so keep it readable: short comments on the WHY, clear names, no clever tricks.
- **No teaching stops before each component.** At the end of each phase, write `docs/concepts/<phase>.md` in plain words (what it does, alternatives, why this choice, failure cases) plus 10 interview Q&As with answers.
- **Small verified steps.** Run each thing and check it works before moving on.
- **Real numbers only.** Every number in `docs/metrics.md` must come from a real run: state the machine, command and date. Never invent numbers.
- **Record choices** in `docs/decisions.md` (choice, alternatives, why).
- Never install packages with `sudo pip` or apt's `python3-torch`; use `uv add`.
- Commit and `git push` after each logical step with a clear message. No need to wait for approval; list the commit messages in the end-of-batch report.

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
configs/                cameras.yaml, detector.yaml, zones.yaml, rules.yaml
src/homeguard/          config.py, logging_setup.py, main.py
src/homeguard/ingest/   threaded RTSP readers, reconnect
src/homeguard/vision/   detect.py, track.py, face.py, reid.py, pose.py, identity.py
src/homeguard/events/   rule engine, tamper and offline checks
src/homeguard/storage/  DB models, clip saver, retention
src/homeguard/bot/      Telegram alerts + guest flow
src/homeguard/api/      FastAPI dashboard
scripts/                runnable demos, benchmarks, soak tests
training/               dataset prep, fine-tune, evaluation
tests/                  unit tests + tests/videos for replay tests
docs/                   decisions.md, metrics.md, concepts/
docker/                 Dockerfiles, compose.yaml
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

- Phase 0 done: uv + Python 3.12, torch 2.15.0+cu132 sees the RTX 2000 Ada 16 GB, YOLO26n runs, repo pushed.
- Phase 1 done: CameraReader, lag demo, 30-min soak, fake RTSP camera (MediaMTX in ~/hg-tools). Glass-to-glass latency test still TODO; no home clips recorded (shared lab).
- Phase 2 done: YOLO26m FP16 chosen, provisional until laptop + full-pipeline benchmark.
- Phase 3 done: ByteTrack (Roboflow `trackers` package; it left supervision) evaluated on MOT17 with TrackEval. imgsz 1280 is a candidate for wide cameras.
- Phase 4 done (public LFW data only, nobody enrolled): InsightFace buffalo_l (SCRFD + ArcFace R50) via onnxruntime-gpu, LFW 99.65 %, TAR 0.9987 @ FAR 1e-5, threshold 0.33, quality gate, enrolment guarded by HG_PRIVATE_MACHINE=1. Face + YOLO26m 754 MB VRAM.
- Phase 5 done (public Market-1501 only, no DukeMTMC): OSNet-AIN x1.0 (MSMT17 weights, torchreid from git) Rank-1 70.0 / mAP 43.3 cross-domain; identity fusion (face -> same-day body gallery, thr 0.80, margin 0.05): 73 % of family tracks named, 0.8 % strangers named. YOLO + face + OSNet 762 MB VRAM.
- Phase 6 done: event engine (`src/homeguard/events/`, zones/rules.yaml with low/high severity), full pipeline `python -m homeguard.main` (one process, shared models: 4 fake cams 870 MB, ~14 fps each), MOT17 replay held-out recall 82 % / precision 60 %. Tamper thresholds not yet checked on real cameras.
- Phase 7 done (synthetic/public data, no real token yet): SQLite + SQLAlchemy at ~/hg-data/db (embeddings Fernet-encrypted, key HG_EMBEDDING_KEY), guests with expiry, ring-buffer clips + retention, Telegram bot behind a Transport interface (`python -m homeguard.bot --dry-run`, `python -m homeguard.main --bot-dry-run`). Next: real Telegram token test, then Phase 8.

Data, weights and recordings live outside the repo in `~/hg-data/`.
