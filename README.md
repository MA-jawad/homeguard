# HomeGuard

**Self-hosted AI CCTV that detects, tracks and counts people and vehicles and flags intrusions — from a CPU to a TensorRT GPU. On an NVIDIA GPU it adds fall and fight detection and an opt-in night model.**
*Built to stay quiet: 0 false phone alerts across 4.75 hours of unseen, pre-registered footage.*

[![tests](https://github.com/MA-jawad/homeguard/actions/workflows/tests.yml/badge.svg)](https://github.com/MA-jawad/homeguard/actions/workflows/tests.yml) [![docker](https://github.com/MA-jawad/homeguard/actions/workflows/docker.yml/badge.svg)](https://github.com/MA-jawad/homeguard/actions/workflows/docker.yml) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![License: AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-green)

![A parked bicycle is ridden away; the alert, snapshot and clip reach the phone](docs/images/demo/homeguard_alert.gif)

_Real pipeline on replayed public footage: a bike is taken, and the alert and clip reach the phone. (MEVA, CC BY 4.0)_

<details><summary>How this demo was made</summary>

The `accuracy_cuda` profile watched two MEVA campus clips replayed as RTSP cameras (`scripts/demo_capture.py`, 2026-12-19). The Telegram bot ran in dry-run; the phone panel is drawn by the demo script from the messages it would have sent. The rules are the evaluation rules (`configs/eval/meva_rules.yaml`), with the night hours moved off the recording time (23:12) because the clips are daytime. In them a bike taken is an instant alert; in the shipped `configs/rules.yaml` that rule is **experimental** and goes to the review list unless you set `experimental: false`. These clips were already used in evaluation, so this is a demo, not a measurement. Full run: [MP4, 59 s, 7.9 MB](https://github.com/MA-jawad/homeguard/releases/download/demo-2026-12-19/homeguard_demo.mp4). Footage: [MEVA](https://mevadata.org), Kitware Inc., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); resized, with HomeGuard's overlays added.
</details>

## Headline numbers

GPU `accuracy` profile, lab PC with an RTX 2000 Ada 16 GB; details and commands in [`docs/metrics.md`](docs/metrics.md).

- **0 phone alerts in 4.75 h** of campus footage registered before download and run once with frozen code (MEVA clean final test, 57 clips; run 2026-11-16 at commit `4861033`). Every routing change since (climbing, bike and vandalism 2026-12-09, fall 2026-12-19, crouch 2026-12-21: all to the review list) can only remove phone alerts, so with that run's models 0 stays an upper bound under today's routing; the detector (fine-tuned 2026-12-14), the fight / climb video model and the night model did change, and today's build has not been run on unseen footage.
- **0.83 clearly false phone alerts an hour** on 6 h of ordinary shop and office CCTV (UCF-Crime normal test videos) and **0** on a street seen from above (Street Scene dev, 1.04 h); every alert checked by eye.
- **Line counting:** daily total 38 against 40 real crossings (−5 %), 34 of 40 single crossings found (MOT17, 3 lines).
- **Speed:** two cameras at ~8 processed frames a second each, 117-123 ms from frame to result (p50), with the pose and video fall / fight / climb models on (2026-12-19 demo run).

## What it does

<p><img src="docs/images/demo/live_tracks_and_counting.png" width="49%" alt="Live tab: both cameras with tracked boxes, zones and counting lines"> <img src="docs/images/demo/daily_digest_and_counts.png" width="49%" alt="Counts tab next to the daily digest: the totals match"></p>

_Left: the Live tab with tracked boxes, zones and counting lines. Right: the daily digest next to the Counts tab, captured the moment it was sent. Footage: MEVA, Kitware Inc., CC BY 4.0._

- **People and vehicles** (person, bicycle, motorcycle, car), detected and tracked: zones, night hours, lines crossed.
- **Line counting:** IN / OUT per line, with daily totals in the evening digest.
- **Camera health:** covered, turned or offline.
- **On an NVIDIA GPU:** falls, fights, climbing, crouching at a lock and vandalism from body pose and video models, and an opt-in night detector per camera.
- **Optional, off by default:** recognise family and approved guests by face at the door (embeddings encrypted).
- **Local dashboard** at http://127.0.0.1:8090: live view, events with snapshot and clip, review list, counts, zone drawing.

| Route | Examples | Telegram |
|---|---|---|
| HIGH | someone at the gate at night, a fall on a camera marked `view: eye_level`, camera covered | Instant alert |
| LOW | a person in the driveway by day, loitering | Daily digest, one line per rule |
| REVIEW | possible fight; falls on other cameras; the **experimental** rules: climbing, a bike taken, vandalism, crouching at a door | Dashboard only; the digest says how many wait |

Every event is stored and shown on the dashboard. Routes: `src/homeguard/events/policy.py`; per-rule severity and `experimental:` flags: `configs/rules.yaml`.

## Architecture

```mermaid
flowchart LR
  P[Hardware probe] -. picks profile .-> C
  A[RTSP cameras] --> B[Threaded readers<br/>newest frame, reconnect]
  B --> C[Detector YOLO26<br/>TensorRT / CUDA / OpenVINO / ONNX]
  C --> D[ByteTrack<br/>+ re-link]
  D --> E[Pose / ReID / video models<br/>gated and batched]
  E --> F[Rule engine<br/>zones, lines, actions, tamper]
  F --> G{Severity policy}
  G -->|HIGH, LOW digest| H[Telegram outbox]
  G --> I[(SQLite + clips)]
  G -->|all, REVIEW| J[Dashboard]
```

## Engineering highlights

- **Hardware probe:** GPU vendor, VRAM, CPU and RAM pick the backend and model size, so the same install runs on a 4-core CPU slice (two 1080p cameras at ~5.7 fps each, OpenVINO).
- **Gating and batching:** pose and ReID run only for tracks a rule needs, batched across cameras: **+77 % fps** per camera on TensorRT (4 cameras).
- **Durable Telegram outbox:** alerts wait in SQLite with backoff: **0 of 60** lost through a 5-minute outage and a restart (30 lost before).
- **Atomic writes and fsync:** after a simulated power cut (worst case), **445 of 446** stored events keep a playable clip (0 before the fix).
- **Pre-registered splits:** splits and ship rules are committed before training; a detector fine-tune that missed its written limit by **0.0011** was not shipped.

## Evidence summary

Measured on public footage only; no home has been tested. Read **[what it cannot do yet](docs/limitations.md)** before installing; per rule, with data, split and date: **[evidence map](docs/evidence_map.md)**.

- **Validated, reaches your phone:** people and vehicles (MOT17 person mAP50-95 0.481), zones and line counting (34/40 crossings), camera moved (6 alerts on MEVA, all real moves checked by eye; no recall figure, the camera's moves were never counted), night (LLVIP 0.495 → 0.560, day/night clock right on 97.88 % of BDD100K; opt-in per camera).
- **Validated, routed to review by design:** falls (74/76 real falls) and fights (5/5 real CCTV fights), demoted deliberately to cut false alerts; falls still ring the phone from cameras you mark eye-level.
- **Not validated, routed to review:** climbing (14/30 sport clips, no intrusion footage), burglary and theft (0/18 real crimes), vandalism (0/5), crouching at a lock (no real video exists). A bike taken: 4 real ride-offs detected and checked by eye on MEVA test footage, but no recall figure, because the ride-offs in that footage were never counted; review list.

## Quick start

**NVIDIA GPU**
```bash
git clone https://github.com/MA-jawad/homeguard.git && cd homeguard
uv sync --extra tensorrt                 # or plain `uv sync` for PyTorch CUDA only
uv run homeguard models && uv run homeguard init && uv run homeguard run
```

**CPU only** (detection, tracking, counting and zones; no pose alerts)
```bash
git clone https://github.com/MA-jawad/homeguard.git && cd homeguard
uv sync --extra cpu --extra openvino
uv run --no-sync homeguard models && uv run --no-sync homeguard init && uv run --no-sync homeguard run
```

**Docker** (Linux; built in CI, not on the development PC)
```bash
git clone https://github.com/MA-jawad/homeguard.git && cd homeguard
touch .env && docker compose -f docker/compose.yaml --profile cpu up -d   # --profile nvidia with the NVIDIA Container Toolkit
```

Then `homeguard doctor` (hardware, cameras, rules that cannot fire), `homeguard selftest --recall` (27 synthetic scenarios), and draw your zones in the dashboard's Zones tab; `run --bot-dry-run` tries it without Telegram. First install ~6 min and ~7 GB; details, traps and updating: **[install guide](docs/install.md)**.

## Hardware profiles

Chosen by `homeguard doctor` from `configs/profiles.yaml`; measured on a Xeon w5-2565X with an RTX 2000 Ada 16 GB.

| Profile | When | Models | Measured |
|---|---|---|---|
| `accuracy` / `accuracy_cuda` | NVIDIA GPU, 12 GB+ | YOLO26x at 960 (+ fine-tune and night model if trained), YOLO26x-pose, video fall / fight / climb models (not distributed) | two cameras ~8 fps each, pose and video models on |
| `nvidia_tensorrt` | NVIDIA GPU, 4 GB+, TensorRT | YOLO26m, 640, FP16 | 4.6 ms per frame; 4 cameras ~15 fps each |
| `nvidia_cuda` / `nvidia_small` | NVIDIA GPU, 4 GB+ / 1.5 GB+ | YOLO26m / YOLO26s, 640 | 5.4 ms per frame (m); 4 cameras ~10.8 fps each |
| `cpu_openvino` / `cpu_onnx` | CPU | YOLO26s / YOLO26n; detection only | 14.6 ms per frame on 4 cores / 10 ms on 36 threads |
| `apple_mps` | Apple Silicon | YOLO26s, MPS | untested (no Mac available) |

## Privacy and licence

- Video stays on your machine; only the alerts you choose go to Telegram. Clips are deleted after 14 days (or 20 GB).
- Face recognition is opt-in; embeddings are encrypted (`HG_EMBEDDING_KEY` in `.env`), guests expire. Point cameras at your own property.
- AGPL-3.0-or-later (it uses Ultralytics YOLO). Several training datasets are non-commercial, so the models trained on them are not distributed: [`docs/licenses.md`](docs/licenses.md).

## Documentation

[Install guide](docs/install.md) · [Operations, backup and restore](docs/operations.md) · [Development, shutdowns and long jobs](docs/development.md) · [Final report](docs/final_report.md) · [Evidence map](docs/evidence_map.md) · [Limitations](docs/limitations.md) · [Metrics](docs/metrics.md) · [Decisions](docs/decisions.md) · [Roadmap](docs/ROADMAP.md)
Backups are local archives with a SHA-256 manifest: `homeguard backup` / `homeguard restore` ([operations](docs/operations.md)).

## About

HomeGuard is my final-year project: Mohammed Abdul Jawad Ali Khan. Contact: [I'll send this separately — leave the placeholder for now].
I'm looking for work in applied computer vision and ML systems — models that run on real hardware, measured honestly.
The implementation was written with AI-assisted coding; the design, experiments and evaluation decisions are mine.

## More demos

These run the real pipeline on **replayed public footage, not a live camera**; the bot is in dry-run.

`homeguard selftest --recall` runs 27 synthetic scenarios through the rules and checks that each one fires, or stays quiet, as expected (a real run, 12.7 s):

<img src="docs/images/demo/selftest_recall.gif" alt="Terminal: homeguard selftest --recall prints PASS for 26 scenarios and one known limit" width="70%">

- **Severity routing (70 s):** the same footage gives a HIGH phone alert, a REVIEW item and LOW digest entries, side by side. [YouTube link - to add] · MEVA, Kitware, CC BY 4.0
- **Drawing a zone and a counting line (53 s):** the rules use them as soon as they are saved, no restart. [YouTube link - to add] · MEVA, Kitware, CC BY 4.0
- **Night model, side by side (40 s):** day vs night detector on 0-lux infrared video; on these bright IR frames both find the person equally often (390 vs 388 of 403 frames): the measured gain is on visible-light low light (LLVIP 0.495 -> 0.560). [YouTube link - to add] · CAUCAFall, Universidad del Cauca, CC BY 4.0
