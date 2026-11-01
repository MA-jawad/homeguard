# HomeGuard roadmap

**New direction (2026-11-01):** HomeGuard becomes a general, open-source home CCTV product that anyone can install. The hardware is unknown, so the system detects it and picks a profile, instead of targeting one RTX 4060 with a 5 GB budget.

## Priorities

1. **Person and vehicle detection on any hardware**: NVIDIA GPU (TensorRT optional), CPU-only (ONNX Runtime / OpenVINO), Linux, Windows, Docker; Apple Silicon if cheap.
2. **Suspicious activity:** climbing a wall/gate, bike/vehicle theft, fighting, attacking or damaging things (vandalism), crouching at a lock, loitering, night intrusion.
3. **Line counting:** IN/OUT per line, daily totals.
4. **Optional known-person recognition** (family, workers): opt-in, off by default.

## Done (phases 0–7, first plan)

| Phase | What | Where |
|---|---|---|
| 0 | Setup, YOLO26 on GPU | — |
| 1 | Threaded RTSP reader, latest frame, reconnect, fake cameras | `ingest/`, `scripts/fake_camera.py` |
| 2 | YOLO26 n/s/m benchmark (COCO) | `vision/detect.py` |
| 3 | ByteTrack, MOT17 evaluation | `vision/track.py` |
| 4 | Faces: SCRFD + ArcFace, LFW ROC, quality gate | `vision/face.py` |
| 5 | Body ReID (OSNet) + identity fusion | `vision/reid.py`, `vision/identity.py` |
| 6 | Event engine, severity policy, full pipeline, MOT17 replay | `events/`, `pipeline.py`, `main.py` |
| 7 | SQLite, encrypted embeddings, clips, retention, Telegram bot | `storage/`, `bot/`, `hub.py` |

## Status (2026-11-01)

- Phase 8: done (profiles, backends, CPU path, benchmarks).
- Phase 9: counting done; fight model trained but not alert quality; other actions as rules, not yet evaluated on real footage (data requests pending).
- Phase 10: CLI, README, CI done; dashboard not started.
- Phase 11: done, except adding the LICENSE file (owner's decision) and the release blockers listed in docs/licenses.md.

## Remaining phases (rewritten)

### Phase 8: hardware-agnostic runtime
- Hardware probe (GPU vendor, VRAM, CPU cores, RAM, OS) → profile (model size, imgsz, FP16/INT8, backend, frame skip, max cameras), with the reason logged.
- Detector backends: PyTorch CUDA, TensorRT, ONNX Runtime CPU, OpenVINO CPU (Apple MPS through PyTorch if cheap).
- The CPU-only path works end to end.
- Benchmark every profile on the lab PC (GPU hidden for the CPU runs).
- Make recognition opt-in: face and body ReID off unless enabled.

### Phase 9: suspicious activity (the main goal), public data only
- Line counting: IN/OUT counters per line, daily totals in the database, dashboard, daily Telegram summary; accuracy on MOT17 against ground-truth tracks.
- Skeleton action recognition per track: YOLO26-pose keypoint sequences → small temporal model (GRU or light ST-GCN) for fight, climb, fall, run, crouch, normal, with a two-person interaction feature for fights. Trained and evaluated on public datasets without signed agreements. Compared with a rule-based pose baseline. Report precision, recall, a confusion matrix, and false alarms per hour on normal footage (MOT17).
- Bike/vehicle theft: person–bike interaction (overlap + dwell), then the bike moving or disappearing.
- Vandalism: person–object interaction plus fast limb motion, as an explainable rule, evaluated on UCF-Crime vandalism clips.
- All wired into the severity policy as HIGH and into Telegram alerts.

### Phase 10: product basics
- `homeguard` CLI: `doctor` (GPU, ffmpeg, cameras, profile), `init` (config wizard), `run`.
- Models downloaded on first run; nothing in the repo.
- Dashboard (FastAPI): live counts, events, zone and line drawing.
- README quick start with a hardware table; GitHub Actions running the tests on CPU.
- `.claude/settings.json` deny rule so Claude never reads `.env`.

### Phase 11: licences and release readiness
- `docs/licenses.md`: every model, dataset and library; a recommended licence for this repo; blockers for public and commercial release.
- Secret scan of the git history.

### Phase 12: packaging and deployment
- Docker Compose (CPU image and NVIDIA image), health checks, recording and retention, a long soak test, install on a real home machine.
- Fine-tuning on own data and night/IR footage, at home only (never on the shared lab PC).

## Known gaps carried over from phases 6–7

- Event I/O (snapshots, database, alerts) runs in the main loop: p95 231 ms on a busy camera. Move it to a worker thread.
- No retry queue for alerts when Telegram is unreachable.
- Tamper thresholds were tested only on synthetic and replay footage.
- Tracker ID switches cause repeated zone events. Re-link tracks with body embeddings.
- The glass-to-glass latency test is still to do (needs a real camera).
