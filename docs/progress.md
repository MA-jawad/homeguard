# Progress log

Short status for reading on a phone. Detailed numbers: `docs/metrics.md`; choices: `docs/decisions.md`.

_Last update: 2026-11-01_

## Done
- **Phase 0:** uv + Python 3.12, torch on the RTX 2000 Ada (lab PC).
- **Phase 1 ingestion:** threaded CameraReader, lag demo (naive p50 20 s vs reader 22 ms), 30-min phone soak (0 reconnects), MediaMTX fake camera.
- **Phase 2 detection:** YOLO26m FP16 (mAP50-95 0.527, 5.4 ms, 266 MB VRAM by nvidia-smi). Provisional until laptop benchmark.
- **Phase 3 tracking:** ByteTrack (`trackers` package). MOT17 static: HOTA 36.9 vs IoU baseline 31.0; ID switches 106 vs 189. imgsz 1280 → HOTA 49.3 (candidate).

## In progress
- **Phase 4 face recognition** (public data only: LFW). Nothing enrolled, no private faces stored.
  - [x] insightface 2.1 + onnxruntime-gpu 1.31.1. GPU provider works after preloading the CUDA 13 libs that torch ships (+ `nvidia-curand`). Rough check: ArcFace R50 4.2 ms GPU vs 23 ms CPU.
  - [x] LFW downloaded: 5749 people, 13,233 images, official pairs.txt (6000 pairs).
  - [x] `vision/face.py`: SCRFD + ArcFace wrapper (GPU, CPU fallback with a warning), alignment, quality gate (size, score, blur, yaw, pitch).
  - [x] `vision/face_gallery.py` + `scripts/enrol_face.py`: enrolment and matching. Refuses to run unless HG_PRIVATE_MACHINE=1, and refuses to save inside the repo. **Nobody enrolled.**
  - [x] Tests: 49 pass (12 new face tests: random vectors, plus one LFW smoke test).
  - [ ] LFW evaluation (running).
  - [x] Face models: buffalo_l (SCRFD-10G + ArcFace R50) and buffalo_s (SCRFD-500M + MobileFaceNet) in ~/hg-data/weights/insightface.

## Failed / skipped
- insightface pulls in CPU `onnxruntime`, which overwrote the GPU build. Fixed with a uv override in pyproject.toml.
- ORT CUDA provider first failed: `libcublasLt.so.13` not found. Fixed by preloading from the venv's nvidia/cu13 folder.
- Glass-to-glass latency test and home clips: skipped (shared lab), TODO later.

## Next
- Phase 4: LFW ROC + threshold, degradation tests, VRAM, docs.
