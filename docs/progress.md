# Progress log

Short status for reading on a phone. Detailed numbers: `docs/metrics.md`; choices: `docs/decisions.md`.

_Last update: 2026-11-01_

## Done
- **Phase 0:** uv + Python 3.12, torch on the RTX 2000 Ada (lab PC).
- **Phase 1 ingestion:** threaded CameraReader, lag demo (naive p50 20 s vs reader 22 ms), 30-min phone soak (0 reconnects), MediaMTX fake camera.
- **Phase 2 detection:** YOLO26m FP16 (mAP50-95 0.527, 5.4 ms, 266 MB VRAM by nvidia-smi). Provisional until laptop benchmark.
- **Phase 3 tracking:** ByteTrack (`trackers` package). MOT17 static: HOTA 36.9 vs IoU baseline 31.0; ID switches 106 vs 189. imgsz 1280 → HOTA 49.3 (candidate).

## Phase 4 face recognition: done
Public data only (LFW). Nothing enrolled, no private faces or embeddings stored.
  - [x] insightface 2.1 + onnxruntime-gpu 1.31.1. GPU provider works after preloading the CUDA 13 libs that torch ships (+ `nvidia-curand`). Rough check: ArcFace R50 4.2 ms GPU vs 23 ms CPU.
  - [x] LFW downloaded: 5749 people, 13,233 images, official pairs.txt (6000 pairs).
  - [x] `vision/face.py`: SCRFD + ArcFace wrapper (GPU, CPU fallback with a warning), alignment, quality gate (size, score, blur, yaw, pitch).
  - [x] `vision/face_gallery.py` + `scripts/enrol_face.py`: enrolment and matching. Refuses to run unless HG_PRIVATE_MACHINE=1, and refuses to save inside the repo. **Nobody enrolled.**
  - [x] Tests: 49 pass (12 new face tests: random vectors, plus one LFW smoke test).
  - [x] LFW evaluation (buffalo_l): official 10-fold accuracy 99.65% ± 0.26; all pairs (87M impostor): TAR 0.99914 @ FAR 1e-3, 0.99900 @ 1e-4, 0.99868 @ 1e-5. buffalo_s: 99.33%, TAR 0.9953 @ 1e-5. ROC: docs/images/phase4_lfw_roc.png.
  - [x] Threshold 0.33 (FAR 1e-5 point). Gate from degradation tests: TAR 0.989 at 32 px faces, 0.70 at 12 px; blur sigma 3 -> 0.962.
  - [x] Final gate on clean LFW: 95.4 % pass. Metrics written to docs/metrics.md.
  - [x] VRAM (nvidia-smi): buffalo_l 566 MB, buffalo_s 206 MB, buffalo_l + YOLO26m in one process 754 MB (budget 5 GB). Face detect 9.1 ms + embed 4.0 ms per face.
  - [x] decisions.md: model, ORT packaging, no batching, threshold 0.33, gate, enrolment/privacy.
  - [x] docs/concepts/phase4_face.md (10 interview Q&As), CLAUDE.md status.
  - [x] Face models: buffalo_l (SCRFD-10G + ArcFace R50) and buffalo_s (SCRFD-500M + MobileFaceNet) in ~/hg-data/weights/insightface.

## Failed / skipped
- Batched ArcFace calls: each change of batch size took ~45 ms (ORT CUDA). Fixed by embedding one face per call (p95 64 -> 7.9 ms).
- insightface pulls in CPU `onnxruntime`, which overwrote the GPU build. Fixed with a uv override in pyproject.toml.
- ORT CUDA provider first failed: `libcublasLt.so.13` not found. Fixed by preloading from the venv's nvidia/cu13 folder.
- Glass-to-glass latency test and home clips: skipped (shared lab), TODO later.

## Next
- Phase 5 body ReID (OSNet), waiting for your go.
- Later at home: check threshold 0.33 and the gate with my own face on the door camera (CCTV faces score lower than LFW).
