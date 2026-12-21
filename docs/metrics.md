# Metrics

Benchmark and experiment results. Every number comes from a real run, with the machine, command and date next to it.

**Machines**
- **lab PC, RTX 2000 Ada 16 GB**: host `worker1`, Intel Xeon w5-2565X, 64 GB RAM, Ubuntu 24.04.4, NVIDIA driver 595.99.02, Python 3.12.3, torch 2.15.0+cu132, ultralytics 8.4.192, opencv-python 5.0.0.93.
- **laptop RTX 4060 8 GB**: Windows + WSL2 Ubuntu-24.04. Not measured yet (after graduation).

## Ingestion (Phase 1)

| Metric | Machine | Value | Command | Date |
|---|---|---|---|---|
| glass-to-glass latency | - | **TODO: pending, do later with phone and PC on the same network** | `uv run python scripts/latency_stopwatch.py` | - |

### Lag demo: naive loop vs CameraReader (live phone stream)

Source: phone (IP Webcam app), `rtsp://<phone>:8080/h264_ulaw.sdp`, 1280x720, 30 fps, RTSP over TCP, college Wi-Fi.
Both loops simulate a slow model with `time.sleep(0.1)` per frame, 60 s each.
Lag = (PC time - stream PTS) minus the minimum of that value within the run, i.e. the delay the loop *adds*. It is not glass-to-glass latency.

| Machine | Mode | Frames processed | Lag p50 | Lag p95 | Lag max | Frame age p50 / p95 (reader only) |
|---|---|---|---|---|---|---|
| lab PC, RTX 2000 Ada 16 GB | naive `VideoCapture.read()` | 592 | 20 066 ms | 38 142 ms | 40 152 ms (still growing at the end) | - |
| lab PC, RTX 2000 Ada 16 GB | `CameraReader` (latest-frame slot) | 600 (of 1816 received) | 22 ms | 39 ms | 760 ms (one spike) | 18 ms / 34 ms |
| laptop RTX 4060 8 GB | | | | | | |

- Command: `uv run python scripts/lag_demo.py --seconds 60 --work-ms 100`. Date: 2026-10-30, naive 17:26:55 to 17:27:55, reader 17:27:56 to 17:28:56. Raw CSV: `~/hg-data/logs/lag_demo_20261030_172856.csv`.
- Caveat: short smoke tests opened a second RTSP connection to the phone during part of the runs: a 15 s soak test during the naive run, and a 6 s recording during the reader run.
- Reading: the naive loop processes 10 fps from a 30 fps stream, so it falls 20 frames (about 0.67 s) further behind every second. After 60 s the picture was 40 s old. The reader drops the frames it can't use and stays within about 40 ms.

### Soak test: 30 minutes on the live phone stream

| Machine | Source | Duration | Frames | Mean fps | fps per 10 s row (min / median / max) | Worst frame age in any 10 s window (median / max) | Stale samples | Reconnects | Failed attempts | Process RSS (first / last) | CPU % (median, 1 core = 100) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lab PC, RTX 2000 Ada 16 GB | phone, live Wi-Fi, 1280x720 | 1800 s | 54 016 | 30.0 | 28.03 / 29.76 / 32.13 | 31.4 ms / 155.5 ms | 0 | 0 | 0 | 149.0 / 156.7 MB | 20.8 |
| lab PC, RTX 2000 Ada 16 GB | replay (fake RTSP, coco_loop.mp4) | 300 s | 9 015 | 30.0 | 29.32 / 29.78 / 29.98 | 17.7 ms / 45.9 ms | 0 | 0 | 0 | 149.3 / 150.4 MB | 14.1 |
| laptop RTX 4060 8 GB | | | | | | | | | | | |

- Phone soak: `uv run python scripts/soak_test.py --camera phone --minutes 30 --interval 10`, 2026-10-30 from 17:29:07 to 17:59:08, on the live phone stream. CSV: `~/hg-data/logs/soak_phone_20261030_172907.csv`. The phone also served other clients for short periods during the run: a 10 s stopwatch-window smoke test at about 17:45, plus a stopwatch window opened by hand (a screenshot from it was saved at 17:49:32).
- Replay check: `uv run python scripts/soak_test.py --camera replay --minutes 5 --interval 10`, 2026-10-30 from 17:56:38 to 18:01:39, with `scripts/fake_camera.py` serving `rtsp://127.0.0.1:8554/cam1`. CSV: `~/hg-data/logs/soak_replay_20261030_175638.csv`.
- Reading: no disconnects or freezes in 30 minutes. Memory grew 7.7 MB in steps (152.8 MB by 17:31, 156.5 MB by 17:39, 156.7 MB from 17:51) and stayed flat in between. That looks like buffers settling, not steady leak growth, but a multi-hour soak on the laptop should confirm it.

## Detection (Phase 2)

**Data sources.** Speed numbers (FPS, per-stage latency, VRAM) use the **synthetic video** `~/hg-data/videos/coco_loop.mp4`: 60 public COCO val2017 images that contain our classes, letterboxed to 1280x720, each held 1 s, 30 fps, built by `scripts/make_coco_video.py`. Every 5th frame was used, so 50 warm-up + 300 timed frames cover the 60 images. **Accuracy comes from the COCO val2017 mAP**: Ultralytics val on all 5000 images (2090 without any of our classes), 13 376 boxes of person / bicycle / car / motorcycle, imgsz 640, conf 0.001. The synthetic video is not used for accuracy. No home footage was used.

Setup: batch 1 (like the live pipeline), imgsz 640, conf 0.35, classes filtered to the 4. "total" is wall time around the whole `Detector.detect_timed()` call. pre / infer / post are Ultralytics' own GPU-synchronised stage timers. Process VRAM = what `nvidia-smi` charges to the benchmark process (CUDA context + PyTorch pool), read after the timed loop and before mAP val. Each row ran in its own fresh process.

| Machine | Model | Prec. | FPS | total p50 / p95 ms | pre p50 ms | infer p50 / p95 ms | post p50 ms | Process VRAM MB | torch peak alloc MB | mAP50-95 | mAP50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lab PC, RTX 2000 Ada 16 GB | yolo26n | FP32 | 203.5 | 4.8 / 5.6 | 0.6 | 3.3 / 3.5 | 0.6 | 202 | 50 | 0.403 | 0.632 |
| lab PC, RTX 2000 Ada 16 GB | yolo26n | FP16 | 205.1 | 4.8 / 5.2 | 0.6 | 3.3 / 3.5 | 0.6 | 206 | 41 | 0.402 | 0.630 |
| lab PC, RTX 2000 Ada 16 GB | yolo26s | FP32 | 201.7 | 4.9 / 5.7 | 0.6 | 3.3 / 3.9 | 0.6 | 246 | 84 | 0.486 | 0.717 |
| lab PC, RTX 2000 Ada 16 GB | yolo26s | FP16 | 201.2 | 4.9 / 5.3 | 0.6 | 3.4 / 3.6 | 0.6 | 216 | 58 | 0.486 | 0.718 |
| lab PC, RTX 2000 Ada 16 GB | yolo26m | FP32 | 130.6 | 7.6 / 7.8 | 0.6 | 6.1 / 6.2 | 0.6 | 340 | 134 | 0.527 | 0.763 |
| lab PC, RTX 2000 Ada 16 GB | **yolo26m** | **FP16** | 182.7 | 5.4 / 5.6 | 0.6 | 4.0 / 4.0 | 0.6 | 266 | 83 | 0.527 | 0.763 |
| laptop RTX 4060 8 GB | | | | | | | | | | | |

Per-class mAP50-95 (COCO val2017):

| Machine | Model | Prec. | person | bicycle | car | motorcycle |
|---|---|---|---|---|---|---|
| lab PC, RTX 2000 Ada 16 GB | yolo26n | FP32 | 0.517 | 0.291 | 0.371 | 0.431 |
| lab PC, RTX 2000 Ada 16 GB | yolo26n | FP16 | 0.517 | 0.290 | 0.370 | 0.431 |
| lab PC, RTX 2000 Ada 16 GB | yolo26s | FP32 | 0.596 | 0.370 | 0.469 | 0.509 |
| lab PC, RTX 2000 Ada 16 GB | yolo26s | FP16 | 0.596 | 0.369 | 0.469 | 0.510 |
| lab PC, RTX 2000 Ada 16 GB | yolo26m | FP32 | 0.631 | 0.410 | 0.521 | 0.546 |
| lab PC, RTX 2000 Ada 16 GB | yolo26m | FP16 | 0.630 | 0.410 | 0.520 | 0.548 |
| laptop RTX 4060 8 GB | | | | | | |

- Command: `uv run python scripts/benchmark_detect.py`, 2026-10-30, 18:02:45 to 18:06:16. Raw results: `~/hg-data/logs/benchmark_detect_20261030_180245.json`.
- **Model choice (yolo26m FP16) is provisional until the laptop benchmark and full pipeline** (phase 9).
- **VRAM budget check:** the largest detector process used 340 MB (yolo26m FP32), and the chosen yolo26m FP16 used 266 MB. Both are far under the 5 GB runtime budget, leaving room for face, ReID and pose models (phases 4–8). This covers the detector alone; the full pipeline must be re-checked in phase 9.
- Reading: n and s run at the same speed (about 3.3 ms inference). At batch 1 on this GPU, both are limited by fixed per-call overhead (kernel launches, Python), not by compute, so FP16 doesn't help them either. Only m is big enough for FP16 to pay off (6.1 → 4.0 ms). FP16 changed mAP by at most 0.002.

### Real VRAM of the live detector (nvidia-smi, per process)

| Machine | Model | Source | nvidia-smi per-process VRAM (peak / median) | PyTorch peak allocated | PyTorch peak reserved | Detect p50 / p95 ms |
|---|---|---|---|---|---|---|
| lab PC, RTX 2000 Ada 16 GB | yolo26m FP16 | replay, 1280x720 30 fps, 120 s, 3600 frames | **266 MB / 266 MB** (230 samples, 0.5 s apart) | 83 MB | 124 MB | 9.0 / 10.6 |
| laptop RTX 4060 8 GB | | | | | | |

- Command: `uv run python scripts/vram_watch.py -- uv run python scripts/run_detect_live.py --camera replay --headless --seconds 120`, 2026-10-30 18:20:53 to 18:23:01, with `scripts/fake_camera.py` running. The MOT17 download was running at the same time, which likely explains why detect p50 is higher than the 7.7 ms of the earlier live run.
- The nvidia-smi number includes the CUDA context, cuDNN/cuBLAS workspaces and PyTorch's cache, so it is about 3x PyTorch's tensor count (83 MB). Budget check: 266 MB of 5120 MB.

### Live pipeline (CameraReader → Detector) on the fake RTSP camera

| Machine | Model | Source | Duration | Processed fps | detect p50 / p95 ms | Frame age when the result is ready p50 / p95 ms | Reconnects |
|---|---|---|---|---|---|---|---|
| lab PC, RTX 2000 Ada 16 GB | yolo26n FP16 | replay, coco_loop.mp4 1280x720 30 fps | 30 s | 30.0 | 7.5 / 8.8 | 8.0 / 9.5 | 0 |
| lab PC, RTX 2000 Ada 16 GB | yolo26m FP16 | replay, coco_loop.mp4 1280x720 30 fps | 60 s | 30.0 | 7.7 / 9.3 | 8.2 / 9.7 | 0 |
| laptop RTX 4060 8 GB | | | | | | | |

- Commands: `uv run python scripts/run_detect_live.py --camera replay --model yolo26n.pt --headless --seconds 30` (2026-10-30, about 18:02) and `uv run python scripts/run_detect_live.py --camera replay --headless --seconds 60` (2026-10-30, 18:07), with `scripts/fake_camera.py` running.
- Reading: the detector keeps up with every frame of a 30 fps camera. Detect time here is about 2–3 ms higher than in the offline benchmark, because the reader thread decodes H.264 at the same time and competes for CPU and the GIL.

## Tracking (Phase 3)

**Data:** MOT17 train (public), 7 sequences, 5316 frames, with ground truth. Static camera: MOT17-02, 04, 09 (closest to CCTV). Moving camera: MOT17-05, 10, 11, 13. Each sequence runs at its own frame rate from `seqinfo.ini` (30 fps, except 05 at 14 fps and 13 at 25 fps).
**Detections:** our own YOLO26 (person class only, conf ≥ 0.05, FP16), run once per model and input size and cached in `~/hg-data/tracking/dets/`. Not the MOT17 public detections.
**Scoring:** TrackEval 1.3.0 (`MotChallenge2DBox`, MOT17 preprocessing that removes boxes on distractor classes), scores combined per group. HOTA/DetA/AssA are the mean over TrackEval's 19 localisation thresholds. IDF1 and MOTA use IoU 0.5.
**Tracker settings** unless the row says otherwise (`configs/tracker.yaml`): ByteTrack (`trackers` 2.6.1), activation 0.5, high/low split 0.5, low floor 0.1, lost-track buffer 30, min IoU 0.2, 2 frames to confirm. IoU baseline: greedy, IoU ≥ 0.3, activation 0.5, max 5 missed frames, no motion model.
**Tracker FPS** = frames / time spent inside `tracker.update()` only (detector excluded, CPU), averaged over all 7 sequences.

| Machine | Experiment | Detector | Stride | Group | HOTA | DetA | AssA | IDF1 | MOTA | ID sw. | FP | FN | Tracker FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lab PC, RTX 2000 Ada 16 GB | IoU baseline | yolo26m@640 | 1 | static | 31.0 | 21.6 | 44.6 | 30.5 | 23.0 | 189 | 1139 | 53672 | 9428 |
| lab PC, RTX 2000 Ada 16 GB | IoU baseline | yolo26m@640 | 1 | moving | 39.9 | 37.5 | 42.7 | 46.0 | 40.7 | 622 | 2104 | 21492 | 9428 |
| lab PC, RTX 2000 Ada 16 GB | **ByteTrack (chosen)** | yolo26m@640 | 1 | static | **36.9** | 27.5 | 49.8 | **40.4** | **29.4** | **106** | 2079 | 48277 | 2337 |
| lab PC, RTX 2000 Ada 16 GB | **ByteTrack (chosen)** | yolo26m@640 | 1 | moving | **42.8** | 40.6 | 45.6 | **51.5** | **43.2** | **250** | 3858 | 19088 | 2337 |
| lab PC, RTX 2000 Ada 16 GB | ByteTrack, no low-conf stage | yolo26m@640 | 1 | static | 32.4 | 21.4 | 49.1 | 33.3 | 23.0 | 91 | 1076 | 53824 | 2901 |
| lab PC, RTX 2000 Ada 16 GB | ByteTrack, no low-conf stage | yolo26m@640 | 1 | moving | 41.4 | 37.0 | 46.7 | 50.0 | 41.2 | 211 | 1887 | 21929 | 2901 |
| lab PC, RTX 2000 Ada 16 GB | ByteTrack, buffer 10 | yolo26m@640 | 1 | static | 36.9 | 27.3 | 50.1 | 40.2 | 29.3 | 109 | 1958 | 48488 | 2407 |
| lab PC, RTX 2000 Ada 16 GB | ByteTrack, buffer 10 | yolo26m@640 | 1 | moving | 42.8 | 40.6 | 45.7 | 51.3 | 43.3 | 250 | 3753 | 19158 | 2407 |
| lab PC, RTX 2000 Ada 16 GB | ByteTrack, buffer 90 | yolo26m@640 | 1 | static | 36.9 | 27.5 | 49.7 | 40.4 | 29.4 | 108 | 2110 | 48267 | 2114 |
| lab PC, RTX 2000 Ada 16 GB | ByteTrack, buffer 90 | yolo26m@640 | 1 | moving | 42.8 | 40.7 | 45.5 | 51.4 | 43.3 | 252 | 3876 | 19045 | 2114 |
| lab PC, RTX 2000 Ada 16 GB | ByteTrack | yolo26n@640 | 1 | static | 31.6 | 22.3 | 44.9 | 33.4 | 23.4 | 114 | 2350 | 52265 | 2597 |
| lab PC, RTX 2000 Ada 16 GB | ByteTrack | yolo26n@640 | 1 | moving | 37.8 | 33.0 | 43.7 | 45.0 | 36.0 | 160 | 2416 | 23569 | 2597 |
| lab PC, RTX 2000 Ada 16 GB | ByteTrack (extra) | yolo26m@1280 | 1 | static | 49.3 | 47.4 | 51.7 | 56.8 | 48.7 | 230 | 6921 | 29521 | 1687 |
| lab PC, RTX 2000 Ada 16 GB | ByteTrack (extra) | yolo26m@1280 | 1 | moving | 43.9 | 45.7 | 43.0 | 52.7 | 44.0 | 438 | 7762 | 14672 | 1687 |
| lab PC, RTX 2000 Ada 16 GB | ByteTrack, every 2nd frame | yolo26m@640 | 2 | static | 36.7 | 27.5 | 49.0 | 39.8 | 29.3 | 95 | 1006 | 24167 | 2284 |
| lab PC, RTX 2000 Ada 16 GB | ByteTrack, every 2nd frame | yolo26m@640 | 2 | moving | 41.3 | 38.9 | 44.3 | 49.8 | 40.5 | 345 | 1720 | 10086 | 2284 |
| lab PC, RTX 2000 Ada 16 GB | IoU baseline, every 2nd frame | yolo26m@640 | 2 | static | 31.9 | 21.5 | 47.5 | 32.2 | 22.8 | 145 | 575 | 26843 | 9045 |
| lab PC, RTX 2000 Ada 16 GB | IoU baseline, every 2nd frame | yolo26m@640 | 2 | moving | 37.1 | 37.6 | 37.0 | 42.5 | 37.9 | 906 | 1039 | 10751 | 9045 |
| laptop RTX 4060 8 GB | ByteTrack (chosen) | | | | | | | | | | | | |

Detector time per frame while building the caches (p50, 1920x1080 images except MOT17-05 at 640x480): yolo26m@640 5.6 ms, yolo26n@640 5.0 ms, yolo26m@1280 15.4 ms.

- Command: `uv run python scripts/eval_tracking.py`, 2026-10-30, 18:28:56 to 18:33:25. Raw results: `~/hg-data/logs/eval_tracking_20261030_183136.json`. The detection caches for yolo26m@640 were made by the first run at 18:28 (`--experiments bytetrack iou_baseline`, same numbers).
- **Stride 2:** the ground truth is subsampled to the same frames, so FP/FN/IDSW are counted over half as many frames. Compare HOTA/IDF1/MOTA, not raw counts.
- These experiments use the train set: there is no separate validation split, so "chosen" means "best of a few sensible settings", not tuned to the last decimal.

**Reading:**
- **ByteTrack vs IoU baseline:** better on every quality metric. Static: HOTA +5.9, IDF1 +9.9, MOTA +6.4, ID switches 189 → 106. Moving: ID switches 622 → 250. The baseline's tracker FPS is higher (9428 vs 2337), but at 0.43 ms per frame ByteTrack costs nothing next to the 5.6 ms detector.
- **Low-confidence stage:** turning it off loses 4.5 HOTA / 7.1 IDF1 / 6.4 MOTA on static cameras, almost all through 5547 more misses (FN). Its slightly lower ID-switch count (91 vs 106) is only because it tracks fewer people.
- **Lost-track buffer** (10 / 30 / 90 frames) changed nothing beyond ±0.2. MOT17's occlusions are mostly short, so home footage with longer occlusions (parked car, pillar) is where this needs re-checking.
- **yolo26n vs yolo26m detections:** n loses 5.3 HOTA (static) and 5.0 (moving) for only 0.6 ms per frame saved. Detection quality matters more than the tracker settings.
- **imgsz 1280 (extra experiment):** on static cameras HOTA 36.9 → 49.3, IDF1 40.4 → 56.8, MOTA 29.4 → 48.7, because small, distant people are found (FN 48277 → 29521). The cost is 15.4 ms vs 5.6 ms per frame. This is a strong candidate for wide-angle home cameras; decide in phase 9 with the laptop budget (VRAM at 1280 not measured yet).
- **Every 2nd frame:** static cameras barely notice (HOTA 36.9 → 36.7). On moving cameras ByteTrack drops 1.5 HOTA, and ID switches go up even though there are half as many frames (250 → 345). The IoU baseline suffers much more (906 ID switches), because objects move twice as far between frames and only a motion model can follow them. For fixed home cameras, processing every 2nd frame is an acceptable way to fit more cameras.

### Live tracking on the fake RTSP camera

| Machine | Pipeline | Source | Duration | Processed fps | Detect p50 / p95 ms | Track p50 / p95 ms | Reconnects |
|---|---|---|---|---|---|---|---|
| lab PC, RTX 2000 Ada 16 GB | yolo26m FP16 (conf 0.1) + ByteTrack, every frame | replay, coco_loop.mp4 1280x720 30 fps | 60 s | 30.0 | 8.5 / 10.0 | 0.40 / 0.61 | 0 |
| lab PC, RTX 2000 Ada 16 GB | same, every 2nd frame | replay, coco_loop.mp4 1280x720 30 fps | 60 s | 15.0 | 9.2 / 11.0 | 0.47 / 0.69 | 0 |
| laptop RTX 4060 8 GB | | | | | | | |

- Commands: `uv run python scripts/run_track_live.py --camera replay --headless --seconds 60` and the same with `--stride 2`, 2026-10-30 from 18:34:39, with `scripts/fake_camera.py` running.
- The replay video is a slideshow (a new COCO image every second), so it shows that the pipeline runs and keeps up. It says nothing about ID quality; that comes from the MOT17 table above.

## Face recognition (Phase 4)

**Data:** LFW (public figures from news photos), 13,233 images of 5,749 people, original 250×250 colour images (figshare copy, sha256 `055f7d9c…a8d536c0`). No private faces were used; nobody is enrolled.
**Models:** InsightFace packs (ONNX, run with onnxruntime-gpu 1.31.1, CUDA provider): **buffalo_l** = SCRFD-10G detector + ArcFace ResNet-50 (WebFace600K); **buffalo_s** = SCRFD-500M + MobileFaceNet (WebFace600K). Detector input 640×640, det_thresh 0.5.
**Per image:** detect, keep the face nearest the image centre (LFW is centred on the labelled person), align to 112×112 with the 5 landmarks, embed, L2-normalise. Score = cosine similarity. An image with no face counts as a non-match in every pair it is in.

### Verification accuracy on LFW

| Machine | Model | No face found | Official 10-fold accuracy (6000 pairs) | TAR @ FAR 1e-3 (thr) | TAR @ FAR 1e-4 (thr) | TAR @ FAR 1e-5 (thr) | At thr 0.33: TAR / FAR |
|---|---|---|---|---|---|---|---|
| lab PC, RTX 2000 Ada 16 GB | **buffalo_l (chosen)** | 18 of 13,233 | **99.65 % ± 0.26** | 0.99914 (0.208) | **0.99900 (0.270)** | 0.99868 (0.333) | 0.99870 / 1.10e-5 |
| lab PC, RTX 2000 Ada 16 GB | buffalo_s | 15 of 13,233 | 99.33 % ± 0.42 | 0.99884 (0.234) | 0.99813 (0.297) | 0.99529 (0.361) | 0.99719 / 3.10e-5 |
| laptop RTX 4060 8 GB | buffalo_l | | | | | | |

- **TAR/FAR columns use all pairs**, not the official list: every same-person pair (242,124 genuine) and every different-person pair (87,069,381 impostor) among the 13,215 images where buffalo_l found a face. The official list has only 3000 impostor pairs, too few to measure FAR 1e-4. Thresholds are read from a histogram with 0.0005-wide bins.
- **With the quality gate** (`configs/face.yaml`: face ≥ 32 px, det score ≥ 0.6, sharpness ≥ 15, |yaw| ≤ 0.7, |pitch| ≤ 0.6), 95.4 % of the LFW faces pass (12,602 images). buffalo_l then gives TAR 0.99926 at FAR 1e-5 (thr 0.333), and 0.99929 / FAR 1.09e-5 at thr 0.33. Rejections: 397 turned, 204 tilted, 9 low score, 6 blurry, 0 small (one face can fail several checks).
- Command: `uv run python scripts/eval_face_lfw.py --degrade`, 2026-11-01, finished 02:30:10. Raw results: `~/hg-data/logs/eval_face_lfw_20261101_023010.json`. ROC plot: `docs/images/phase4_lfw_roc.png`. Earlier runs at 02:07 and 02:18 (same embeddings, earlier gate settings) gave identical accuracy and ROC numbers.
- **Label noise limits the low-FAR end:** 124 impostor pairs score above 0.5 with buffalo_l. The top ones are the same photo filed under two names (Bart_Hendricks_0001 / Ricky_Ray_0001 and Carlos_Beltran_0001 / Raul_Ibanez_0001 both score 1.000), one person under two spellings (Choi_Sung-hong / Sung_Hong_Choi), and group photos where the centred face is someone else (Abdullah_Gul / Recep_Tayyip_Erdogan). So FAR below ~1e-6 is not measurable on LFW.

![LFW ROC](images/phase4_lfw_roc.png)

### Degraded probe vs clean photo (buffalo_l, threshold 0.33)

Image B of each official pair is degraded; image A stays clean, like a CCTV face compared with a good enrolment photo. "Resolution N px": the image is shrunk so the face box is N px across, then scaled back to 250×250 (detail lost, detector input unchanged). TAR/FAR at thr 0.33 come from the 3000 genuine / 3000 impostor official pairs.

| Probe | Median sharpness | Passes gate | TAR @ 0.33 | False accepts (of 3000) | 10-fold acc. | Mean genuine score |
|---|---|---|---|---|---|---|
| clean (reference) | 187 (all LFW) | 95.4 % | 0.9987 (all pairs) | — | 99.65 % | 0.67 |
| resolution 64 px | 83.3 | 94.8 % | 0.9907 | 0 | 99.65 % | 0.663 |
| resolution 48 px | 63.0 | 95.0 % | 0.9907 | 0 | 99.63 % | 0.659 |
| resolution 32 px | 39.1 | 95.0 % | 0.9887 | 0 | 99.63 % | 0.637 |
| resolution 24 px | 26.3 | 0 % (small) | 0.9823 | 0 | 99.55 % | 0.593 |
| resolution 16 px | 14.2 | 0 % | 0.9320 | 0 | 99.35 % | 0.480 |
| resolution 12 px | 9.3 | 0 % | 0.7003 | 0 | 98.62 % | 0.373 |
| Gaussian blur σ 1 | 59.0 | 94.6 % | 0.9907 | 0 | 99.63 % | 0.660 |
| Gaussian blur σ 2 | 17.9 | 66.1 % | 0.9850 | 0 | 99.57 % | 0.618 |
| Gaussian blur σ 3 | 8.8 | 9.2 % | 0.9620 | 0 | 99.47 % | 0.533 |
| Gaussian blur σ 4 | 5.9 | 1.1 % | 0.8763 | 0 | 99.15 % | 0.447 |

- Same command and run as above (`--degrade`).
- **Reading:** genuine scores fall steadily with resolution and blur, while impostor pairs stay below 0.33 (0 false accepts in every row; 3000 impostor pairs can only show FAR < ~1e-3). So bad faces mainly cause **misses**, not false accepts. The 10-fold accuracy hides this because it re-picks the threshold; TAR at our fixed threshold shows it. The gate rejects faces below 32 px and sharpness below 15, which is before TAR drops under ~0.98.
- **Pose:** genuine official pairs binned by the larger |yaw| of the two faces: mean score 0.673 (0–0.15), 0.677 (0.15–0.3), 0.674 (0.3–0.45), 0.676 (0.45–0.6), 0.653 (> 0.6; 334 pairs). LFW has few true profiles, so this only shows that moderate turns are harmless.

### Speed and VRAM

| Machine | Pipeline | Images in 60 s | Face detect p50 / p95 ms | Embed per face p50 / p95 ms | YOLO p50 / p95 ms | VRAM (nvidia-smi, per process) |
|---|---|---|---|---|---|---|
| lab PC, RTX 2000 Ada 16 GB | **buffalo_l** | 4463 (4798 faces) | 9.1 / 10.0 | 4.0 / 7.9 | — | **566 MB** |
| lab PC, RTX 2000 Ada 16 GB | buffalo_s | 11817 (12667 faces) | 4.1 / 4.6 | 0.8 / 1.5 | — | 206 MB |
| lab PC, RTX 2000 Ada 16 GB | **buffalo_l + yolo26m FP16 in one process** | 2838 (3057 faces) | 8.9 / 9.8 | 3.9 / 7.9 | 7.7 / 8.6 | **754 MB** |
| laptop RTX 4060 8 GB | | | | | | |

- Commands: `uv run python scripts/vram_watch.py -- uv run python scripts/benchmark_face.py --seconds 60` (then `--pack buffalo_s`, then `--with-detector`), 2026-11-01 after 03:20. 500 LFW images (every 26th), read into memory once; SCRFD input 640. Driver 595.99.02.
- "Embed per face" times only images where a face passed the gate. Face detection runs on the whole 250×250 image, resized to 640.
- **Batching fix:** a first run batched all faces of an image in one ArcFace call and got embed p95 64.3 ms and 636 MB (buffalo_l). Every call whose batch size differed from the previous one took ~45 ms (ORT CUDA provider; neither arena nor cuDNN search options changed it). `FaceAnalyzer.embed` now runs one face per call. The table above is after the fix.
- **Budget:** face (buffalo_l) + YOLO26m together use 754 MB, well inside the 5 GB runtime budget. Each ORT session starts its own CUDA context, so two ORT models + PyTorch are three contexts; one TensorRT engine set in phase 9 should be smaller.
- YOLO26m takes 7.7 ms here vs 5.4 ms in the Phase 2 benchmark: it shares the GPU with the ORT models in the same loop, and these are tiny 250×250 images letterboxed to 640.

## Body ReID (Phase 5)

**Data:** Market-1501 v15.09.15 (public; 6 cameras outside a supermarket at Tsinghua University). Standard test split: 3,368 query crops vs 15,913 gallery crops (19,732 minus 3,819 junk; the 2,793 distractors stay in). Gallery crops of the same person from the query's own camera are ignored, as in the standard protocol. Downloaded from a Hugging Face mirror (original host offline), SHA-256 `416bb77b…ab928fe96`; image counts match the published split.
**Models:** OSNet weights from the author's Hugging Face repo (kaiyangzhou/osnet), **trained on MSMT17, not Market-1501**, so this is a **cross-domain** test (new place, new cameras, new people), like a home camera. torchreid 1.4.0 (official repo, commit f8cd150). Input 256×128, cosine distance on L2-normalised features. Ranking by `torchreid.metrics.evaluate_rank` (Cython).

### Market-1501 query/gallery (cross-domain)

| Machine | Model | Precision | Rank-1 | Rank-5 | Rank-10 | mAP | ms per crop, batch 1 / 8 / 32 | VRAM (nvidia-smi) |
|---|---|---|---|---|---|---|---|---|
| lab PC, RTX 2000 Ada 16 GB | osnet_x1_0 | FP16 | 66.3 % | 80.7 % | 85.8 % | 40.0 % | 5.7 / 1.12 / 1.81 | 366 MB |
| lab PC, RTX 2000 Ada 16 GB | osnet_x0_25 | FP16 | 60.1 % | 77.6 % | 83.1 % | 33.7 % | 6.0 / 1.19 / 1.08 | 194 MB |
| lab PC, RTX 2000 Ada 16 GB | **osnet_ain_x1_0 (chosen)** | FP16 | **70.0 %** | **84.1 %** | **88.4 %** | **43.3 %** | 6.3 / 1.22 / 1.30 | 364 MB |
| lab PC, RTX 2000 Ada 16 GB | osnet_ain_x1_0 | FP32 | 70.0 % | 84.0 % | — | 43.3 % | — / 2.44 / — | — |
| lab PC, RTX 2000 Ada 16 GB | osnet_ain_x1_0 + flip averaging | FP16 | 70.5 % | 84.1 % | — | 43.6 % | 11.8 / 1.88 / — | — |
| laptop RTX 4060 8 GB | osnet_ain_x1_0 | FP16 | | | | | | |

- Commands: `uv run python scripts/vram_watch.py -- uv run python scripts/eval_reid_market.py --model <model>`, then `--model osnet_ain_x1_0 --fp32` and `--flip --figure docs/images/phase5_market_ranked.png`, 2026-11-01 03:45–03:50. Raw results in `~/hg-data/logs/`: `eval_reid_osnet_x1_0_20261101_034602.json`, `eval_reid_osnet_x0_25_20261101_034633.json`, `eval_reid_osnet_ain_x1_0_20261101_034717.json` (FP16), `_034843.json` (FP32), `_034942.json` (flip).
- **Sanity check:** the OSNet-AIN paper (Zhou et al., TPAMI 2021) reports MSMT17 → Market-1501 Rank-1 70.1 / mAP 43.3. We get 70.0 / 43.3.
- ms per crop = GPU-synchronised time of one `embed()` call divided by the batch size (median of 30). Batch 1 is dominated by fixed per-call cost; batches of 8+ cost ~1.2 ms per crop. The batch-32 numbers are noisy (x1_0 slower than at batch 8), probably from other GPU load; not re-run.
- VRAM is the peak per-process nvidia-smi value while embedding the 19k crops in batches of 32.

![Ranked examples (synthetic people)](images/synthetic_reid_ranked.png)

_Since 2026-12-09 this picture uses drawn people (`scripts/make_synthetic_figures.py`), not Market-1501 crops (research-use terms, real faces); the numbers above are Market-1501's. It shows the same effect: the wrong matches (red) wear the same shirt._

Example ranks (osnet_ain_x1_0 with flip; query on the left, top-10 gallery, green = same person, red = different). The red ones are mostly people in similar clothes (checked shirts, yellow T-shirts), which is what body ReID cannot tell apart.

**Pair scores (osnet_ain_x1_0, cross-camera query × gallery pairs):** 49,649 genuine pairs (mean cosine 0.733) vs 44.1 million impostor pairs (mean 0.462); impostors include the 0000 distractor crops. TAR at FAR 1e-2 = 0.687 (thr 0.691), at FAR 1e-3 = 0.378 (thr 0.771), at FAR 1e-4 = 0.164 (thr 0.829). For comparison, faces (Phase 4) give TAR 0.9987 at FAR 1e-5. **One body crop against another is a weak verifier**; the identity logic therefore averages a whole track and compares it with only the few people confirmed today.

### Identity carried across cameras (Market-1501 simulation)

`uv run python scripts/demo_reid_identity.py` (2026-11-01, 03:55:15; raw: `~/hg-data/logs/demo_reid_identity_20261101_035515.json`). One simulated day: one Market camera plays the door. N people are named there by **simulated** face matches (Market has no usable faces; the face step is measured in Phase 4), and their door crops go into the same-day gallery. Each then appears on another camera as a new track (up to 8 crops, averaged). N strangers who were never at the door also appear. 300 days per setting, using the real `IdentityResolver`. Thresholds are chosen on even person ids and reported on odd ids.

| Setting (osnet_ain_x1_0) | People | Family named correctly | Family named wrongly | Family not named | Strangers given a family name |
|---|---|---|---|---|---|
| sweep pick: thr 0.80, margin 0 | even ids, 4 family | 75.3 % | 0.25 % | 24.5 % | 1.1 % |
| sweep pick: thr 0.80, margin 0 | **held-out** odd ids, 4 family | 73.7 % | 0.33 % | 26.0 % | 0.8 % |
| **configs/identity.yaml: thr 0.80, margin 0.05** | **held-out**, 4 family | **73.3 %** | **0.17 %** | 26.5 % | **0.8 %** |
| same | held-out, 2 family | 71.5 % | 0.0 % | 28.5 % | 0.5 % |
| same | held-out, 4 family | 71.7 % | 0.08 % | 28.3 % | 1.3 % |
| same | held-out, 8 family | 71.3 % | 0.13 % | 28.5 % | 2.0 % |

(The 2/4/8 rows use a different set of random days, seed 3, than the first held-out rows, seed 2.)

- **Sweep rule** (set before running): the most "correct" among settings with ≤ 2 % strangers named and ≤ 2 % family named wrongly. Lower thresholds name more family members but also more strangers: thr 0.70 gives 95.8 % correct but 15.6 % of strangers named; thr 0.85 gives 51.3 % and 0.1 %.
- **Margin 0.05 instead of the sweep's 0:** nearly the same on these numbers (73.3 vs 73.7 % correct, fewer wrong names). It protects against two family members in similar clothes (school uniforms), which Market's random people rarely are.
- **Reading:** about 3 in 4 family tracks get carried to another camera. The other quarter stays "not named", which is the safe failure (treated like an unknown person, so at worst a false alarm). Strangers get a family name in about 1 % of tracks, rising with the number of people in today's gallery (0.5 % → 2.0 % from 2 → 8).

![Identity demo (synthetic people)](images/synthetic_identity_demo.png)

One simulated day: door crops (left) → the same person on another camera with the resolver's answer (right). Since 2026-12-09 the picture uses drawn people (`scripts/make_synthetic_figures.py`, same resolver and settings), not Market-1501 crops; on drawn people every case comes out right, so the picture shows how it works, not how well. The real Market-1501 day had one family member, seen from behind at the door and from the front later, stay "unknown 0.68" (safe failure) and all four strangers stay unknown.

### Full identity pipeline in one process (VRAM)

| Machine | Pipeline | Images in 60 s | YOLO p50 ms | Face detect p50 ms | Face embed p50 ms | OSNet p50 ms per 4 crops | VRAM (nvidia-smi, per process) |
|---|---|---|---|---|---|---|---|
| lab PC, RTX 2000 Ada 16 GB | **yolo26m FP16 + buffalo_l + osnet_ain_x1_0 FP16** | 1754 | 10.4 | 10.1 | 4.6 | 8.4 | **762 MB** |
| laptop RTX 4060 8 GB | | | | | | | |

- Command: `uv run python scripts/vram_watch.py -- uv run python scripts/benchmark_face.py --seconds 60 --with-detector --with-reid`, 2026-11-01, ending 03:57. LFW images for YOLO and faces, 4 Market-1501 crops per iteration for OSNet.
- **762 MB is far under the 5 GB budget.** OSNet adds only 8 MB over YOLO + faces (754 MB, Phase 4), because it shares PyTorch's CUDA context with YOLO.
- **The times are inflated:** another user's process (not HomeGuard) was running on the shared GPU at 91 % utilisation during this run. Use the per-model tables for speed; this row is for VRAM.

## Events and full pipeline (Phase 6)

### Multi-camera live run: one shared process vs one process per camera

4 fake RTSP cameras from MediaMTX (`scripts/fake_camera.py --streams ...`), all public footage: MOT17-02, MOT17-04, MOT17-09 (1920×1080, 30 fps, looping) and the COCO loop (`replay`, 1280×720). Full pipeline per frame: YOLO26m FP16 (conf 0.1) → ByteTrack → OSNet-AIN on person tracks every 5th frame → identity → rules (`configs/eval/mot17_rules.yaml`). mot09 plays the door camera: SCRFD + ArcFace on every frame, with an empty gallery (lab PC), so every face is "unknown". No snapshots during the benchmark.

`uv run python scripts/bench_multicam.py --seconds 120`, 2026-11-01 04:33–04:37. GPU idle before and between the runs (nvidia-smi: 0 %, no other compute process). Raw: `~/hg-data/logs/bench_multicam_20261101_043729.json`.

| Machine | Setup | Camera | Processed fps (camera sends ~30) | Grab → done p50 / p95 ms | Pipeline p50 ms (detect / ReID / face) | CPU (process) | VRAM (nvidia-smi) |
|---|---|---|---|---|---|---|---|
| lab PC, RTX 2000 Ada 16 GB | **one process, shared models** | mot02 | 13.8 | 33.3 / 65.9 | 14.9 (6.0 / 7.8 / –) | **230 %** total | **870 MB** total |
| | | mot04 | 13.9 | 34.2 / 52.7 | 15.6 (6.0 / 8.1 / –) | | |
| | | mot09 (door, faces) | 13.9 | 47.6 / 70.3 | 30.2 (5.9 / 7.9 / 14.9) | | |
| | | replay | 14.0 | 25.9 / 42.7 | 7.1 (6.2 / – / –) | | |
| lab PC, RTX 2000 Ada 16 GB | one process per camera (4 at once) | mot02 | 28.1 | 34.2 / 59.8 | 30.2 (18.5 / 10.6 / –) | 124 % | 272 MB |
| | | mot04 | 28.7 | 35.8 / 59.1 | 31.3 (18.8 / 11.2 / –) | 126 % | 272 MB |
| | | mot09 (door, faces) | 18.6 | 69.4 / 98.1 | 53.0 (16.4 / 9.4 / 26.7) | 141 % | 870 MB |
| | | replay | 29.9 | 29.5 / 50.6 | 26.6 (23.2 / – / –) | 94 % | 272 MB |
| | | **total** | **105** | | | **485 %** | **1686 MB** |
| laptop RTX 4060 8 GB | | | | | | | |

- "Grab → done" = from the moment the reader thread grabbed the frame to the end of `Pipeline.process` for it (detection, tracking, identity, rules and event writing). Events are created inside that step, so event latency is the same: p50 32.5 ms (mot04), 48.2 ms (mot09) in the shared process. Network/encoder delay before the grab is not included (that is the glass-to-glass test, still TODO).
- **Shared process:** the cameras are processed one after another in one loop, so each gets about 14 fps (≈ 1000 / (15 + 16 + 30 + 7) ms). The GPU waits while Python does pre/post-processing.
- **One process per camera:** the four overlap their CPU and GPU work, so total throughput is 1.9× higher (105 vs 56 fps). The cost is about 1.9× the VRAM (each process has its own CUDA context and model copies) and 2.1× the CPU, and stage times go up from contention (detect 6 → 18 ms).
- Both fit the 5 GB VRAM budget. For the decision, see docs/decisions.md.
- **Camera-moved check on real footage:** the 3 static MOT17 cameras raised no covered/moved alert in either run. The COCO slideshow (a new photo every second) raised "moved" and cleared when the loop returned to the first image. That is correct behaviour for a view that really changes.

### Event replay test on MOT17 static sequences (expected vs pipeline events)

`uv run python scripts/eval_events_mot17.py`, lab PC (RTX 2000 Ada), GPU idle. Zones and lines (`configs/eval/mot17_zones.yaml`; the picture of them on MOT17 frames was removed from the repository on 2026-12-09, CC BY-NC-SA): MOT17-04 street line (up / down) + 10 s loitering zone at the bikes; MOT17-09 shop-front zone entry + walkway line (right / left); MOT17-02 (**held out**: zones committed in 22e4f2e before any fix was written) plaza entry, middle line, 10 s bench loitering.

- **Expected events** = the same `RuleEngine` fed MOT17's ground-truth tracks (pedestrians marked "consider", visibility ≥ 0.25).
- **Pipeline events** = YOLO26m FP16 (conf 0.1) → ByteTrack → rules on the same frames (no face/ReID: these rules don't use identity).
- **Match** = same rule, within 1.0 s (crossing) / 1.5 s (zone entry) / 3 s (loitering), anchors within 0.1 of the frame. Greedy one-to-one.

| Machine | Version | Sequences | Expected | Pipeline | Correct | Missed | False | Recall | Precision |
|---|---|---|---|---|---|---|---|---|---|
| lab PC | first run (04:41) | 04 + 09 | 32 | 61 | 27 | 5 | 34 | 84 % | 44 % |
| lab PC | first run (04:41) | 02 (held out) | 25 | 36 | 20 | 5 | 16 | 80 % | 56 % |
| lab PC | **final (04:43)** | 04 + 09 | 34 | 42 | 26 | 8 | 16 | 76 % | 62 % |
| lab PC | **final (04:43)** | **02 (held out)** | 22 | 30 | 18 | 4 | 12 | **82 %** | **60 %** |

Per rule, final run (`~/hg-data/logs/eval_events_mot17_20261101_044345.json`):

| Sequence | Rule | Expected | Pipeline | Correct | Missed | False |
|---|---|---|---|---|---|---|
| MOT17-04 | street_up (line) | 7 | 7 | 5 | 2 | 2 |
| MOT17-04 | street_down (line) | 8 | 8 | 7 | 1 | 1 |
| MOT17-04 | bike_area_loiter (10 s) | 2 | 2 | 2 | 0 | 0 |
| MOT17-09 | walk_right (line) | 9 | 7 | 5 | 4 | 2 |
| MOT17-09 | walk_left (line) | 1 | 3 | 1 | 0 | 2 |
| MOT17-09 | shopfront_entry (zone) | 7 | 15 | 6 | 1 | 9 |
| MOT17-02 (held out) | middle_right (line) | 11 | 9 | 9 | 2 | 0 |
| MOT17-02 (held out) | middle_left (line) | 2 | 1 | 0 | 2 | 1 |
| MOT17-02 (held out) | plaza_entry (zone) | 9 | 20 | 9 | 0 | 11 |
| MOT17-02 (held out) | bench_loiter (10 s) | 0 | 0 | 0 | 0 | 0 |

**What changed between the runs, and why the "first run" numbers are not a fair baseline:**
1. **Line hysteresis** (`line_margin` 0.02): a track's side of a line only counts when its anchor is more than 0.02 from the line. In the first run, one track standing on the MOT17-04 line fired up/down/up/down within 0.4 s (box jitter).
2. **Dedupe for zones and loitering** (`dedupe_s` 10, `dedupe_dist` 0.05): the same rule doesn't fire again at nearly the same place within 10 s, even for a new track id. In the first run, a shop-window reflection at MOT17-09's left edge fired "entry" 7 times under 7 track ids.
3. **A bug the hysteresis fixed:** `crossing()` treats "exactly on the line" as not crossed yet. MOT17 ground-truth boxes have whole-pixel coordinates, so a person stepping onto row 594 (= 0.55 × 1080) and then past it was never counted. That is why the expected counts changed (MOT17-04 street_down: 3 → 8). The first run's expected events were therefore partly wrong.
4. A second bug, introduced and fixed during this work: the hysteresis memory was first keyed by line, not by rule, so two rules on one line (up/down) silenced each other. Caught by the numbers (street_down 0 events) and covered by a test now.

The fixes were chosen after looking at MOT17-04/09 failures. MOT17-02 is the fair check: its zones were committed before the fixes. On it, recall stays about the same (80 → 82 %) and precision rises from 56 to 60 %.

**What the remaining false events are.** I checked each of the 20 false zone entries in the final run (9 on MOT17-09, 11 on MOT17-02) against the nearest ground-truth box of any class:
- **16 are real pedestrians.** Most are repeats of the same person: ground-truth person 23 caused 4, person 36 caused 3, often right after being fully hidden (visibility 0.00 at that moment). The tracker lost them and their new track id fired "entry" again somewhere else in the zone. This is the ID-switch problem from Phase 3; dedupe only helps when the new id appears at the same spot. 3 of the 16 are at the bottom edge (anchor y ≥ 0.9), where the detector's box is cut off by the frame but the ground truth extends below it.
- **2 are a reflection** in the shop window (MOT17 class 8, "distractor").
- **2 are people on a vehicle** (MOT17 class 2, not "pedestrian").

**Reading:** about 4 in 5 expected events are found. About 2 in 5 pipeline events are extra, mostly repeats for the same person after the tracker loses them. For home alerts, repeats inside a rule's cooldown are less harmful than misses. The planned fix is re-linking a new track to a recently lost one with the body embedding (Phase 5 OSNet) before it can fire.

## Storage, clips and alerts (Phase 7)

### Full system live: pipeline + database + clips + bot (dry run)

`HG_EMBEDDING_KEY=<throwaway> uv run python -m homeguard.main --cameras mot09 mot04 --face-cameras mot09 --seconds 40 --bot-dry-run --rules configs/eval/mot17_rules.yaml --zones configs/eval/mot17_zones.yaml`, 2026-11-01, ending 04:57. Two public fake cameras (MOT17-09 as the door camera, MOT17-04). Fresh database. Snapshots on, clips on, Telegram messages logged instead of sent. Raw: `~/hg-data/logs/e2e_run2.json`, `e2e_run2.log`.

**GPU shared:** nvidia-smi showed 40 % GPU utilisation just before this run from a process not listed as a compute app (not HomeGuard). Treat the fps and latency as a lower bound.

| Machine | Camera | Processed fps | Grab → done p50 / p95 ms | Events | Event latency p50 ms | Process CPU |
|---|---|---|---|---|---|---|
| lab PC, RTX 2000 Ada 16 GB (GPU shared) | mot09 (door, faces) | 10.7 | 59.3 / 231.2 | 43 | 56.0 | 176 % (both cameras) |
| | mot04 | 10.7 | 45.1 / 88.7 | 17 | 35.1 | |
| laptop RTX 4060 8 GB | | | | | | |

- 60 events in 40 s → 60 alerts + 60 clips in the dry-run log (120 messages). Every event got a database row, a snapshot and a clip.
- **Clips:** 9.8–9.9 s each (5 s before + 5 s after), 88–96 frames, written at the real kept rate (8.8–9.6 fps).
- **Clip bug found in the first run (04:54):** frames arrived at ~13 fps, and "keep one if ≥ 0.1 s since the last" kept every second frame (≈ 6.5 fps). The clip was encoded at 10 fps, so it played about 1.5× too fast and was only ~5.5 s long. Fixed with a keep schedule plus encoding at the measured rate (test: `test_clip_keeps_target_rate_from_a_slower_irregular_source`).
- **Cost of writing events:** compared with the benchmark without storage (Phase 6, 13.9 fps for mot09 among 4 cameras, GPU idle), the main loop now also writes snapshots (1080p JPEG), database rows and clip frames. The busy mot09 shop front, with an event every second, has a p95 latency of 231 ms. Moving snapshot and database writes to a background thread is the obvious next step; not done yet.

### Guest flow (no Telegram token)

`uv run python -m homeguard.bot --dry-run`: two synthetic events with random "embeddings". The owner presses "Allow as guest" → "Ravi Kumar" → "cousin" → "7 days" on the first, and "Intruder" on the second; then a different chat presses a button.
- **Guest:** stored with a 7-day pass, 2 face + 3 body samples linked, gallery hook called.
- **Intruder:** marked, its 5 pending samples deleted.
- **Other chat:** ignored.
- 7 messages sent.

Tests: `tests/test_bot.py` (8), `tests/test_hub.py` (5), `tests/test_storage.py` (14).

## Runtime profiles (Phase 8)

### Detector on every backend (lab PC)

`uv run python scripts/bench_profiles.py` (2026-11-01, 16:59–17:17) and `--only cpu_openvino_{n,s,m}_int8` (17:23, after adding `nncf`). Raw: `~/hg-data/logs/bench_profiles_20261101_171725.json`, `..._172309.json`.

- **Machine:** lab PC: Intel Xeon w5-2565X (18 cores / 36 threads, **AMX and AVX-512 VNNI**), 62 GB RAM, RTX 2000 Ada 16 GB, driver 595.99.02. GPU idle at the start (nvidia-smi 2–5 %, no other compute process).
- **Each config** is a fresh subprocess.
- **Latency:** batch 1, 640 px, 300 frames of the COCO loop video after 30 warm-up frames.
- **Accuracy:** mAP for our 4 classes on a **fixed 1000-image subset** of COCO val2017 (the first 1000 by file name, the same for every config; Phase 2 used all 5000, so numbers differ slightly).
- **CPU configs** hide the GPU (`CUDA_VISIBLE_DEVICES=""`) and run twice: all threads, and pinned to 4 cores (`taskset -c 0-3`, `OMP_NUM_THREADS=4`).
- **"Load/export"** is the first-run export time on this machine; later runs load the cached export.

| Config | Backend | Precision | CPU threads | Latency p50 / p95 ms | FPS | mAP50-95 | mAP50 | VRAM (nvidia-smi) | First-run export |
|---|---|---|---|---|---|---|---|---|---|
| yolo26n | PyTorch CUDA | FP16 | – | 4.84 / 6.19 | 196 | 0.425 | 0.662 | 206 MB | – |
| yolo26s | PyTorch CUDA | FP16 | – | 4.80 / 4.91 | 209 | 0.494 | 0.737 | 216 MB | – |
| **yolo26m** | **PyTorch CUDA** | FP16 | – | **5.43** / 5.50 | 183 | **0.550** | 0.786 | 266 MB | – |
| yolo26n | TensorRT 10.16 | FP16 | – | 2.35 / 2.51 | 421 | 0.412 | 0.655 | 186 MB | 225 s* |
| yolo26s | TensorRT 10.16 | FP16 | – | 3.07 / 3.29 | 321 | 0.499 | 0.736 | 328 MB | 201 s |
| **yolo26m** | **TensorRT 10.16** | FP16 | – | **4.60** / 4.82 | 216 | **0.553** | 0.779 | 404 MB | 215 s |
| yolo26m | TensorRT 10.16 | INT8 | – | 3.44 / 3.72 | 289 | 0.500 | 0.744 | 684 MB | 350 s |
| yolo26n | PyTorch CPU | FP32 | 36 / 4 | 14.2 / 28.9 (p50) | 69 / 34 | 0.426 | 0.664 | – | – |
| yolo26n | ONNX Runtime CPU | FP32 | 36 / 4 | 10.3 / 11.2 | 97 / 89 | 0.414 | 0.655 | – | 1.2 s |
| yolo26s | ONNX Runtime CPU | FP32 | 36 / 4 | 18.9 / 19.7 | 53 / 50 | 0.500 | 0.737 | – | 1.3 s |
| yolo26n | OpenVINO 2026.4 | "FP32" (bf16, see below) | 36 / 4 | 5.61 / 8.40 | 178 / 119 | 0.412 | 0.656 | – | 0.4 s |
| **yolo26s** | **OpenVINO 2026.4** | "FP32" (bf16) | 36 / 4 | 9.73 / **14.55** | 102 / 68 | **0.498** | 0.734 | – | 1.8 s |
| yolo26m | OpenVINO 2026.4 | "FP32" (bf16) | 36 / 4 | 15.2 / 26.6 | 65 / 38 | 0.551 | 0.777 | – | 2.1 s |
| yolo26n | OpenVINO + NNCF | INT8 | 36 / 4 | 5.87 / 10.8 | 170 / 92 | 0.404 | 0.642 | – | 29 s |
| yolo26s | OpenVINO + NNCF | INT8 | 36 / 4 | 9.67 / 16.8 | 103 / 59 | 0.487 | 0.732 | – | 41 s |
| yolo26m | OpenVINO + NNCF | INT8 | 36 / 4 | 15.7 / 28.4 | 63 / 35 | 0.540 | 0.764 | – | 72 s |
| any | laptop / other machines | | | | | | | | |

\* yolo26n TensorRT was exported in the trial run (16:56); the full run loaded it (0.3 s).

**Reading:**
- **TensorRT FP16** keeps the accuracy (0.553 vs 0.550) and is 15 % faster than PyTorch for yolo26m (4.60 vs 5.43 ms). The gain is small because pre- and post-processing are a large share at batch 1. The engine build costs 3–4 minutes once per machine.
- **TensorRT INT8** costs 0.053 mAP (0.553 → 0.500) for 25 % less latency, and used **more** VRAM (684 MB) here. Not used.
- **OpenVINO is the best CPU backend:** about 2× faster than ONNX Runtime at the same accuracy.
- **On this CPU, "FP32" is really bf16.** OpenVINO reports `INFERENCE_PRECISION_HINT = bfloat16` here, because the Xeon has AMX (`amx_bf16`, `amx_int8` in /proc/cpuinfo). That is why FP32 is fast and INT8 gives no speed-up (yolo26s 16.8 vs 14.6 ms on 4 cores) while losing about 0.01 mAP. **A typical home CPU without AMX will be slower in FP32, and INT8 may help there.** That can't be measured on this machine.
- **Accuracy depends on the model size, not the backend:** n ≈ 0.41–0.43, s ≈ 0.49–0.50, m ≈ 0.55 everywhere (FP32/FP16/bf16).

### CPU-only end-to-end run (GPU hidden)

`CUDA_VISIBLE_DEVICES="" [taskset -c 0-3] uv run homeguard run --cameras mot04 mot09 --seconds 60 --bot-dry-run --rules configs/eval/mot17_rules.yaml --zones configs/eval/mot17_zones.yaml`, 2026-11-01 17:23 and 17:25. Two public 1080p 30 fps fake cameras, recognition off (the default), database + snapshots + clips + dry-run alerts on. The probe chose **cpu_openvino** (yolo26s, OpenVINO, frame skip 3, so at most 10 fps per camera). Raw: `~/hg-data/logs/cpu_e2e_all.json`, `cpu_e2e_4.json`.

| Machine (CPU only) | Camera | Processed fps (max 10) | Grab → done p50 / p95 ms | Detect p50 ms | Events in 60 s | Process CPU |
|---|---|---|---|---|---|---|
| lab PC, all 36 threads | mot04 | 8.6 | 25.6 / 79.3 | 13.5 | 27 | 581 % |
| | mot09 | 8.5 | 38.7 / 184.4 | 13.8 | 80 | |
| lab PC, pinned to 4 cores | mot04 | 5.7 | 31.3 / 279.2 | 20.0 | 29 | 126 % |
| | mot09 | 5.7 | 52.4 / 306.9 | 19.5 | 73 | |

- The whole system (decode, detect, track, rules, database, snapshots, clips, alerts) works without a GPU.
- On 4 cores, two 1080p cameras run at about 5.7 processed fps each. The process used only 126 % CPU of the 400 % available, so the single main loop plus the two H.264 decoding threads are the limit, not detection alone.
- Event counts differ between the runs because the processed frames differ (frame timing).
- **Probe fix found here:** under `taskset` the probe first reported all 18 cores. It now counts only the CPUs the process may use (`psutil.Process().cpu_affinity()`), which matters in containers with a CPU limit.

## Suspicious activity (Phase 9)

### Line counting on MOT17 (pipeline vs ground-truth counts)

`uv run python scripts/eval_counting_mot17.py`, 2026-11-01 17:28. Raw: `~/hg-data/logs/eval_counting_mot17_20261101_172806.json`.
- **Lines:** the `count: [person]` lines in `configs/eval/mot17_zones.yaml`.
- **Ground truth:** the same `LineCounter` fed MOT17's annotated tracks (consider flag, visibility ≥ 0.25).
- **Pipeline:** YOLO26m → ByteTrack → `LineCounter`.
- **Matching** of single crossings: same direction, ≤ 1 s, ≤ 0.1 apart.
- The GPU showed 31 % utilisation from another process at the start. This is an accuracy test, so it doesn't matter.

| Machine | Sequence / line | Direction | GT count | Pipeline count | Correct | Missed | Extra |
|---|---|---|---|---|---|---|---|
| lab PC | MOT17-04 street | in | 7 | 7 | 5 | 2 | 2 |
| | | out | 8 | 8 | 7 | 1 | 1 |
| | MOT17-09 walkway | in | 9 | 7 | 5 | 4 | 2 |
| | | out | 1 | 3 | 1 | 0 | 2 |
| | MOT17-02 middle (held out) | in | 11 | 9 | 9 | 2 | 0 |
| | | out | 2 | 1 | 0 | 2 | 1 |
| | **total** | | **38** | **35** | **27** | **11** | **8** |

- **Totals** are close: 35 vs 38, −8 %. Misses and extras partly cancel, so a daily total looks better than the individual crossings: 71 % of crossings found, 77 % of counted crossings correct.
- **Worst line:** MOT17-09's walkway. People enter the frame near the line, the bottom edge cuts their box, and a short track can miss its "clear" side.

### Fight detection from skeletons (Surveillance Camera Fight + MOT17)

- **Data and features:**
  - `scripts/extract_pose_sequences.py` runs YOLO26s-pose (conf 0.1) + ByteTrack, resampled to 10 fps.
  - Data: Surveillance Camera Fight (Akti et al. 2019; 300 clips, 150 fight / 150 not, mean 21.6 frames ≈ 2.2 s) and all 7 MOT17 train sequences (normal footage, nobody fights).
  - Features (`vision/actions.py`): the closest pair of people per frame, both skeletons around the pair's centre in body heights, plus distance and offset. 1.6 s windows (16 frames).
- **Models:**
  - GRU: bidirectional, 64 units, about 50k parameters, with frame-to-frame differences as speed.
  - Rule baseline: share of frames with two people within D body heights and a wrist faster than S body heights per second. Score threshold and D/S are chosen per fold on the training clips only.
- **Evaluation:**
  - 5-fold cross-validation **by clip**, stratified; scores pooled over the 5 test folds.
  - False alarms: the final model on MOT17. 1.6 s windows every 0.5 s; an alarm = 2 positive windows in a row, merged while it lasts.

`uv run python training/train_fight_gru.py [--hard-negatives]`, 2026-11-01 17:30 and 17:31, CPU (training takes about 30 s). Raw: `~/hg-data/logs/train_fight_gru_2026110117*.json`.

| Machine | Model | CV precision | CV recall | CV F1 | CV confusion (TP / FP / FN / TN) | False alarms on normal footage |
|---|---|---|---|---|---|---|
| lab PC | Rule baseline (pair distance + wrist speed) | 0.652 | 0.700 | 0.675 | 105 / 56 / 45 / 94 | 32 in 214 s, all 7 MOT17 seqs (≈ 538 / h) |
| lab PC | GRU | 0.650 | 0.707 | 0.677 | 106 / 57 / 44 / 93 | 24 in 214 s (≈ 404 / h) |
| lab PC | GRU + hard negatives (MOT17-02/04/05/09 windows as "not fight") | **0.694** | 0.680 | **0.687** | 102 / 45 / 48 / 105 | **4 in 82 s**, held-out MOT17-10/11/13 only (≈ 176 / h). Rule on the same 82 s: 12; GRU without hard negatives on the same sequences: 10 |

Threshold sweep, GRU + hard negatives (CV on the fight clips; alarms on the held-out 82 s):

| Threshold | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 0.95 |
|---|---|---|---|---|---|---|
| CV precision | 0.694 | 0.705 | 0.694 | 0.704 | 0.716 | 0.732 |
| CV recall | 0.680 | 0.620 | 0.560 | 0.540 | 0.487 | 0.473 |
| Alarms in 82 s | 4 | 3 | 2 | 2 | 2 | 2 |

**Reading (honest):**
- **Weak on this data.** Both approaches reach only about 0.68 F1 on 2-second YouTube clips with clip-level labels. The learned model is no better than the explainable rule until it sees hard negatives.
- **Hard negatives were the biggest gain.** Without them the GRU was confidently wrong on normal crowds: raising the threshold to 0.95 still left 20 alarms in 214 s. It had learned "two people close together = fight". Adding normal crowd windows as negatives cut false alarms on unseen sequences from 10 to 4 and raised CV F1 to 0.687.
- **Still far too many alarms for a HIGH alert on its own:** on the order of 100+ per hour of busy street footage, measured on only 82 s, so the rate is very uncertain. A home camera sees far fewer people than MOT17's streets.
- **Next steps:** RWF-2000 (2000 real CCTV clips, needs your signed request, see `docs/data_requests.md`), longer windows, and an RGB motion stream.
- **Climb, fall, run and crouch** are explainable rules in `vision/actions.py` with unit tests on synthetic skeletons, but **not evaluated on real footage**: no public dataset without a request (see `docs/data_requests.md`).

## Fixes from the Phase 6/7 tests (2026-11-03)

All on the lab PC (RTX 2000 Ada, Xeon w5-2565X), GPU idle before each run (nvidia-smi 0–4 %, no other compute process).

### 1. Background writer (snapshots, event log, database rows, alerts off the camera loop)

Same 40 s run before and after: `uv run homeguard run --cameras mot09 mot04 --face-cameras mot09 --recognition --profile nvidia_cuda --seconds 40 --bot-dry-run --rules configs/eval/mot17_rules.yaml --zones configs/eval/mot17_zones.yaml` with a throwaway `HG_EMBEDDING_KEY`. Two public fake cameras; faces on mot09, body ReID, pose actions, database, snapshots, clips and dry-run alerts all on. Raw: `~/hg-data/logs/e2e_before_writer.json`, `e2e_after_writer.json` (09:14 and 09:16).

| Machine | Camera | Version | Processed fps | Grab → done p50 / **p95** ms | Events |
|---|---|---|---|---|---|
| lab PC | mot09 (busy shop front, faces) | before (writes in the loop) | 7.98 | 71.8 / **253.7** | 39 |
| | | **after (background writer)** | **10.61** | 71.9 / **116.4** | 45 |
| | mot04 | before | 8.01 | 55.1 / **166.3** | 17 |
| | | **after** | **10.66** | 53.4 / **94.2** | 17 |

- **p95 latency is cut by about half** (254 → 116 ms on the busy camera), and throughput rises by a third (8.0 → 10.6 fps), because JPEG encoding, SQLite commits and alert sending no longer stop the loop. p50 is unchanged: most frames have no event.
- Writer stats for the after-run: 219 jobs done, 0 failed, **0 dropped**, peak queue 16 of 512.
- The earlier "231 ms" (Phase 7) was on a shared GPU and without pose; this "before" was re-measured under today's conditions so the comparison is fair.

### 2. Telegram outbox with retry and backoff

`uv run python scripts/sim_telegram_outage.py`, 2026-11-03 (simulated clock and transport, no network; output saved to `~/hg-data/logs/sim_telegram_outage_20261103.json`):
- 60 high alerts, one every 10 s for 10 minutes;
- the network is **down from minute 2 to minute 7**;
- the process **restarts at minute 5**: a new bot over the same SQLite file;
- the retry loop runs every 2 s.

| Version | Alerts | Delivered | Lost | Longest delay | In order |
|---|---|---|---|---|---|
| before (direct send, Phase 7) | 60 | 30 | **30** | 0 s | yes |
| **after (outbox in SQLite, backoff 5 s → 15 min, ±20 % jitter)** | 60 | **60** | **0** | 300 s | yes |

- The longest delay is exactly the outage: the first alert sent into the outage waits until the network is back.
- The first outbox version delivered all 60 but **out of order**, because each message backed off on its own schedule. Delivery now sends everything pending up to the newest due message, oldest first, and stops at the first failure.
- Messages older than 24 h are marked `failed` (kept in the database, not sent).

### 3. Re-linking briefly lost tracks (position + size; optional appearance)

`vision/relink.py`: a new tracker id is mapped back to a track lost in the last 3 s if it is within one body height of where that track should be by now (last centre + recent velocity × time gone), of similar height (×0.6–1.67) and the same class. Optionally its OSNet appearance must also match (cosine ≥ 0.75).

**ID switches (TrackEval on MOT17 train).** `uv run python scripts/eval_tracking.py --experiments bytetrack bytetrack_relink_pos bytetrack_relink_reid`, 2026-11-03 09:22. Raw: `~/hg-data/logs/eval_tracking_20261103_092216.json`.

| Machine | Tracker | Group | HOTA | AssA | IDF1 | MOTA | **ID switches** | Tracker FPS |
|---|---|---|---|---|---|---|---|---|
| lab PC | ByteTrack (before) | static | 36.9 | 49.8 | 40.4 | 29.4 | **106** | 2188 |
| | ByteTrack + re-link by position | static | 37.4 | 51.1 | 41.1 | 29.4 | **92** | 1928 |
| | ByteTrack + re-link by position + OSNet | static | 37.3 | 51.0 | 41.1 | 29.4 | 93 | 80 |
| lab PC | ByteTrack (before) | moving | 42.8 | 45.6 | 51.5 | 43.2 | **250** | 2188 |
| | ByteTrack + re-link by position | moving | 43.2 | 46.7 | 53.2 | 43.3 | **215** | 1928 |
| | ByteTrack + re-link by position + OSNet | moving | 43.2 | 46.5 | 52.3 | 43.3 | 217 | 80 |

- **Position re-linking: −13 % ID switches on static cameras (106 → 92), −14 % on moving cameras (250 → 215).** IDF1 and AssA improve; detection metrics are unchanged, as expected.
- **Adding OSNet appearance gives no further gain here** (93 / 217) and makes the tracking step about 24× slower (embeddings + image loading). Crowds of people in dark clothes and a cross-domain ReID model (MSMT17 → MOT17) are probably why. The default is `relink: position`.
- **Two bugs the TrackEval check caught** while building this: the same id twice in one frame, when ByteTrack re-found an original track while an alias held its id, and when two aliases pointed at one lost track. Fixed with a rule: the original id keeps it, otherwise the older alias. Covered by `tests/test_relink.py`.

**Events and counts (MOT17 replay), re-link off vs on**, same code otherwise. `uv run python scripts/eval_events_mot17.py --relink off|position` and `scripts/eval_counting_mot17.py --relink off|position`, 2026-11-03 09:25–09:27. Raw: `~/hg-data/logs/eval_events_mot17_20261103_092517.json` (off), `..._092617.json` (on); `eval_counting_mot17_20261103_092547.json` (off), `..._092647.json` (on).

| Test | Sequences | Re-link | Expected | Pipeline | Correct | Missed | False / extra | Recall | Precision |
|---|---|---|---|---|---|---|---|---|---|
| Events | 04 + 09 | off | 34 | 42 | 26 | 8 | 16 | 76 % | 62 % |
| | | **position** | 34 | 40 | 27 | 7 | 13 | 79 % | 68 % |
| Events | **02 (held out)** | off | 22 | 30 | 18 | 4 | 12 | 82 % | **60 %** |
| | | **position** | 22 | 31 | 19 | 3 | 12 | 86 % | **61 %** |
| Line counting | all 3 | off | 38 | 35 | **27** | 11 | 8 | 71 % | 77 % |
| | | **position** | 38 | 38 | **29** | 9 | 9 | 76 % | 76 % |

- The "off" runs reproduce last batch's numbers exactly (60 % precision held out, 27/38 matched crossings).
- **Re-linking helps a little, not a lot:**
  - events: recall up on both groups (held out 82 → 86 %); precision up on the tuned sequences (62 → 68 %), but on held-out MOT17-02 it stays about the same (60 → 61 %, 12 false events either way);
  - counting: 27 → 29 matched crossings, and the total now equals the truth (38 vs 38).
- Most remaining false zone entries are people who reappear more than one body height from the predicted place, or after more than 3 s (full occlusion behind others in a crowd), which this conservative rule deliberately does not guess.

### 4. Batched detection across cameras (negative result)

`uv run python scripts/bench_multicam.py --seconds 90 --shared-only`, 2026-11-03 09:28–09:31. 4 public fake cameras (MOT17-02/04/09 1080p + COCO loop 720p), one process, profile `nvidia_cuda` (yolo26m PyTorch FP16), recognition on (faces on mot09), pose actions on, no storage. GPU idle before (nvidia-smi 0 %, no other compute process). Raw: `~/hg-data/logs/bench_multicam_20261103_093138.json`.

| Machine | Detection | Processed fps per camera | Grab → done p50 (mot02 … replay) ms | Detect ms per frame (p50) | VRAM | CPU |
|---|---|---|---|---|---|---|
| lab PC | camera by camera (before) | **8.54** | 43.7 / 73.3 / 115.8 / 132.7 | **6.2** | **890 MB** | 318 % |
| lab PC | batched, one call for all 4 frames | 8.05 | 69.5 / 91.7 / 129.5 / 139.3 | 7.5 | 1130 MB | 309 % |

- **Batching was slower**, so it is off by default (`batch_detection: false`).
  - **Detection is a small share** of each camera's ~115 ms round: pose ~10 ms, body ReID ~8 ms, faces 15 ms on the door camera, plus rules and tracking.
  - **A batch of four mixed-size frames** (1080p and 720p, letterboxed together) took longer per frame than four single calls (7.5 vs 6.2 ms).
  - **Every camera waits** for the whole batch before its own processing starts, so latency rises.
  - **The batch needs more VRAM** (+240 MB).
- **Where the time goes instead:** the per-camera models (pose, ReID). Batching *those* across cameras, or running each camera's post-detection work in parallel, is the next thing to try.
- Compared with Phase 6 (≈ 14 fps per camera), the frame rate is lower now because pose actions and re-linking were added. Phase 6 had no pose.

### 5. Fight review policy: false alarms on normal footage

**Policy** (`configs/rules.yaml`, rule `fight`): a fight score ≥ 0.7 for the **same pair of people for 2 s** creates a **review** event. It is stored with status `review`, listed in the daily summary and the dashboard, and **not** sent as an instant alert. It becomes a **HIGH** alert only if it lasts 5 s with one of the two people inside a home zone (`escalate_zones`).

`uv run python scripts/eval_fight_policy.py`, 2026-11-03 09:39. The real pipeline offline at each source's frame rate: YOLO26m → ByteTrack → re-link → YOLO26s-pose → ActionMonitor with `fight_gru_hardneg.pt` → only the fight rule. The escalation zones are the eval zones on MOT17-02/04/09 plus driveway/porch on the COCO loop. Raw: `~/hg-data/logs/eval_fight_policy_20261103_093938.json`.

| Machine | Footage (nobody fights) | Seconds | Review events | HIGH alerts | Review / hour | HIGH / hour |
|---|---|---|---|---|---|---|
| lab PC | MOT17-02, 04, 05, 09 (used as hard negatives in training) | 132.2 | 0 | 0 | 0 | 0 |
| lab PC | MOT17-10, 11, 13 (never seen in training) | 81.8 | 0 | 0 | 0 | 0 |
| lab PC | COCO loop (60 still photos, often people close together) | 60.0 | 0 | 0 | 0 | 0 |

**Read this carefully:**
- **The raw model still fires on normal footage.** Measured inside the pipeline on MOT17-10 (people walking close in single file, moving camera), 98 of 204 sampled windows scored ≥ 0.7. MOT17-04 scored at most 0.31. What removes these is the **policy**: the same pair must keep a high score for 2 s. Plumbing check on MOT17-10 with the same rule: debounce 0 s gives 17 review events in 21.8 s, 1 s gives 2, 2 s gives 0. The high scores move between pairs, so they never last 2 s on one pair.
- **Recall under the policy is unmeasured.** The public fight clips are about 2 s long, the same as the debounce, so they can't show whether a real 2+ s fight would pass. That needs longer clips: RWF-2000 (request pending) or your staged recordings (`docs/recording_guide.md`).
- **"0 per hour" comes from only 274 s of footage.** It means "none seen in 4.6 minutes", not "never".
- **Bug found and fixed while measuring:** the pipeline gave the fight model the detector's boxes, while it was trained on the pose model's boxes. The skeletons are scaled by box height, so the features differed. With pose boxes, MOT17-04's maximum score fell from 0.96 to 0.31; MOT17-10's high-score share stayed about the same (294/612 → 98/204, about 48 %). The pipeline now also gives the ActionMonitor the frame's own time instead of the wall clock, so offline replay samples at the right rate.

### 6. Night detection: fine-tuning YOLO26m on ExDark (rejected by the pre-set rule)

`uv run python training/prepare_exdark.py && uv run python training/finetune_exdark.py`, 2026-11-03 10:38–11:12, lab PC (RTX 2000 Ada, GPU idle at start).
- **Data:** ExDark with the **official split** (3,000 train / 1,800 val / 2,563 test images; 5,462 / 3,298 / 3,814 boxes of person, bicycle, car, motorbike). Images come from the Hugging Face copy `fuhao7i/ExDark` (7,363 original images, complete), because the official Google Drive files were quota-blocked.
- **Training:** YOLO26m with its 80-class head kept, backbone frozen (10 layers), AdamW lr 0.001, 30 epochs, seed 0. Training took 31.6 min; the best checkpoint was the last epoch (val mAP50-95 0.522).
- **Evaluation:** our 4 classes, conf 0.001, 640 px, FP16, the same images for both models.
- **Rule** (committed in 3efa83e before training): keep only if night mAP50-95 improves **and** day mAP50-95 drops ≤ 0.01.
- **Raw:** `~/hg-data/logs/finetune_exdark_20261103_111223.json`.

| Machine | Model | Night: ExDark test mAP50-95 / mAP50 | Day: COCO val (5000) mAP50-95 / mAP50 |
|---|---|---|---|
| lab PC | YOLO26m (default, before) | 0.432 / 0.772 | **0.527** / 0.763 |
| lab PC | YOLO26m fine-tuned on ExDark | **0.494** / 0.781 | 0.223 / 0.456 |

Per class (mAP50-95), before → after:
- **Night:** person 0.428 → 0.480, bicycle 0.441 → 0.551, car 0.459 → 0.556, motorcycle 0.401 → 0.389.
- **Day:** person 0.630 → 0.309, bicycle 0.410 → 0.156, car 0.520 → 0.186, motorcycle 0.548 → 0.242.

**Decision: rejected.** Night +0.062, but day −0.304, far beyond the 0.01 allowed. **The default detector is unchanged.** The fine-tuned weights stay in `~/hg-data/runs/exdark/` only, not used, and non-commercial (ExDark terms).
- **Catastrophic forgetting.** The model was trained only on dark images, and ExDark leaves some people and vehicles unlabelled, so it learns to call them background. This also hurts in daylight.
- **The default model is already decent at night:** 0.432 on ExDark vs 0.527 in daylight.
- **Next:** train on a **mix** of day and night images (COCO train2017 as a replay set alongside ExDark; COCO val stays the day test set), fewer epochs, and select the checkpoint by day + night mAP together.

## Runtime (Phase 9)

## Speed: per-stage profile, gated and batched ReID / pose, exports (2026-11-03)

### Per-stage profile and the 4-camera benchmark, before vs after

`uv run python scripts/bench_multicam.py --seconds 90 --sequential-only --rules configs/eval/bench_rules.yaml --profile <profile> [--no-recognition]`, 2026-11-03 15:05–15:25, lab PC (Xeon w5-2565X, 18 cores / 36 threads, RTX 2000 Ada 16 GB).
- **Setup:** 4 public fake cameras (MOT17-02/04/09 at 1080p, COCO loop at 720p, 30 fps each), one process, no storage.
  - Rules: the MOT17 eval rules plus the shipped pose rules (fight, climb, fall, run, vandalism; camera-wide as shipped).
  - GPU runs: recognition on (faces on mot09, body ReID everywhere), pose on.
- **Before** = commit 448b2f4 (run from a worktree); **after** = this batch's code.
- **GPU load:** nvidia-smi showed no other compute process before any run. The desktop showed 0–18 % utilisation at the start of runs; the "before" CUDA run sampled 18 % (desktop + Firefox), so treat it as **possibly lightly shared**. An earlier "before" run with 8 % gave the same 7.88 fps.
- **Raw:** `~/hg-data/logs/bench_multicam_2026110315*_{cuda,trt,cpu}_{before,after}_*.json`.

| Machine | Profile | Code | fps per camera | Latency grab → done p50, mot02 / mot04 / mot09 / replay (ms) | Latency p95 (ms) | VRAM | CPU |
|---|---|---|---|---|---|---|---|
| lab PC | nvidia_cuda (all PyTorch) | before | 7.80 | 48 / 79 / 125 / 145 | 63 / 96 / 153 / **172** | 890 MB | 315 % |
| lab PC | nvidia_cuda (all PyTorch) | **after** | **10.88** (+39 %) | 111 / 111 / 111 / 111 | 137 / 137 / 136 / **132** | 1088 MB | 315 % |
| lab PC | nvidia_tensorrt (before: only the detector is TensorRT) | before | 8.40 | 44 / 73 / 118 / 135 | 63 / 93 / 142 / **158** | 1000 MB | 324 % |
| lab PC | nvidia_tensorrt (after: detector + pose + OSNet TensorRT) | **after** | **15.5** (+85 %) | 82 / 82 / 82 / 82 | 109 / 108 / 109 / **108** | 1122 MB | 319 % |
| lab PC, GPU hidden | cpu_openvino (frame skip 3, no recognition, no pose) | before | 9.93 | 17 / 19 / 27 / 15 | 28 / 42 / 45 / 28 | – | 1169 % |
| lab PC, GPU hidden | cpu_openvino | after | 9.92 | 16 / 25 / 27 / 15 | 28 / 44 / 46 / 29 | – | 1134 % |
| lab PC, GPU hidden | cpu_openvino + recognition + pose forced on (new: OpenVINO pose and OSNet) | after | 2.40 | 520 (all) | 567–572 | – | 3138 % |

**Clean re-run on the committed code (use these for the headline).** The table above was measured on 2026-11-03, before the last edit to the main loop, and its CUDA "before" started with the GPU at 18 %. So both GPU profiles were repeated on 2026-11-06 11:22–11:31 with the same command: before = 448b2f4, after = a54e5d9, each from a pinned worktree, GPU 0–5 % with no other compute process. Raw: `~/hg-data/logs/bench_multicam_20261106_*_c2_*.json`, `*_c3_cuda_after.json`.

| Machine | Profile | Code | fps per camera | Latency p50, mot02 / mot04 / mot09 / replay (ms) | Latency p95 (ms) | VRAM |
|---|---|---|---|---|---|---|
| lab PC | nvidia_cuda | before | 8.20 | 46 / 75 / 120 / 137 | 78 / 97 / 145 / 164 | 890 MB |
| lab PC | nvidia_cuda | **after** | **10.84 (+32 %)** | 111 / 110 / 110 / 110 | 149 / 137 / 135 / 135 | 1010 MB |
| lab PC | nvidia_tensorrt | before | 8.47 | 45 / 73 / 118 / 133 | 81 / 93 / 142 / 160 | 1000 MB |
| lab PC | nvidia_tensorrt | **after** | **14.8–15.1 (+77 %)** | 85 / 84 / 83 / 83 | 116 / 111 / 110 / 110 | 1122 MB |

- The clean gains (+32 %, +77 %) are **smaller than the first table's** (+39 %, +85 %): those "before" runs were a little slow. The CUDA "after" was run twice because a test suite overlapped the first attempt (10.75 fps, not used); 10.84 is the run with nothing else going.
- Part of the pose gain comes from the model now running in FP16 (it was FP32 before), not only from gating.
- ReID gating is **not covered by any replay check**: all event replays run with recognition off, and nobody is enrolled on this PC. Its schedule is unit-tested; its effect on naming people is unmeasured.

Per-stage time per camera frame, after, nvidia_cuda (p50 / p95, ms). "Before" had no p95 per stage and timed pose inside "rules".

| Camera | detect | track | face | ReID | pose | events (rules, action monitor, tamper) |
|---|---|---|---|---|---|---|
| mot02 | 6.6 / 8.8 | 0.9 / 1.2 | – | 2.8 / 7.9 (before p50 8.8) | 7.3 / 10.0 (before ~11.2) | 3.9 / 6.5 |
| mot04 | 6.3 / 8.5 | 1.1 / 1.5 | – | 2.7 / 7.7 (before 9.1) | 9.8 / 13.2 (before ~12.6) | 3.4 / 5.6 |
| mot09 (door: faces) | 6.0 / 8.4 | 0.7 / 1.0 | 15.4 / 23.9 | 2.2 / 7.2 (before 8.7) | 6.0 / 8.3 (before ~12.3) | 3.0 / 5.1 |
| replay | 6.3 / 8.4 | 0.5 / 0.7 | – | 0.0 / 4.9 | 0.8 / 4.0 (before ~8.4) | 0.7 / 2.8 |

With TensorRT (after), ReID is 1.0–1.1 ms p50 and pose 0.4–4.7 ms p50 per camera; detection 5.1–5.2 ms; faces (ONNX Runtime, unchanged) 15.4 ms on the door camera, now the biggest single stage.

**What changed and what each change did:**
- **ReID gating** (`reid_schedule: adaptive`): a track is embedded every 2nd frame until its identity is decided, then every 15th. All cameras' crops go through OSNet in one call. ReID went from ~9 to ~2.7 ms p50 per camera.
- **Pose gating**: pose runs only when the action monitor takes a sample (10 fps). At 11–15 fps per camera, that skips some frames. It also runs only for people a skeleton rule can use: a camera-wide rule means everybody, a zone rule means people at the zone, vandalism means people near a parked vehicle. With the shipped (camera-wide) rules this saves little. Zone-bound rules (`configs/eval/bench_rules_zones.yaml`) gave 10.93 vs 10.88 fps here, because the time is dominated by the busy cameras.
- **Pose crops batched across cameras: measured and NOT used by default.** One crop costs ~1 ms even with TensorRT (cutting, resizing and Ultralytics' per-image results), while one 640-px whole frame costs ~5 ms for everybody (MOT17-04, 12 people: 12 crops 13–20 ms vs whole frame 5.2–6.7 ms). Crops are kept as `pose_mode: crops`.
- **Fight-feature cache**: the action monitor recomputed the 16-frame window's features on every sample. Computing each frame's features once took it from 4.5 to 3.3 ms per frame (cProfile, 200 MOT17-02 frames).
- **Exports**: OSNet via ONNX → TensorRT (FP16, instance norms kept FP32, see below), ONNX Runtime and OpenVINO; YOLO26s-pose via Ultralytics' TensorRT/OpenVINO/ONNX export. Both follow the detector's backend (`pose_backend` / reid `backend: auto`).
- **Latency trade-off:** processing all cameras' ReID and pose together means each camera's result waits for the whole round. On the clean re-run below, the **slowest** camera's p95 improved (164 → 149 ms CUDA, 160 → 116 ms TensorRT), but the **first** camera's got worse (p50 46 → 111 / 45 → 85 ms, p95 78 → 149 / 81 → 116 ms). Without ReID and pose (the CPU profile) results are handed on camera by camera. A first version handed them on after the whole round and was +10 ms p50 on CPU; fixed and re-measured above.
- **CPU profile:** detection is the only stage (pose and recognition off by profile), so there is nothing to gate; same speed and latency as before. New: pose and OSNet can now run on CPU through OpenVINO. With everything on, 4 cameras get 2.4 fps each (pose 40–88 ms p50 per frame). That is too slow for 4 cameras, so the profile keeps them off.

### OSNet (body ReID) on each backend: Market-1501 check

`uv run python scripts/eval_reid_market.py --backend <b> [--device cpu]`, 2026-11-03 14:31–14:36, lab PC, GPU idle (nvidia-smi 2 %). osnet_ain_x1_0, 3,368 queries vs 15,913 gallery. Raw: `~/hg-data/logs/eval_reid_osnet_ain_x1_0_<backend>_20261103_*.json`.

| Machine | Backend | Rank-1 | mAP | ms per crop (batch 8) | ms per crop (batch 32) |
|---|---|---|---|---|---|
| lab PC | PyTorch CUDA FP16 (before) | 70.0 % | 43.3 % | 1.24 | 1.26 |
| lab PC | TensorRT 10.16 FP16 (norm layers FP32) | 69.9 % | 43.3 % | **0.87** | 0.95 |
| lab PC | ONNX Runtime CPU (36 threads) | 69.9 % | 43.3 % | 11.5 | 11.3 |
| lab PC | OpenVINO CPU (36 threads) | 69.9 % | 43.3 % | 1.78 | 1.70 |

- **Accuracy is unchanged on every backend** (Rank-1 within 0.15 points).
- **TensorRT bug found:** in plain FP16, TensorRT 10.16's fused instance-norm kernel failed on this GPU ("CUDA error 720", NaN output). Keeping the 5 normalisation layers in FP32 fixed it (cosine to ONNX Runtime 0.99994).
- **On CPU, OpenVINO is 6.5× faster than ONNX Runtime** for OSNet.

### Did the speed changes change any results?

| Check | Before | After |
|---|---|---|
| MOT17 event replay (`eval_events_mot17.py`, all 3 sequences, per rule) | (see section 3 above) | **identical counts** (`eval_events_mot17_20261103_145946.json`) |
| Line counting (`eval_counting_mot17.py`) | 38 counted / 29 of 38 matched | **38 / 29, identical** |
| Fight policy on normal footage (`eval_fight_policy.py`, 274 s) | 0 review, 0 HIGH | **0 review, 0 HIGH** (`eval_fight_policy_20261103_152948.json`) |
| Fight clips, share whose max GRU score ≥ 0.7 (`eval_fight_clips.py`, 150 + 150 clips; NOT an accuracy number, the GRU was trained on them) | fight 74.7 %, no-fight 16.0 % | fight 74.0 %, no-fight 16.7 % (one clip each way; pose now runs in FP16) |

- **One regression was caught and fixed.** The first version gated pose by "any zone on the camera". On MOT17-04 the fight model then saw only the people near `bike_area`, and the closest pair there scored as a fight: **1 new false review**. Diagnosis: zone gating caused it; FP16 did not (all four combinations run).
- **Fix:** the gate now follows the rules. A camera-wide fight rule gives everybody a skeleton. Result back to 0.

## Night detector, second try: day + night mix (rejected by the pre-set rule)

`uv run python training/prepare_night_mix.py && uv run python training/finetune_night_mix.py`, 2026-11-03 15:25–15:53, lab PC (RTX 2000 Ada). The GPU was shared with the MEVA run, which affects training time only, not these accuracy numbers. Plan and rule committed before training (34ed19b). Raw: `~/hg-data/logs/finetune_night_mix_20261103_155350.json`.
- **Data:** ExDark train (3,000, all 12 classes under COCO ids) + 3,000 COCO train2017 images (80 classes, seed 0). Checkpoint chosen on ExDark val + 500 other COCO train images; best = last epoch.
- **Training:** YOLO26m, backbone frozen (10 layers), AdamW lr 0.0002, 10 epochs, seed 0; about 25 min.
- **Evaluation:** our 4 classes, conf 0.001, 640 px, FP16, same images for every model.
- **Rule:** keep only if night mAP50-95 rises **and** day mAP50-95 drops ≤ 0.01.

| Machine | Model | Night: ExDark test mAP50-95 / mAP50 | Day: COCO val (5000) mAP50-95 / mAP50 |
|---|---|---|---|
| lab PC | YOLO26m (default) | 0.432 / 0.772 | **0.527** / 0.763 |
| lab PC | Try 1: ExDark only | 0.494 / 0.781 | 0.223 / 0.456 |
| lab PC | Try 2: day + night mix | **0.553** / 0.828 | 0.479 / 0.718 |

Per class, default → try 2 (mAP50-95):
- **Night:** person 0.428 → 0.539, bicycle 0.441 → 0.622, car 0.459 → 0.610, motorcycle 0.401 → 0.440.
- **Day:** person 0.630 → 0.592, bicycle 0.410 → 0.354, car 0.520 → 0.473, motorcycle 0.548 → 0.497.

**Decision: rejected.** Night +0.120, but day −0.048, nearly five times the 0.01 allowed. **The default detector is unchanged.** The weights stay in `~/hg-data/runs/night_mix/` only, unused, and non-commercial (ExDark terms).
- **The mix worked as intended:** the day loss shrank from −0.304 to −0.048 while the night gain doubled (+0.062 → +0.120). Replay data plus labelling ExDark's other classes removed most of the forgetting.
- **Not re-tuned:** another try chosen after seeing these test numbers would slowly fit the test sets, so this result stands as measured.
- **Caution on the night gain:** ExDark test comes from the same collection as ExDark train, so some of the +0.120 may be learning ExDark's style and labelling rather than night in general. It is not evidence for real night CCTV or IR footage.

<!-- auto:long_footage start -->
### Long normal footage: alerts and review items per hour (MEVA)

`uv run python scripts/eval_long_footage.py `, 2026-11-03T15:53:24, worker1: Intel(R) Xeon(R) w5-2565X, 18 cores, NVIDIA RTX 2000 Ada Generation 15.6 GB. 16 MEVA clips, 1.33 h of footage at 10 fps. Raw: `/home/jawad/hg-data/logs/eval_long_footage_20261103_155324.json`.

**Suspicious-activity rules** (read with the hand check below):

| rule | alerts_high | alerts_low | review | alerts_per_hour | review_per_hour |
|---|---|---|---|---|---|
| bike_moved | 0 | 0 | 0 | 0.0 | 0.0 |
| climbing | 0 | 0 | 0 | 0.0 | 0.0 |
| crouching_at_door | 10 | 0 | 0 | 7.5 | 0.0 |
| fall | 0 | 0 | 0 | 0.0 | 0.0 |
| fight | 2 | 0 | 7 | 1.5 | 5.2 |
| vandalism | 0 | 0 | 0 | 0.0 | 0.0 |

**Zone and camera-health rules** (strangers in the drawn driveway / porch are what zone rules are for, so these are not false alarms; they show how noisy such a rule is on a busy view):

| rule | alerts_high | alerts_low | review | alerts_per_hour | review_per_hour |
|---|---|---|---|---|---|
| camera_covered | 0 | 0 | 0 | 0.0 | 0.0 |
| camera_moved | 0 | 0 | 0 | 0.0 | 0.0 |
| camera_offline | 0 | 0 | 0 | 0.0 | 0.0 |
| loitering_at_porch | 0 | 16 | 0 | 12.0 | 0.0 |
| person_in_driveway_day | 0 | 43 | 0 | 32.2 | 0.0 |

Not active in daytime footage: person_in_driveway_at_night, running_at_night.
<!-- auto:long_footage end -->

**Hand check of all 19 suspicious-activity alerts** (2026-11-06, one frame 0.5 s before each alert, looked at by Claude; a single frame cannot show motion, and the track that fired was not marked):

| Rule | Alerts | What the frames show | False |
|---|---|---|---|
| fight (7 review + 2 HIGH) | 9 | People standing, walking or sitting near each other; nobody fighting. Both HIGH ones escalated from a review 3–5 s earlier (G508, G436). | 9 of 9 |
| crouching_at_door (HIGH) | 10 | Nobody crouching: people **sitting** on benches and chairs inside the "porch" zone (G331 waiting room 8, G508 corridor 2). | 10 of 10 |

- **Hourly false alarms in this footage:** 7.5 HIGH per hour from crouching, 1.5 HIGH + 5.2 review per hour from fights. **That is too many for a phone alert.** All came from 4 of the 9 cameras; 11 of the 16 clips had no suspicious alert.
- **The crouch rule cannot tell sitting from crouching.** Both give a short, wide box with hips near the knees. A bench on a real porch would trigger it too. It needs a fix (for example ignoring people who stay put on a seat, or a check on the shins) and a test on your look-alike clips. Not changed here: tuning on this footage would make the number meaningless.
- **The zone was partly to blame:** the "porch" drawn in the waiting room contains seats, which a real doorstep often does not.
- **Fight on MEVA vs the earlier "0 per hour":** the 274-second result was too short to mean much. This run shows the real rate is not zero.
- **0 for climbing, fall, vandalism, bike_moved** means none in 1.33 h on these views; it says nothing about recall.
- **Limits:** daytime only, so night rules are untested here; 9 cameras at one facility, mostly public indoor spaces rather than homes; scripted actors; `wall_minutes` was with the GPU shared with training, so it is not a speed figure.

## Surviving a hard kill (2026-11-06)

`uv run python scripts/crash_test_live.py --rounds 5`, 2026-11-06 11:32–11:36, lab PC, profile nvidia_tensorrt. The real `homeguard.main`: 4 public fake cameras, database, snapshots, clips, outbox (dry-run transport). Each round ran 20–32 s, then SIGKILL at a random moment; the last start was stopped with SIGTERM. Private data folder, so the real database was not touched. Raw: `~/hg-data/logs/crash_test_live_20261106_113616.json`.

| Machine | Check | Result |
|---|---|---|
| lab PC | Kills survived, restarted by themselves with no manual repair | 5 of 5 |
| lab PC | Database `integrity_check` after each kill | ok, 6 of 6 |
| lab PC | Events logged when fired vs stored in the database | 441 vs 441 (0 lost) |
| lab PC | Start to first frame after a kill | 7.4–8.6 s (same as a normal start; includes loading models) |
| lab PC | Clips on disk that do not play | 0 of 345 |
| lab PC | Half-written `.part` files left by the kills | 4, all removed at the next start |
| lab PC | Events whose clip was never finished | 11–23 per kill, ~10 s of events; the event stays, its clip path is cleared at the next start |
| lab PC | Alerts still pending at the end | 0 |

**Read this carefully:**
- **A kill loses the clips being recorded.** A clip needs 5 s after the event, so events in the last ~5–10 s keep their row and snapshot but get no clip.
- **"0 lost" does not mean it cannot happen.** Events wait in an in-memory queue for a moment, and this run never caught one there at about 3 events per second. Under heavy load a kill can lose what is queued (up to 512 jobs). The fix would be writing the row before the camera loop continues, which costs latency; not done.
- **SIGKILL is not a power cut.** The operating system still writes out what the process handed over. For a power cut, safety rests on SQLite (WAL, `synchronous = 2` measured, so each commit is synced to disk) and on `fsync` before each rename. **No real power-cut test was done.**
- **Delivery is at-least-once:** a kill between Telegram's reply and our "sent" commit repeats that message. The dry-run transport cannot show this happening.
- **Rule timers are in memory:** cooldowns restart, so a repeat alert is possible after a restart.

**Automated test:** `tests/test_crash_recovery.py` (CPU only, so it runs in CI) kills a real worker process mid-write 3 times on one folder. Every event the worker confirmed must still be in the database, with its alert and line count. The queue must drain in order, once each. Mutation check:
- Removing `clear_missing_media`: the test fails, as it should.
- Writing clips straight to their final name: **the kill test still passed**, because when Python dies ffmpeg sees end of input and finishes a valid shorter file. So a separate test uses a fake encoder that writes garbage and exits 1; that test fails on the mutation.

**Fixed by this work:**
- Clips were written straight to the final name, and ffmpeg's exit code was ignored.
- Snapshots, `zones.yaml`, the OSNet ONNX file and the TensorRT engine could be left torn. A truncated engine would have failed on every later start, because "file exists" counted as "already built".
- A torn last line in `events.jsonl` would have spoiled the next record.
- Event rows could point at clips that never appeared.
- After a long shutdown, the outbox would have sent old alerts; the 24 h limit only applied after a failed send. They are now marked failed without being sent.

## False alarm budget (2026-11-06)

**The number to quote: on held-out footage, 1.87 instant alerts per hour (5 in 2.67 h), of which 0.37 per hour were false. Before this work the same footage gave 56 notifications per hour.** The goal of under 1 instant alert per hour was **not met**: 3 of the 5 are one pan-tilt camera really moving. Without that rule it is 0.75 per hour.

All rows: shipped rules (`configs/eval/meva_rules.yaml`), daytime footage, 10 fps, recognition off (everyone is a stranger), lab PC. Rules were tuned on dev only and frozen at commit 0cb41b8 before any test split was replayed. Instant = Telegram alert (HIGH); digest = one line per rule per day (LOW); review = dashboard only.

| Dataset | Split | Hours | Date | Instant / h | Digest items / h | Review items / h | Before: notifications / h |
|---|---|---|---|---|---|---|---|
| MEVA 2018-03-15, cameras not in dev | **test_unseen (held out)** | 1.50 | 2026-11-06 | **3.33** | 72.0 | 17.3 | 77.3 |
| MEVA 2018-03-15, cameras also in dev | **test_seen_cameras (held out from tuning, scenes seen)** | 1.17 | 2026-11-06 | **0** | 17.1 | 10.3 | 28.3 |
| Both test splits | **held out** | 2.67 | 2026-11-06 | **1.87** | 48.0 | 14.2 | 55.9 |
| MEVA 2018-03-07 | dev_seen (**tuned on**) | 1.33 | 2026-11-06 | 0 | 44.2 | 4.5 | 53.2 |
| MEVA 2018-03-07 | dev_labelled (**tuned on**; tamper rules not run) | 1.50 | 2026-11-06 | 0 | 47.3 | 19.3 | 56.0 |
| MOT17 train (7) + COCO loop | no split (never tuned on; 3 sequences use a moving camera) | 0.08 | 2026-11-06 | 39.4 | 92.0 | 0 | not measured |

"Before" = HIGH + LOW, because every alert used to reach the phone (test_unseen includes the same 3 camera_moved). Test rows come from the real pipeline (`uv run python scripts/eval_long_footage.py --split <split>`, commit a54f376; raw `~/hg-data/logs/eval_long_footage_20261106_133948.json` and `_134929.json`), plus replays for "before". Dev rows come from the rule replay (`scripts/meva_rules_eval.py`, raw `~/hg-data/logs/meva_rules_{before,after}_20261106_1303.json`). The replay matched the real pipeline on every rule on `dev_seen` and on both test splits, except tamper rules, which it cannot run. MOT17: `uv run python scripts/eval_budget_mot17.py`.

Per rule, per hour after the change (the digest and review rows are not phone notifications):

| Rule | Route | test_unseen | test_seen_cameras | dev_seen | dev_labelled | MOT17 + COCO |
|---|---|---|---|---|---|---|
| crouching_at_door | instant | 0 | 0 | 0 | 0 | 0 |
| climbing | instant | 0 | 0 | 0 | 0 | 0 |
| fall | instant | 0 | 0 | 0 | 0 | 0 |
| vandalism | instant | 0 | 0 | 0 | 0 | 0 |
| bike_moved | instant | 1.33 | 0 | 0 | 0 | 0 |
| camera_moved | instant | 2.00 | 0 | 0 | not run | 39.4 |
| camera_covered, camera_offline | instant | 0 | 0 | 0 | not run | 0 |
| person_in_driveway_day | digest | 66.6 | 9.4 | 32.2 | 8.7 | 92.0 |
| loitering_at_porch | digest | 5.3 | 7.7 | 12.0 | 38.7 | 0 |
| fight | review | 17.3 | 10.3 | 4.5 | 19.3 | 0 |

**What the 5 held-out instant alerts were** (checked by eye and against MEVA's annotations):
- **camera_moved x3 (G339): correct.** G339 is a pan-tilt camera; the three frames show three different scenes. A fixed home camera would not do this. MOT17's 3 are also real: all on moving-camera sequences (05, 11, 13). An earlier run gave 4 (tamper checks follow wall-clock time, so counts vary slightly).
- **bike_moved at G638 15:15, t=117.8: correct.** Inside an annotated person_rides_bicycle (114–128 s): a parked bike was ridden away.
- **bike_moved at G638 14:55, t=171.8: false.** The bike never moved. The detector lost it for about 5 s while a person stood beside it. Not fixed: the fix would be tuned on test footage.

**Limits:** the footage is one facility with scripted actors, mostly public spaces rather than homes, and daytime only, so the HIGH night rules are not in this budget. A busy street past a home would give different digest numbers. Everyone counts as a stranger, which overstates what a home with enrolled family would see.

### 1. Crouch vs sit

**Data.** MEVA has **no crouch label**. From its annotations: sit = seconds after person_sits_down or before person_stands_up; bend = lowest moment of person_picks_up/puts_down_object; stand = person_opens_facility_door. Matched to our tracks by box overlap (`scripts/meva_posture_set.py`): dev 111 sit, 55 bend, 37 stand; test 44, 95, 22. Plus synthetic skeletons at camera tilts of 0, 20 and 40° (`tests/synthetic_skeletons.py`, unit tests only).

**Split (fixed in 892ed56 before any rule change):** dev = 2018-03-07; test_unseen = 2018-03-15 on 7 cameras not in dev; test_seen_cameras = 2018-03-15 on 5 dev cameras. All tuning and frame-viewing used dev, with one exception: one frame per test camera to draw zones, committed before any run on them.

**New rule** (`vision/actions.py crouching`): the head comes down while the feet stay where they were at the track's last upright moment (height ≤ 0.70, feet drift ≤ 0.25 heights), no seat under the hips (seat map: the detector's chair, bench and couch classes, every 30 s), knees bent if the ankles are visible. Dev findings: all 24 longest "low" runs were people sitting, so leg angles alone cannot work from high cameras. Requiring visible ankles rejected the one real crouch, because in a squat seen from above the body hides them.

| Split | Hours | False crouch alerts before | After | Per hour before → after |
|---|---|---|---|---|
| dev_seen (tuned on) | 1.33 | 10 | 0 | 7.5 → 0 |
| dev_labelled (tuned on) | 1.50 | 13 | 0 | 8.7 → 0 |
| **test_unseen (held out)** | 1.50 | 1 | 0 | 0.67 → 0 |
| **test_seen_cameras (held out)** | 1.17 | 11 | 0 | **9.4 → 0** |

The "before" alerts on test were not all hand-checked; they are called false because the rule they came from fired on sitting people everywhere it was checked.

Share of labelled frames called crouching, old → new rule (with each clip's seat map):

| Split | Sitting | Bending | Standing |
|---|---|---|---|
| dev | 32.5 % → 2.1 % | 12.8 % → 1.6 % | 0 → 0 |
| **test** | **37.9 % → 0.4 %** | 10.3 % → 0.2 % | 0 → 0 |

**Recall is NOT established. Please read this before quoting the zero.**
- MEVA contains **no true crouch lasting the rule's 5 s that we found**, so event-level recall on real footage is unmeasured.
- Hand-confirmed crouch-like moments, frame level: dev 1 of 1 (tuned on it, so it proves little); **held out 0 of 2**. One measures as straight-legged and may be a waist bend; the other is beside a seat at 0.78 of standing height. Both last 1–2 s.
- Synthetic squats pass at all three tilts, but that only shows the code does what it says.
- So 0 false alerts may partly mean the rule is strict. **It needs your staged clips** (`docs/recording_guide.md`, shot 2 and look-alike 8).
- **Sitting on unseen chairs can still look like crouching.** Outside door zones the frozen rule flagged 19 runs of at least 1 s on test, 3 of them at least 5 s, all in the G421 lobby; the 12 longest show people sitting or standing near tables. The door zone is what kept them from alerting.

### 2. Loitering and daytime driveway presence

Not retuned: **the counts are the same; they no longer reach the phone.** Both are LOW, so they appear as one line per rule in the evening digest (`events/policy.py`, tests in `tests/test_hub.py`). Held out they would be 48 pings per hour; the digest makes that one message a day. G339's driveway zone means little, because that camera pans. "Allow as guest" buttons now come only with instant alerts.

### 3. Fight (review-only, no HIGH)

The 5.2 per hour were already after the 2-second persistence rule. Full funnel (`scripts/meva_fight_funnel.py`; reviews, per hour in brackets):

| Split | Raw bursts (score ≥ 0.7) | After 2 s persistence | Plus pair within 2.0 body heights (shipped) |
|---|---|---|---|
| dev_seen (tuned on) | 132 (98.9) | 7 (5.25) | 6 (4.5) |
| dev_labelled (tuned on) | 327 (217.9) | 31 (20.7) | 30 (20.0) |
| **test_unseen (held out)** | 211 (140.6) | 31 (20.7) | **26 (17.3)** |
| **test_seen_cameras (held out)** | 62 (53.1) | 12 (10.3) | **12 (10.3)** |

So persistence removes 81–95 % of bursts, and proximity removes a further 0–16 %. On held-out footage the review list is 14.2 per hour, about the same as dev overall; the 5.2 on `dev_seen` was a low sample, not the true rate.

Public fight clips, share with a maximum score ≥ 0.7 (`scripts/eval_fight_clips.py`, 2026-11-06; a consistency check, not accuracy: the GRU trained on these clips):

| Pair limit (body heights) | Fight clips | No-fight clips | Fight clips lost | dev reviews (of 38) |
|---|---|---|---|---|
| none | 74.0 % | 16.7 % | – | 38 |
| **2.0 (shipped)** | **74.0 %** | 16.0 % | **0** | 36 |
| 1.5 | 73.3 % | 14.7 % | 1 | 33 |
| 1.0 | 68.7 % | 13.3 % | 8 | 29 |

**Proximity helps only a little without cost.** 2.0 is the only limit that loses no fight clip. Longer persistence cuts more on dev (4 s: 38 → 9), but public clips last 2–3 s, so its effect on real fights cannot be measured, and it was not adopted. Nobody fights in MEVA's activity list, so review items here should all be false; they were not hand-checked this time.

### 4. Clips after a hard kill

`uv run python scripts/crash_test_live.py --rounds 5`, same seed as before, lab PC, profile nvidia_tensorrt, 4 public fake cameras, 5 SIGKILLs + 1 clean stop. Raw: `~/hg-data/logs/crash_test_live_20261106_113616.json` (before), `_131553.json` (after).

| Machine | Check | Before (no spool) | After (spool + rebuild) |
|---|---|---|---|
| lab PC | Events stored that end with a playable clip | 345 of 441 (78 %) | **447 of 447 (100 %)** |
| lab PC | Shortest / median clip | not measured | 5.1 s / 9.9 s |
| lab PC | Kill to last frame safe on disk | not measured | **0.16–0.38 s** |
| lab PC | Events logged but not stored (memory queue) | 0 of 441 | **2 of 449** |
| lab PC | Start after a kill | 7.4–8.6 s | **12.2–16.2 s** (rebuilding clips) |
| lab PC | Database integrity | ok, 6 of 6 | ok, 6 of 6 |

- **Goal met for clips:** a kill costs under 0.4 s of footage, against a target of a second or two.
- **The memory-queue risk flagged last time showed up:** 2 events died in the queue. They have neither row nor clip. The earlier "0 lost" was luck at this event rate.
- **Starting is slower after a kill,** by about 4–8 s here, and this test fires events far more often than a home would.
- **Not measured:** the spool's effect on frame rate during events (it runs on its own thread, and only during events). Spool frames are not fsynced, so a real power cut may lose more.

## False alarm budget: fresh held-out days (2026-11-08) — the number to quote

`uv run python scripts/eval_long_footage.py --split fresh`, 2026-11-08, finished 03:52, lab PC (worker1: Xeon w5-2565X,
RTX 2000 Ada 16 GB, GPU shared with another user). Full pipeline at 10 fps, including the tamper rules (the replay
cannot run those). Report: `uv run python scripts/budget_report.py ~/hg-data/logs/eval_long_footage_20261108_035225.json`.

- **Data:** MEVA 2018-03-09, 03-11, 03-12, 03-13 (never looked at before this run): 60 five-minute clips, 5.0 h, the 15
  cameras that already had zones, chosen from S3 file names only and committed before download (acf39bc).
- **System:** frozen at 370e805 (recall suite fixes, bike "hidden" fix, tiled seat scan). Run once. After an incident
  (my power-cut script damaged model files, docs/progress.md) the run was restarted unchanged; the pose model and fight GRU
  were verified identical, the TensorRT detector engine was rebuilt (same model and settings, not checked bit-identical).

| route (events/policy.py) | count | per hour |
|---|---|---|
| all notifications if every event were sent | 65 | 13.0 |
| **instant (phone)** | **3** | **0.60** |
| daily digest (59 driveway by day, 1 loitering) | 60 | 12.0 |
| review list only (fight) | 2 | 0.4 |

Per day, instant/h: 03-09 0.8, 03-11 0.8, 03-12 0.8, 03-13 0.

**Hand check, every instant alert and every review item (contact sheets, `scripts/review_sheet.py`):**
- 3 instant = `camera_moved` on G339, one per clip on 03-09/11/12: the view really changes in the first 10-25 s (a
  patrolling pan-tilt camera). **Correct: 0 false instant alerts, 0.0 false/h.** A fixed home camera would not do this.
- 2 fight review items (G328, 2018-03-12 10:40, t=171.0 and 173.4): two people walking side by side on a footpath.
  **Both false.**
- Not checked by eye: the 60 digest events.

**Compared with the first held-out split (2018-03-15, 2.67 h):** instant 1.87/h -> 0.60/h, false instant 0.37/h -> 0/h.
Not worse. Caveats: the fresh set covers fewer busy indoor scenes per hour than test_unseen (driveway/loitering 12.0/h vs
48.0/h digest), and 3 alerts in 5 h is a small count: the 95 % interval for the instant rate is roughly 0.12-1.75/h.
Below 1 instant alert per hour on this set; with no pan-tilt camera, 0.

## Fall recall: dev vs held-out test (2026-11-08, batch 2)

Split stated before any change: **CAUCAFall = dev** (its missed falls had been looked at frame by frame the batch
before), **GMDCSA-24 = held-out test** (seen only as totals before). Everything was chosen on dev and frozen at e44630e;
then `uv run python scripts/fall_eval_test.py` and `uv run python training/train_fall_gru.py --test` ran once,
2026-11-08 13:07, lab PC (worker1). Raw: `~/hg-data/logs/fall_eval_test_20261108_130803.json`, `train_fall_gru_*.json`.
Alert = the shipped rules fired within 1 s before to 3 s after the labelled fall (replay of the full-pipeline pose cache).

| variant | dev: CAUCAFall falls | dev: false on 50 daily clips | test: GMDCSA-24 falls | test: false on 81 daily clips |
|---|---|---|---|---|
| frozen rule (baseline) | 7/50 | 0/50 | 27/76 | 0/81 |
| rule v2: head drop 0.30, 1 s grace (in-sample on dev) | 15/50 | 0/50 | 38/76 | 1/81 |
| fall GRU alone (5-fold CV by actor on dev; window level) | 29/50 | 0/50 | 24/76 | 0/81 |
| **shipped: frozen rule OR fall GRU** | **32/50** (rule + CV GRU) | **0/50** | **28/76** | **0/81** |

- **Why the misses on dev** (`scripts/fall_analysis.py`): of 43, the head came down slower than the 45 % per second limit
  (18); falls along the high camera's view axis, where the fallen body still looks as TALL as standing (15); track breaks
  (8); person lost (2).
- **Rule v2 was rejected on dev**, before the test run: it fires on 11/20 synthetic slow lie-downs (someone lying down on
  purpose would get a phone alert). It scored best on test; that is reported, not acted on (switching now would be
  tuning on the test set).
- **The fall GRU** (`training/train_fall_gru.py`, `vision/actions.py FallGRU`): 2 s windows of one person's skeleton,
  trained on CAUCAFall + 20,000 MEVA dev windows of normal life; threshold 0.9 = the highest CV recall with 0 dev false
  alarms; judged only when the ankles are visible at the window start (a dev false alarm: someone bending at the frame
  edge). MEVA dev with it: 0 instant/h. MEVA test caches (2.67 h, not used for it): 0 GRU alarms.
- **The dev gain did not transfer**: +25 falls on dev, +1 on test. GMDCSA-24's camera is lower and its clips shorter
  (many end < 2 s after the fall, before the rule's 2 s wait); the GRU learned CAUCAFall's room and corner camera from
  10 actors. Honest reading: fall recall on unseen real video is still ~0.37, with 0 false alarms on 131 daily clips.
- **Known risk**: 7/20 synthetic slow lie-downs fire through the GRU path (stick figures are far from its training
  data, but it is a warning). GMDCSA-24 "sleeping on the bed" clips gave 0 false alarms.

## Power cut (simulated): what survives, before and after the durability fix (2026-11-08)

`uv run python scripts/power_cut_sim.py --rounds 3 --seconds 60 [--system-src <worktree of d483bb8>/src]`, 2026-11-08,
lab PC (worker1), 4 public fake cameras, profile nvidia_tensorrt. Raw: `~/hg-data/logs/power_cut_sim_*_before.json`,
`*_after.json`. "Before" = the code at d483bb8 run from a git worktree; "after" = this commit; same simulator.

**The gap (unchanged):** no real power cut and no page-cache drop (needs root; and drop_caches only drops clean pages).
The system runs under strace; the disk is rebuilt as a cut could leave it (worst case: only fsynced data and names whose
folder was fsynced; typical ext4: also anything older than the 35 s writeback deadline), then the real system restarts on
it and its start-up recovery runs. Not modelled: torn sectors, disks that lie about fsync.

| | stored events (3 rounds) | ... with a playable clip, worst case | ... typical ext4 | database |
|---|---|---|---|---|
| process kill (reference) | 157 / 164 / 157 | 157 / 164 / 157 | | ok |
| **before** (d483bb8) | 157 / 164 / 157 | **0 / 0 / 0** | 67 / 81 / 78 | ok 6/6, 0 stored events lost |
| **after** (this fix) | 146 / 145 / 155 | **146 / 145 / 154** | 146 / 145 / 154 | ok 6/6, 0 stored events lost |

**Correction:** the numbers first reported for the old code ("31-49 % keep a clip, at most 1 event lost") were wrong:
the simulator dropped every call that strace had split across two lines because another thread ran in between, which
on a busy run is most writes and fsyncs of the spool thread. Fixed (`joined_lines`, test in tests/test_power_cut_sim.py);
with the fixed parser the old code keeps NO clip in the worst case.

**What changed:** `atomic.publish` fsyncs the folder (and its parent) after the rename; the frame spool fsyncs its new
frames and folders once a second in one batch (a cut loses at most ~1 s of the safety copy); the database folder is
fsynced when the database is created; SQLite `synchronous=FULL` is now set explicitly (it already was the default here).

**Cost** (`scripts/bench_multicam.py --seconds 120 --sequential-only --storage --profile nvidia_tensorrt --rules
configs/eval/bench_rules.yaml`, 2 runs each, storage ON in a private folder, 2026-11-08 12:2x-12:3x; GPU 0-7 % at the start
of three runs, 26 % from another user at the start of "before 2"):

| | fps per camera (mean of 4) | latency p95, mean of 4 cameras | p95, worst camera |
|---|---|---|---|
| before | 8.53 / 8.71 | 215 / 207 ms | 228 / 216 ms |
| after | 8.29 / 8.48 | 237 / 217 ms | 250 / 229 ms |

About -3 % fps and +10 to +20 ms p95; the run-to-run spread is of the same size, so the cost is small but not zero.

### Recall suite: what it shows (2026-11-08, read before the tables below)

Goal: show the crouch, climb, fall and bike-theft rules are not inert, without staged home clips. Three kinds of
evidence, never mixed in one number. Lab PC (RTX 2000 Ada 16 GB, GPU shared with another user at ~29 %; no timing here).

| rule | synthetic (stick figures) | semi-synthetic (real MEVA dev skeletons, edited) | real (public video, full pipeline, held out) |
|---|---|---|---|
| fall | sideways 20/20; toward the camera 0/20 (known limit: the box gets short, not wide); look-alikes 0/60 | 30/30 (real walkers rotated, 5 cameras) | GMDCSA-24: alert 27/76 (0.36), state 39/76; CAUCAFall: alert 7/50 (0.14), forward 0/10, backward 2/10, left 1/10, right 4/10, from sitting 0/10. False alarms 0/81 and 0/50 daily-activity clips |
| crouch at door | 6-15 s squat 19/20; look-alikes (tie shoe, waist bend, sit on a known seat, sit on a seat the detector missed) 0 | the one real dev squat re-timed to 6-12 s: 10/10; 2-3 s: 0/10 | CAUCAFall kneel: state 7/10, alert 0/10; pick up: state 1/10, alert 0/10 (a proxy: nobody stays low 5 s in these clips); sit down / walk / hop: 0 alerts |
| climb | 15/20 (misses: slow climbs near 0.3 body heights per second); stairs, reach up, jump: 0 | 27/30 (17/30 before the head fix) | none: no public climbing video found (docs/data_requests.md) |
| bike theft | ridden off 20/20, carried off and lost by the detector 20/20; walk past 0 | ridden off 6/6, lost 6/6 (one real parked bike, G341) | none: no public bike-theft video with a free licence |

Bugs the suite found (fixed in this batch, each with a test):
1. **The fall rule could never fire**: `fell()` is true for ~1 s, the rule waits 2 s. Now a fall latches until the
   person gets up; the head must come down 45 % of standing height within 1 s; not onto a known seat.
2. **Zones drawn to the frame edge missed people cut by the edge** (feet at y = 1.0 are "outside" for ray casting).
   Ground points are now kept just inside the frame.
3. **Climbing needed a visible nose**: someone climbing away from the camera never counted. The head is now the
   highest visible face point, else shoulders minus 0.2 body heights.
4. **A parked bike hidden by a person for 6 s raised a theft alert** (10/10 synthetic, 6/6 semi): step 2 below.

Held-out ablation on the real fall clips (`scripts/recall_fall_ablation.py`; reported, NOT used to tune; the rule
stays as frozen): without the head-drop condition, GMDCSA-24 falls 30/76 alert but daily activities 2/81 false (6/81
with the old seat map); CAUCAFall falls 16/50, 0/50 false. The head-drop condition costs recall on CAUCAFall's high corner camera and buys precision on GMDCSA-24.

What it does NOT show: detector + pose recall for crouch, climb and bike theft on real footage (no public data),
falls along the camera's view axis, and anything at night except CAUCAFall's IR clips. Datasets that would help
but need an agreement: NTU RGB+D 60/120 (squat, pick up, falling skeletons), RWF-2000 (fights).

<!-- auto:recall_suite start -->
### Recall suite: crouch, climb, fall, bike theft (scripts/recall_suite.py)

`uv run python scripts/recall_suite.py all --metrics`, 2026-11-08T02:43:57, worker1: Intel(R) Xeon(R) w5-2565X, 18 cores, NVIDIA RTX 2000 Ada Generation 15.6 GB. Raw: `/home/jawad/hg-data/logs/recall_suite_20261108_024452.json`.

**Synthetic (stick figures: rule logic and timing only)**

| rule | scenario | kind | evidence | rate | reads_as | note |
|---|---|---|---|---|---|---|
| crouching_at_door | squat_at_door | event | synthetic | 19/20 | recall 0.95 |  |
| crouching_at_door | sit_on_known_seat | look-alike | synthetic | 0/20 | false alarms on 0 of 20 |  |
| crouching_at_door | sit_on_seat_detector_missed | look-alike | synthetic | 0/20 | false alarms on 0 of 20 | the seat map is the only thing that tells sitting from squatting here |
| crouching_at_door | tie_shoe_2-3s | look-alike | synthetic | 0/20 | false alarms on 0 of 20 |  |
| crouching_at_door | waist_bend_8s | look-alike | synthetic | 0/20 | false alarms on 0 of 20 |  |
| climbing | climb_gate | event | synthetic | 15/20 | recall 0.75 |  |
| climbing | jump_hands_up | look-alike | synthetic | 0/20 | false alarms on 0 of 20 |  |
| climbing | reach_up_shelf | look-alike | synthetic | 0/20 | false alarms on 0 of 20 |  |
| climbing | walk_up_stairs | look-alike | synthetic | 0/20 | false alarms on 0 of 20 |  |
| fall | fall_sideways | event | synthetic | 20/20 | recall 1.00 |  |
| fall | fall_toward_camera | event | synthetic | 0/20 | recall 0.00 | along the view axis the box gets short, not wide |
| fall | bend_to_pick_up | look-alike | synthetic | 0/20 | false alarms on 0 of 20 |  |
| fall | lie_down_slowly | look-alike | synthetic | 0/20 | false alarms on 0 of 20 | someone lying down on purpose (a lawn, a bench); used to design the head-drop condition, so not evidence |
| fall | sit_down | look-alike | synthetic | 0/20 | false alarms on 0 of 20 |  |
| bike_moved | bike_carried_off_detector_lost_it | event | synthetic | 20/20 | recall 1.00 |  |
| bike_moved | bike_ridden_off | event | synthetic | 20/20 | recall 1.00 |  |
| bike_moved | bike_hidden_by_person | look-alike | synthetic | 0/20 | false alarms on 0 of 20 |  |
| bike_moved | bike_hidden_by_person_new_id | look-alike | synthetic | 0/20 | false alarms on 0 of 20 |  |
| bike_moved | walk_past_parked_bike | look-alike | synthetic | 0/20 | false alarms on 0 of 20 |  |

**Semi-synthetic (real MEVA dev skeletons and boxes, edited into the event)**

| rule | scenario | kind | evidence | rate | reads_as | note |
|---|---|---|---|---|---|---|
| bike_moved | real_bike_lost_while_carried | event | semi-synthetic | 6/6 | recall 1.00 | from 1 source camera(s) |
| bike_moved | real_bike_ridden_off | event | semi-synthetic | 6/6 | recall 1.00 | from 1 source camera(s) |
| bike_moved | real_bike_hidden_by_person | look-alike | semi-synthetic | 0/6 | false alarms on 0 of 6 | from 1 source camera(s) |
| climbing | real_walker_climbs | event | semi-synthetic | 27/30 | recall 0.90 | from 5 source camera(s) |
| crouching_at_door | real_squat_retimed_6-12s | event | semi-synthetic | 10/10 | recall 1.00 | from 1 source camera(s) |
| crouching_at_door | real_squat_retimed_2-3s | look-alike | semi-synthetic | 0/10 | false alarms on 0 of 10 | from 1 source camera(s) |
| fall | real_walker_falls | event | semi-synthetic | 30/30 | recall 1.00 | from 5 source camera(s) |

**Real (public videos, full pipeline)**

| rule | scenario | kind | evidence | rate | reads_as | note |
|---|---|---|---|---|---|---|
| crouching_at_door | CAUCAFall Hop | look-alike | real | alert 0/10, state 0/10 | false alarms on 0 of 10 clips |  |
| crouching_at_door | CAUCAFall Kneel | event | real | alert 0/10, state 7/10 | recall 0.00 (state 0.70) |  |
| crouching_at_door | CAUCAFall Pick up object | event | real | alert 0/10, state 1/10 | recall 0.00 (state 0.10) |  |
| crouching_at_door | CAUCAFall Sit down | look-alike | real | alert 0/10, state 2/10 | false alarms on 0 of 10 clips |  |
| crouching_at_door | CAUCAFall Walk | look-alike | real | alert 0/10, state 0/10 | false alarms on 0 of 10 clips |  |
| fall | CAUCAFall daily activities | look-alike | real | alert 0/50, state 0/50 | false alarms on 0 of 50 clips |  |
| fall | CAUCAFall falls | event | real | alert 7/50, state 8/50 | recall 0.14 (state 0.16) |  |
| fall | GMDCSA-24 daily activities | look-alike | real | alert 0/81, state 0/81 | false alarms on 0 of 81 clips |  |
| fall | GMDCSA-24 falls | event | real | alert 27/76, state 39/76 | recall 0.36 (state 0.51) |  |
<!-- auto:recall_suite end -->

## Fresh clone: a new user's first run (2026-11-08)

Machine: lab PC (RTX 2000 Ada, Ubuntu, Xeon w5-2565X), GPU idle (8 %, 574 MiB used by others at the start).
Setup: `git clone git@github.com:MA-jawad/homeguard.git` at a1dac03 into a NEW home folder (`HOME=<scratch>/home`,
so no `~/hg-data`, no uv cache, no Ultralytics settings, no `.env`), README steps only. Camera: a stand-in RTSP
stream (`scripts/fake_camera.py --path front --port 8564`, the public COCO loop) entered in `init` as camera `front`.
The fixes below were copied into that clone and the steps re-run.

| Step | Time | Result |
|---|---|---|
| `git clone` | 5 s | |
| `uv sync` | 341 s | 6.9 GB into the uv cache (PyTorch + CUDA wheels), 17 MB venv (links) |
| `homeguard doctor --no-cameras` | 4 s | profile nvidia_cuda |
| `homeguard selftest --recall` | 11 s | PASS |
| `homeguard init` | | wrote cameras.yaml, pipeline.yaml |
| `homeguard models` | 6 s | yolo26s-pose.pt from the Hugging Face mirror (GitHub 504); yolo26m.pt already there |
| `homeguard run --bot-dry-run` (start to "running") | 8 s | 30 fps, 15 events in 140 s, clean stop on Ctrl-C, `/health` ok |

What broke before the fixes (commit after a1dac03):
- `init` + shipped rules: 7 of 15 rules (driveway day/night, gate in day/night, porch loitering, bike, crouch) still
  watched camera `replay`, so they could never fire; doctor said "All good". Now: init moves them to the user's camera
  with placeholder shapes, doctor lists inert rules.
- `selftest --recall` crashed right after `init` (its rules copy kept rules whose zones the test zones lack). Fixed.
- First `run`: GitHub answered 504 for yolo26s-pose.pt (and yolo26m.pt) for > 30 min; Ultralytics' 3 retries gave
  a 60-line traceback. Now: `homeguard models` (and `run`) try GitHub then Ultralytics' Hugging Face copy, check the
  SHA-256 (the Hugging Face files of yolo26n/m/s-pose were byte-identical to GitHub v8.4.0), and fail in one line.
- `init` crashed with EOFError when input ended. Now it stops with "setup cancelled; nothing written".
Not tested on the fresh clone: the TensorRT and OpenVINO extras, a CPU-only machine, Windows, Docker.

## Furniture zones for the fall rule (2026-11-08, batch 3)

Settings fixed in `docs/decisions.md` before any run: COCO bed + couch from the existing seat scan (confidence 0.10,
whole frame + 4 tiles), body point = hips, inside the box with no margin. Machine: lab PC, GPU idle (1 %).
Seat map unchanged by adding beds to the scan: 52 of 52 sampled real clips gave identical seat boxes.

**Synthetic** (`draw_all(20)`, 20 draws each, logic only; scenarios written for this feature):

| scenario | rule, off | rule, auto | rule OR GRU, off | rule OR GRU, auto |
|---|---|---|---|---|
| fall sideways (event) | 20/20 | 20/20 | 20/20 | 20/20 |
| fall beside a known bed (event) | 20/20 | 20/20 | 20/20 | 20/20 |
| fall ONTO a known bed (event) | 20/20 | **0/20** | 20/20 | **0/20** |
| lie down slowly, no bed found (look-alike) | 0/20 | 0/20 | **10/20** | **10/20** |
| lie down slowly on a known bed (look-alike) | 0/20 | 0/20 | 6/20 | **0/20** |

The "7/20" GRU risk of the last batch came from seeds 0-19; these draws give 10/20: 17 of 40 slow lie-downs in all.

**Real video** (`uv run python scripts/fall_furniture_eval.py dev|test`, same clips and models, only the setting differs):

| set | clips with a bed/couch found | variant | furniture off | furniture auto |
|---|---|---|---|---|
| CAUCAFall (dev) | 4/100 | frozen rule | 7/50 falls, 0/50 false | 7/50, 0/50 |
| CAUCAFall (dev) | | rule OR GRU (GRU trained on these clips) | 28/50, 0/50 | 28/50, 0/50 |
| **GMDCSA-24 (test, one run)** | see below | frozen rule | 27/76, 0/81 | **17/76**, 0/81 |
| **GMDCSA-24 (test, one run)** | | **rule OR GRU (shipped)** | **28/76, 0/81** | **17/76**, 0/81 |

On the held-out set `furniture: auto` hid 11 of 28 alerted real falls and removed no false alarm (0/81 either way,
"sleeping on the bed" included). Cause, seen on one lost clip (Subject 2, Fall 16): the low-confidence seat scan calls
the floor mat a bed, and the person lies on that mat after the fall. **Decision: the option ships OFF by default**
(drawn `exclude_zones` are the safe way to exclude a bed); not re-tuned on this set. A stricter bed detector (higher
confidence) is the obvious next try, but it needs a dev set with beds (CAUCAFall has 4 clips with any).

## Robustness sweep: what degrades results (2026-11-08, batch 4)

`uv run python scripts/robustness_sweep.py`, lab PC, 2026-11-08 16:20-17:05, GPU shared with night training (accuracy
only; no timing reported). Raw: `~/hg-data/logs/robustness_sweep_20261108_*.json`. Footage: MOT17-02/04/09 (static
cameras, 72.5 s, full ground truth), shipped detector, tracker and the MOT17 test rules/zones, nothing tuned. One
problem added at a time (scripts/robustness_sweep.py docstring has the exact recipes). Counting and events are always
compared with what really happened, so a rotated camera's misplaced lines count as errors, as they would at home.

| condition | person recall | precision | HOTA | IDF1 | ID switches | line totals (truth 40) | crossings found | events correct / false (of 60 expected) |
|---|---|---|---|---|---|---|---|---|
| clean | 0.622 | 0.806 | 37.4 | 41.4 | 94 | 38 | 0.78 | 49 / 22 |
| rain + noise | 0.602 | 0.752 | 37.1 | 42.3 | 162 | 36 | 0.78 | 50 / 19 |
| low light (25 %, noise) | 0.561 | 0.805 | 34.4 | 38.5 | 134 | 40 | 0.80 | 49 / 26 |
| occlusion (pillar + bush) | 0.641 | 0.715 | 37.8 | 43.9 | 167 | **22** | **0.40** | 33 / 21 |
| camera rotated 5 degrees | 0.565 | 0.775 | 32.7 | 38.1 | 94 | 34 | 0.63 | 41 / 23 |
| 640 px wide instead of 1920 | 0.602 | 0.808 | 37.5 | 41.1 | 92 | 34 | 0.78 | 49 / 16 |

What a user should take from it:
- **An object over a counting line is the worst case:** counts fell from 38 to 22 of 40 and only 40 % of crossings
  were found, because people vanish exactly where they cross. Draw lines where nothing ever stands in front of them.
- **A camera knocked a few degrees** costs 25-40 % of crossings and events (the drawn lines no longer sit where they
  were), more than any image problem here: redraw zones after moving a camera. (Its detection recall is partly
  understated: the ground-truth box of a rotated person is the box around its rotated corners, a bit too large.)
- **Rain/noise** mostly breaks tracks (ID switches 94 -> 162) and adds false detections; totals barely move.
- **Low light** loses ~10 % of people (recall 0.62 -> 0.56) and tracks; counts held on this footage.
- **A 640 px stream** is almost free here (the detector runs at 640 px anyway); totals 38 -> 34.
- Occlusion raised recall slightly while lowering precision; not investigated. Events per hour on these busy streets
  are thousands (every line crossing is an event), so only the relative changes matter, not the rate.
Limits: synthetic degradations on 72 s of daytime street video; real rain, IR night images and lens dirt differ.

## Night detector, attempt 3: head only, early stop, brightness-routed night model (2026-11-08, batch 4) — all rejected

Plan and rule committed before training (7c9c9f4, docs/decisions.md). Lab PC (RTX 2000 Ada); GPU shared with the
robustness sweep during (b) and (c), which affects time only. Selection on VAL only: ExDark val (night, 1,800) and
500 held-out COCO train images (day). Base on val: night 0.424, day 0.590. Rule on TEST: night mAP50-95 up AND
4-class COCO val2017 down by at most 0.01. Raw: `~/hg-data/logs/night3_{a,b,c}_*.json`.

| attempt | what | val result | test result | verdict |
|---|---|---|---|---|
| (a) head only | layers 0-22 frozen, Detect head trained, lr 0.0001, 10 epochs (`training/night_attempt3.py a`) | epoch 1: night 0.483, **day 0.556 (-0.034)** -> early stop | not run (pre-set: no qualifying epoch) | **rejected** |
| (b) fewer epochs, early stop | backbone frozen, lr 0.0002, 5 epochs, per-epoch night/day val (`... b`) | epoch 1: night 0.509, **day 0.490 (-0.100)** -> early stop | not run | **rejected** |
| (c) night model by brightness | default by day; try 2 (best night val 0.576 of 25 candidates) when mean grey < 89 (val routing accuracy 0.94) (`training/night_router.py`) | - | night **0.431 -> 0.536 (+0.105)**; day **0.526 -> 0.515 (-0.011)**, 922 of 5,000 day images went to the night model | **rejected by 0.0013** |

- The evaluator for (c) pools predictions of two models; checked against Ultralytics' own val on the default model:
  0.4306 vs 0.4324 (night), 0.5264 vs 0.5272 (day), within the pre-set 0.005.
- **Costs of (c), had it passed:** second model +54 MiB VRAM (264 -> 318 MiB for the two in one process), the same
  5.1 ms per 1080p frame (only one model runs per frame), router 1.3 ms per 1080p frame (grey mean).
- **Why even the head moves day accuracy:** after one epoch on the mix, each fine-tune lost 0.03-0.10 day val; the
  warm-up epoch alone (high bias learning rate) does damage. (c) avoids training damage but sends bright-ish daytime
  images (18 % of day val, 922 of 5,000 day test images) to the night model.
- **Not re-tuned:** moving the threshold below 89 would very likely pass, but choosing it now would be fitting the test
  set. The next honest try is a router threshold set on val with a pre-set cap on day images routed (e.g. <= 5 %),
  measured on a fresh night set (NightOwls, direct download, non-commercial) instead of the used ExDark test.
- Default detector unchanged. All night weights stay in `~/hg-data/runs/` (ExDark: non-commercial).

## Platforms: fresh installs and first run per profile (2026-11-08, batch 4)

Lab PC (RTX 2000 Ada, Xeon w5-2565X, Ubuntu), GPU otherwise idle during the runs. Each install in a fresh clone from
GitHub with an EMPTY home folder (no uv cache, no `~/hg-data`); download times shared bandwidth with a 13 GB dataset
download, so treat them as rough. One camera: the stand-in RTSP stream (public COCO loop, 1280x720, 30 fps) entered
in `homeguard init`; `homeguard run --bot-dry-run --seconds 90`, run twice (the first builds exports).

| profile | install | download (uv cache) | first start -> watching | later starts | fps (camera 30) | p95 latency | process CPU |
|---|---|---|---|---|---|---|---|
| nvidia_tensorrt (`uv sync --extra tensorrt`) | 1,057 s | 12 GB | **458 s** (TensorRT engines: detector 208 s, pose 217 s) | 5.0 s | 30.0 | 15 ms | 53 % |
| nvidia_cuda (same clone, `--profile nvidia_cuda`) | (default `uv sync` 341 s, 6.9 GB: stranger test) | | 6.0 s | 6.4 s | 30.0 | 22 ms | 58-62 % |
| cpu_openvino (`uv sync --extra cpu --extra openvino`, GPU hidden) | 101 s after the fix (441 s before) | 2.6 GB (7.7 GB before) | 12.4 s (OpenVINO export) | 4.7 s | 10.0 (frame skip 3: its maximum) | 17-20 ms | 277-281 % |

- CPU profile: detection only (no pose alerts), as documented; `doctor`, `selftest --recall` (PASS) and `models` all
  worked in the CPU clone. A plain `uv run` there re-installed CUDA PyTorch (README now says `--no-sync`).
- Docker: not built or run here (no root; AppArmor blocks rootless containers). CI builds it (`.github/workflows/docker.yml`).
- macOS: resolver-checked only (installable on macOS 14+ arm64 after the fix); Windows: resolver-checked, steps in
  docs/windows.md, untested.

## Multi-camera identity handover on MEVID (2026-11-08, batch 4)

Protocol fixed before scoring (docs/decisions.md, cd6a7e3). `uv run python scripts/eval_handover_mevid.py embed|score|face`,
lab PC, 2026-11-08 17:25-18:20. MEVID test split (54 people, 113 outfits, 1,754 real tracklets from MEVA cameras;
licence: see licenses.md). System under test frozen: IdentityResolver with configs/identity.yaml (body threshold 0.80,
margin 0.05, 3 crops; chosen on Market-1501), OSNet-AIN, the live adaptive ReID schedule at 10 fps, InsightFace with
configs/face.yaml. Recognition ON. Nothing tuned on MEVID. Raw: `~/hg-data/logs/handover_mevid_*.json`.

**1. Face at the door** (door track = each outfit's closest view, median crop 287 px tall; 52 of 54 people enrolled
from their front check-in photos, in memory only; 2 had no usable face in them):

| door tracks | named correctly | named wrongly | not named | had a face at all | had a face passing the quality gate |
|---|---|---|---|---|---|
| 113 | **29 %** | 0.9 % (1) | 70 % | 92 % | 51 % |

**2. Body handover to other cameras, given the door named the person** (face success assumed, to isolate this step):

| setting | tracks | correct name | wrong name (first / at any moment) | no name | time to correct name, median / p90 |
|---|---|---|---|---|---|
| H: household of 4 people, 200 sampled days — family on other cameras | 9,313 | **16 %** | 0.1 % / 0.1 % | 84 % | 4.9 s / 19.9 s (tracks last 23 s median) |
| H: 20 strangers' tracks per day | 4,000 | - | **0.6 %** given a family name | 99.4 % | - |
| A: ~50 people enrolled per pseudo-day — enrolled people on other cameras | 874 | 14 % | 4.2 % / 4.3 % | 82 % | 4.9 s / 19.6 s |
| A: people absent that day | 2,262 | - | 1.0 % | 99 % | - |

**End to end (door face x handover), household:** about 0.29 x 0.16 = **~5 % of a family member's appearances on
another camera carry their name**; the rest stay "unknown" (alerts as for a stranger). Wrong names are rare: 0.1 % of
family tracks, 0.6 % of strangers' tracks (a stranger could silence a LOW alert; HIGH alerts need a fresh face).

**How this differs from a real home** (plainly):
- Faces: MEVA cameras are mounted high and far; a doorbell camera sees a face at 1-2 m. Door-face success at home
  should be much higher than 29 %. Enrolment here used 1-2 check-in photos; at home you enrol several.
- Clothes and cameras: MEVA's cameras differ a lot (indoor/outdoor, angle, light), which is what makes the body match
  fall below the 0.80 threshold 84 % of the time; two cameras around one house are usually more alike. But a home has
  4 family members who may dress alike, and lighting changes over a day more than within MEVA's 5-minute clips.
- Tracks: ground-truth tracklets, not our detector + tracker; real tracks break and mix people, which would lower
  both correct and wrong rates' reliability.
- Timing: chips assumed to be 30 fps; "time to name" counts from the first frame of the other-camera track.
- Fix ideas (not tried; would need a dev split first): a per-home threshold learned from the first days of approved
  sightings; more door crops per person; the face step on every camera where faces are big enough.
- A harness bug was found and fixed during this run: the first face run enrolled nobody (check-in names use "-F.jpg"
  and "-f.jpg"); only the fixed run is reported.

## Accuracy batch: stock detector sweep, size x input size (2026-11-10)

Machine: lab PC (`worker1`), RTX 2000 Ada 16 GB, torch 2.15.0+cu132, PyTorch FP16, batch 1. Command:
`uv run python scripts/benchmark_detect.py --models yolo26m yolo26l yolo26x --precisions fp16 --imgsz 640 960 1280 --mot17`,
2026-11-10 13:16 to 13:37. Raw: `~/hg-data/logs/benchmark_detect_20261110_131647.json`. No other GPU job ran;
**CPU shared** (four dataset downloads and one test-suite run were going), which can add to the batch-1 times, not to mAP.
COCO = val2017, 5,000 images, our 4 classes, conf 0.001. MOT17 = `training/prepare_mot17_det.py` (533 frames, every 10th
of the 7 train sequences, person only; distractors/reflections unlabelled, so not comparable to MOTChallenge scores).
Speed = the synthetic COCO video (1280x720) at that input size.

| Model | imgsz | FPS | infer p50 ms | process VRAM MB | COCO 4-cls mAP50-95 | person / bicycle / car / motorcycle | MOT17 person mAP50-95 | MOT17 mAP50 | MOT17 recall |
|---|---|---|---|---|---|---|---|---|---|
| yolo26m | 640 | 162.3 | 4.6 | 266 | 0.527 | 0.630 / 0.410 / 0.520 / 0.548 | 0.365 | 0.624 | 0.560 |
| yolo26m | 960 | 107.6 | 7.2 | 304 | 0.514 | 0.611 / 0.419 / 0.549 / 0.477 | 0.407 | 0.679 | 0.611 |
| yolo26m | 1280 | 66.8 | 13.0 | 346 | 0.438 | 0.530 / 0.358 / 0.536 / 0.330 | 0.418 | 0.698 | 0.637 |
| yolo26l | 640 | 146.5 | 5.3 | 294 | 0.540 | 0.643 / 0.417 / 0.539 / 0.562 | 0.364 | 0.613 | 0.541 |
| yolo26l | 960 | 85.7 | 9.5 | 332 | 0.528 | 0.628 / 0.427 / 0.564 / 0.492 | 0.400 | 0.664 | 0.597 |
| yolo26l | 1280 | 54.3 | 16.6 | 388 | 0.460 | 0.547 / 0.378 / 0.552 / 0.362 | 0.416 | 0.693 | 0.620 |
| yolo26x | 640 | 90.4 | 9.4 | 464 | 0.563 | 0.657 / 0.452 / 0.564 / 0.580 | 0.370 | 0.624 | 0.557 |
| yolo26x | 960 | 48.6 | 18.3 | 490 | 0.532 | 0.629 / 0.439 / 0.582 / 0.478 | 0.410 | 0.676 | 0.617 |
| yolo26x | 1280 | 30.9 | 30.4 | 574 | 0.452 | 0.534 / 0.383 / 0.566 / 0.326 | 0.423 | 0.706 | 0.644 |

Reading:
- **COCO falls at larger inputs for every size** (x: 0.563 / 0.532 / 0.452). COCO photos are at most 640 px, and the stock
  models were trained at 640, so a 1280 input blows objects up past the sizes the model learned; motorcycle suffers most.
- **MOT17 rises with input size for every model** (x: 0.370 / 0.410 / 0.423): small, distant people become findable.
  Model size matters much less there than input size (at 1280: m 0.418, l 0.416, x 0.423).
- Best stock COCO: yolo26x@640 (0.563, +0.036 over today's yolo26m@640). Best stock MOT17: yolo26x@1280 (+0.058).
- Hardware needed at runtime: all fit easily (largest process 574 MB). yolo26x@960 runs 48.6 fps batch 1 on this GPU
  (PyTorch FP16), so ~4 cameras at 10 fps each, before TensorRT.
- Choice for the fine-tune: **yolo26x at 960** (docs/decisions.md). This pick looked at COCO val and MOT17 (the task asked for
  this benchmark); the fine-tune itself is judged on the pre-registered val split, and COCO val / MOT17 stay its test.

## Accuracy batch: pretrained video action models, Stage A (frozen backbone + linear head), DEV only (2026-11-10)

Protocol pre-registered in `configs/eval/accuracy_splits.yaml` (amendment 2026-11-10 14:20) before any run.
`uv run --no-sync python training/video_actions.py features --backbone <b>` then `... stage_a`, 2026-11-10 14:07-14:52,
lab PC RTX 2000 Ada (**GPU shared** with OSNet training and other jobs: no speed numbers here). Raw: `/home/jawad/hg-data/logs/video_actions_stage_a_20261110_145326.json`.
Whole frame at 224x224, 2 s windows (16 frames at 8 fps), Kinetics-400 weights, frozen; a logistic-regression head per fold.
Fight = Surveillance Camera Fight, the GRU's 5 stratified folds by clip (clip = mean window probability >= 0.5).
Fall = CAUCAFall, the fall GRU's 5 folds by actor (2 consecutive windows >= 0.5 within [onset - 1 s, onset + 3 s]).
False alarms = a head trained on all dev clips, run over MEVA dev_seen (1.33 h of normal CCTV, 2018-03-07).

| Model | Fight zero-shot AUC (Kinetics fight classes) | Fight CV P / R / F1 | Fight alarms/h, MEVA dev | Fall CV found | Fall CV daily-activity false | Fall alarms/h, MEVA dev |
|---|---|---|---|---|---|---|
| Shipped fight GRU + hard negatives (skeletons, 2026-11-01) | - | 0.694 / 0.680 / 0.687 | (review-only; see budget) | - | - | - |
| Shipped fall rule OR GRU (2026-11-08) | - | - | - | 32/50 | 0/50 | 0 (instant alerts, dev) |
| VideoMAE-base | 0.784 | 0.906 / 0.773 / **0.835** | **0** | 49/50 | 11/50 | 90.7 |
| TimeSformer-base | 0.616 | 0.796 / 0.753 / 0.774 | 1.5 | 42/50 | 24/50 | 54.7 |
| MViT-v2-S | 0.716 | 0.871 / 0.807 / 0.837 | 1.5 | 47/50 | 13/50 | 53.2 |

Reading:
- **Fight:** every frozen video model beats the skeleton GRU on the same folds (F1 0.77-0.84 vs 0.69). Caveat: several
  Surveillance Camera Fight clips are cut from the same YouTube videos, so a fold can contain near-twins of training clips;
  this flatters every model here equally (the GRU too), but the absolute F1 is optimistic.
- **Fall:** the video models find more falls (up to 49/50 vs 32/50) but flag 11-24 of 50 daily activities and fire
  50-90 times an hour on outdoor CCTV. Trained only on indoor rooms, a whole-frame model has no idea what normal outdoor
  footage looks like. Not usable as is; Stage B adds normal MEVA windows as negatives (pre-registered 14:30).
- VideoMAE goes to Stage B (fight F1 equal to MViT within noise, with 0 instead of 1.5 alarms/h).

## Accuracy batch: strongest InsightFace pack vs buffalo_l on LFW (2026-11-10)

`uv run --no-sync python scripts/eval_face_lfw.py --packs buffalo_l antelopev2 --degrade` (2026-11-10 14:02-14:35) and
`--packs antelopev2 --degrade` (14:37-15:07, after fixing the degradation threshold, see below). Lab PC, **GPU shared**
with training jobs (times are upper bounds). Raw: `~/hg-data/logs/eval_face_lfw_20261110_143538.json`, `..._150740.json`.
antelopev2 = SCRFD-10G + ArcFace **R100 trained on Glint360K** (InsightFace's largest public pack); buffalo_l = SCRFD-10G +
ArcFace R50 (WebFace600K), the current one. Degraded = one image of each official pair shrunk / blurred; each pack scored
at ITS OWN threshold for FAR 1e-5 on clean LFW (buffalo_l 0.33, antelopev2 0.41).

| Pack | LFW 10-fold acc. | TAR @ FAR 1e-5 (all 87M impostor pairs) | TAR, face 24 px | 16 px | 12 px | blur σ 3 | blur σ 4 | detect / embed ms p50 (shared GPU) |
|---|---|---|---|---|---|---|---|---|
| buffalo_l | 99.65 % ± 0.26 | 0.99868 | 0.982 | **0.932** | **0.700** | **0.962** | **0.876** | 9.1 / 4.0 |
| antelopev2 | 99.63 % ± 0.26 | 0.99863 | 0.969 | 0.783 | 0.308 | 0.912 | 0.648 | 20.9 / 17.6 |

Reading: on clean photos the two are the same (LFW is saturated). On small or blurred faces, which is what a door camera
sees, the larger model is clearly WORSE at the same false-accept rate (16 px: 78 % vs 93 % of genuine pairs accepted) and 2-4x
slower. **buffalo_l stays, also in the accuracy profile.** The first degradation run had used buffalo_l's 0.33 for both packs
(antelopev2's FAR there is 3e-5, so the comparison was unfair); the table uses the corrected run.

## Accuracy batch: OSNet-AIN fine-tuned on Market-1501, before vs after (2026-11-10)

Training: `training/train_osnet.py --name osnet_ain_market --epochs 80` (queue job, 14:00-16:15, lab PC, **GPU shared**,
2.3 h). Start: the public MSMT17 osnet_ain_x1_0. Pre-registered val = 10 % of Market TRAIN identities (hash), held out of
training. Tests run once: `scripts/eval_reid_market.py --weights osnet_ain_market.pth` and
`HG_REID_WEIGHTS=osnet_ain_market.pth scripts/eval_handover_mevid.py embed / score` (identity thresholds unchanged).
Raw: `~/hg-data/runs/reid/osnet_ain_market/history.json`, `~/hg-data/logs/handover_mevid_20261110_180236.json`.

| Weights | Market val R1 / mAP (selection) | Market test R1 / mAP | MEVID H: family correct / wrong | MEVID H: strangers named | MEVID A: correct / wrong | MEVID A: absent named |
|---|---|---|---|---|---|---|
| public, MSMT17 (shipped) | 0.864 / 0.711 | 70.0 / 43.3 (cross-domain) | 16 % / 0.1 % | 0.6 % | 14 % / 4.2 % | 1.0 % |
| fine-tuned on Market (epoch 75) | **0.980 / 0.946** | **90.9 / 77.4 (now in-domain)** | 21.7 % / **1.2 %** | **4.4 %** | 15.7 % / **10.6 %** | **8.3 %** |

Reading: the Market numbers jump because the test is now the same domain as training (same 6 cameras, same campus), so
they say little about a home. MEVID (other cameras, other people) is the real test: the fine-tuned model names a few more
family tracks correctly, but WRONG names rise 12x for the household and 7x for strangers. Its similarity scores sit
higher overall, so the identity thresholds chosen for the MSMT17 weights become too loose. **Pre-registered rule (wrong-name
rate must not rise): NOT shipped; the public MSMT17 weights stay.** Re-tuning the thresholds and re-checking MEVID would
be a second look at the test split, so it is not done here.

## Accuracy batch: larger pose model (2026-11-10)

COCO val2017 keypoints (2,346 images, 6,352 people; `training/prepare_coco_pose_val.py`), `uv run python scripts/benchmark_pose.py`,
2026-11-10 13:43, lab PC RTX 2000 Ada, GPU otherwise idle, batch 1 FP16 at 640 on the synthetic COCO video. Raw: `/home/jawad/hg-data/logs/benchmark_pose_20261110_134340.json`.

| Pose model | OKS mAP50-95 | OKS mAP50 | person box mAP50-95 | ms p50 / p95 | process VRAM MB |
|---|---|---|---|---|---|
| yolo26s-pose (shipped) | 0.627 | 0.861 | 0.717 | 5.1 / 5.1 | 238 |
| yolo26m-pose | 0.685 | 0.891 | 0.751 | 5.8 / 5.8 | 268 |
| yolo26l-pose | 0.700 | 0.900 | 0.761 | 7.1 / 7.1 | 298 |
| yolo26x-pose | **0.714** | **0.910** | 0.774 | 11.0 / 11.2 | 464 |

Pose-driven rules with yolo26x-pose instead of s-pose (model set `pose_x`: detector unchanged m@640, so only the pose
model differs; same frozen rules, fight GRU and fall GRU, which were trained on s-pose skeletons). 2026-11-10 16:4x-16:58,
GPU shared (accuracy only). Commands: `HG_EVAL_MODELS=pose_x scripts/meva_cache.py dev_seen dev_labelled`,
`HG_EVAL_MODELS=pose_x scripts/recall_suite.py real`, `... scripts/meva_rules_eval.py dev_seen dev_labelled`; the baseline
rows are the same commands without the variable, re-run the same day from the frozen caches.

| Check (split) | s-pose (baseline) | x-pose |
|---|---|---|
| CAUCAFall falls, alert (dev) | 7/50 | 8/50 |
| CAUCAFall daily activities, false (dev) | 0/50 | 0/50 |
| CAUCAFall kneel: crouch state / alert (dev) | 7/10 / 0/10 | 5/10 / 1/10 |
| GMDCSA-24 falls, alert (test, ALREADY SEEN) | 27/76 | 30/76 |
| GMDCSA-24 daily activities, false (test, already seen) | 0/81 | 0/81 |
| MEVA dev_seen 1.33 h: instant / fight review per hour | 0 / 4.5 | 0 / 6.7 |
| MEVA dev_labelled 1.50 h: instant / fight review per hour | 0 / 19.3 | 0 / 26.7 |

Reading: better keypoints (+0.087 OKS) give at most a fall or two more and no new instant alerts, but the fight GRU, trained
on s-pose skeletons, raises ~40 % more review items with x-pose: its inputs changed under it. The rules are limited by their
logic (falls along the view axis, short clips) more than by keypoint quality. Decision after the video fight model
(Stage B): if fight moves to video, x-pose has no fight cost left.

## Accuracy batch: video action models, Stage B (full fine-tune) on dev, then ONE test run (2026-11-10/11)

Protocol pre-registered (`configs/eval/accuracy_splits.yaml`, amendments 14:20 and 14:30) before these ran.
`uv run --no-sync python training/video_finetune.py run --task {fight,fall} --backbone videomae [--hmdb]`, then
`... test --run <winner>`. Lab PC RTX 2000 Ada, **GPU shared** with the detector training (training hours below are
upper bounds; no speed numbers). VideoMAE-base (Kinetics-400), whole frame 224x224, 2 s windows; every training adds
MEVA dev_labelled windows (every 4 s) as negatives, so the MEVA dev_seen rate is OPTIMISTIC (same day, some same cameras).
Raw: `~/hg-data/runs/video/video_*_videomae*.json`.

Dev (selection):

| Model | Fight CV P / R / F1 | Fight alarms/h MEVA dev | Fall CV found | Fall CV daily activities flagged | Fall alarms/h MEVA dev | Train time (5 folds + final) |
|---|---|---|---|---|---|---|
| Shipped: fight GRU + hard negatives / fall rule OR GRU | 0.694 / 0.680 / 0.687 | 4.5 review/h | 32/50 | 0/50 | 0 | - |
| Stage A best (VideoMAE frozen + linear head) | 0.906 / 0.773 / 0.835 | 0 | 49/50 | 11/50 | 90.7 | minutes |
| VideoMAE fine-tuned | 0.789 / 0.900 / 0.841 | 0.75 | 48/50 | 8/50 | 2.25 | 1.7 h / 2.8 h |
| **VideoMAE fine-tuned + HMDB-51** | 0.794 / 0.900 / **0.844** | **0** | **48/50** | 4/50 | **0** | 3.4 h / 4.6 h |

By the pre-registered rule (higher F1 / recall on dev at the same or fewer MEVA dev alarms/h) the "+ HMDB-51" models win
both actions. ONE test run each, 2026-11-11 06:43-07:19 (every split below was already used in earlier batches:
comparison only):

| Test set | Shipped | VideoMAE + HMDB-51 |
|---|---|---|
| Fight, MEVA test_unseen + test_seen_cameras (2.67 h, no real fights) | 14.2 review items/h (2026-11-06 budget) | **0.75 alarms/h** (2 alarms, both on the G339 pan-tilt camera) |
| Fall, GMDCSA-24 falls (76) | 28/76 (rule OR GRU, 2026-11-08) | **74/76** |
| Fall, GMDCSA-24 daily activities (81) | 0/81 | **9/81 flagged** |
| Fall, MEVA test_unseen + test_seen_cameras (2.67 h) | 0 instant/h | 0/h |

Reading:
- **Fight:** the video model cuts false fight reviews on unseen normal CCTV by ~95 % (14.2 -> 0.75 per hour). Recall
  on real CCTV fights is still unmeasured (no public licence-clear CCTV fight set with access: RWF-2000 / UBI-Fights are
  in docs/data_requests.md); the CV numbers come from short YouTube clips.
- **Fall:** recall on held-out real falls goes from 37 % to 97 %, and outdoor CCTV stays quiet, but 11 % of daily indoor
  activities (lying down, sitting) now raise a HIGH alert, where the rule raised none. The pre-registered rule did not
  weigh that; it is the price of this model and is listed in docs/limitations.md.
- HMDB-51 helped mainly as varied NEGATIVES (walking, sitting, turning ...): daily activities flagged 8/50 -> 4/50 on dev.

## Accuracy batch: video action models per split, incl. the fresh days (run 2026-11-11, written up 2026-11-14)

`uv run --no-sync python training/video_finetune.py test --run <model> [--splits fresh]` (queue jobs `vft_*_test`,
`vft_*_test_fresh`), lab PC RTX 2000 Ada, **GPU shared** with the detector training (no speed numbers). Each split was
run ONCE; every one of them had been used in an earlier batch, so this is a comparison, not a clean test. Raw:
`~/hg-data/runs/video/video_{fight,fall}_videomae_hmdb.json` (key `test`). An "alarm" here is the MODEL firing on the
whole frame (two windows in a row >= 0.5), before the pipeline's own conditions (a person in view, the rule's 2 s
debounce, zones). All MEVA footage is normal daytime campus life: every alarm is a false one unless stated.

| Split (hours) | Fight model alarms | per h | Fall model alarms | per h | Light profile, same split |
|---|---|---|---|---|---|
| MEVA test_unseen (1.5 h, cameras not in dev) | 2 (both G339 pan-tilt camera) | 1.33 | 0 | 0 | fight GRU 14.2 review/h and fall 0/h over both test splits |
| MEVA test_seen_cameras (1.17 h) | 0 | 0 | 0 | 0 | (same row) |
| MEVA fresh (5.0 h, 15 cameras, 4 days) | 2 (both G329 stairwell) | 0.40 | 2 (both G339 pan-tilt camera) | 0.40 | fight GRU 0.4 review/h (2, both false); fall rule 0 |
| GMDCSA-24 falls (76 clips) | - | - | 74/76 found | - | 28/76 |
| GMDCSA-24 daily activities (81 clips) | - | - | 9/81 flagged | - | 0/81 |

The four fresh-day alarms, checked by eye on 2026-11-14 (4 frames, one per second, ending at the alarm time):

| Model | Clip, time | What is in the picture | Verdict |
|---|---|---|---|
| fight | 2018-03-11 14:15 G329, 288 s | several people walking through a narrow stairwell; the video itself is corrupted (blocky smears over the people) for ~2 s | false |
| fight | 2018-03-12 10:40 G329, 215 s | five people walking down the same stairwell corridor, close together | false |
| fall | 2018-03-11 14:15 G339, 264 s | the pan-tilt camera swings from a road to a car park; no person | false (camera move) |
| fall | 2018-03-12 10:40 G339, 134 s | the pan-tilt camera swings from the car park to a building; no person | false (camera move) |

Would the two fall alarms have reached the phone? Probably not, but that is NOT measured end to end. The run-time code
(`vision/video_actions.py`) only reports a firing while a person is in view. Check, 2026-11-14,
CPU: the light detector (yolo26m@640, conf 0.35, every 3rd frame from 2 s before each alarm to the end of the 3 s hold)
found a person in **0 of 55** frames for both alarms. The accuracy profile's yolo26x@960 was not checked (it sees
smaller people); the end-to-end number comes from the queued MEVA budget with the accuracy models.

Reading:
- **Fight:** on the fresh days the video model gives the same 0.4 review items/h as the GRU (2 vs 2, all false), so its
  big win (14.2 -> 0.75/h) is on the busier first test split. Its false firings are crowds in a narrow corridor and
  a moving camera.
- **Fall:** 0 alarms in 2.67 h + 2 in 5 h on outdoor CCTV, both while the camera itself moved. Of the 6 false firings
  of both models on MEVA test + fresh, 4 are on the one pan-tilt camera: a whole-frame model reads camera motion as
  action. A fixed home camera does not do this; a pan-tilt one will. A "camera is moving" veto is the obvious fix and
  is NOT built (it would have to be judged on new footage, since these splits are now used up).

## Accuracy batch: tracking with the stock yolo26x@960 (2026-11-10)

`uv run --no-sync python scripts/eval_tracking.py --experiments bytetrack_yolo26x_960` (queue job), 2026-11-10 16:5x, lab
PC, **GPU shared** (the detector time is an upper bound). Raw: `/home/jawad/hg-data/logs/eval_tracking_20261110_165358.json`. Same TrackEval setup as Phase 3; the
baseline row is the 2026-11-03 run with the same tracker settings (ByteTrack + re-link by position).

| Detector | Group | HOTA | AssA | IDF1 | MOTA | ID switches | FP | FN | detector ms/frame |
|---|---|---|---|---|---|---|---|---|---|
| yolo26m@640 (light profiles) | static | 37.4 | 51.1 | 41.1 | 29.4 | 92 | - | - | 5.6 |
| **yolo26x@960 (stock)** | static | **42.5** | 50.4 | **48.6** | **37.0** | 180 | 4389 | 40435 | 64.6 (shared GPU) |
| yolo26m@640 | moving | 43.2 | 46.7 | 53.2 | 43.3 | 215 | - | - | 5.6 |
| **yolo26x@960 (stock)** | moving | **46.1** | 46.4 | **56.5** | **47.1** | 294 | 6729 | 14570 | 64.6 (shared GPU) |

Reading: as in Phase 3, a better detector moves tracking more than any tracker setting (static HOTA +5.1). ID switches
rise because many more small, crowded people are now tracked at all (FN falls); association quality (AssA) stays the
same. The fine-tuned detector replaces this row when its training ends (queued: `track_accuracy`).

## Accuracy batch: line counting and event replay with the stock yolo26x@960 (2026-11-14)

Lab PC (`worker1`, RTX 2000 Ada 16 GB), 2026-11-14 19:49-19:58, **GPU shared** (the day detector was training at 99 %
load), so no speed numbers are given: these are accuracy tests. Same code and day for both rows; only the model set
changes (`configs/eval/model_sets.yaml`): `baseline` = yolo26m@640, `accuracy_stock` = stock yolo26x@960 (+ x-pose,
unused by these rules). ByteTrack + re-link by position in both. Commands:
`HG_EVAL_MODELS={baseline,accuracy_stock} uv run --no-sync python scripts/eval_counting_mot17.py` and
`... scripts/eval_events_mot17.py --figure -`. Raw: `~/hg-data/logs/eval_counting_mot17_20261114_{195145,195416}.json`,
`eval_events_mot17_20261114_{195549,195820}.json`. Why now: this is the like-for-like baseline for the fine-tuned
detector (queued: `count_accuracy`, `events_accuracy`), and it is what the accuracy profile runs if the fine-tune is
rejected by its rule.

Line counting (3 lines, both directions; ground truth 40 crossings):

| Detector | Pipeline total | Crossings found | Missed | Extra | Counted that are correct |
|---|---|---|---|---|---|
| yolo26m@640 | 38 (-5 %) | 31/40 (78 %) | 9 | 7 | 31/38 (82 %) |
| **yolo26x@960 (stock)** | 39 (-3 %) | **33/40 (83 %)** | 7 | 6 | 33/39 (85 %) |

Event replay (zone entry, line crossing, loitering; expected events from MOT17's own tracks):

| Detector | Sequences | Expected | Pipeline | Correct | Missed | False | Recall | Precision |
|---|---|---|---|---|---|---|---|---|
| yolo26m@640 | 04 + 09 (zones tuned here) | 38 | 40 | 30 | 8 | 10 | 79 % | 75 % |
| **yolo26x@960 (stock)** | 04 + 09 | 38 | 42 | 33 | 5 | 9 | **87 %** | **79 %** |
| yolo26m@640 | **02 (held out)** | 22 | 31 | 19 | 3 | 12 | 86 % | 61 % |
| **yolo26x@960 (stock)** | **02 (held out)** | 22 | 30 | 18 | 4 | 12 | 82 % | 60 % |

Reading:
- The bigger detector helps a little where people are small and many (MOT17-04 `street_down` 7 -> 8 of 8 correct,
  MOT17-09 `walk_right` 6 -> 7 of 9), and counting gains 2 crossings of 40.
- On the held-out sequence it does **not** help: one event fewer found, the same 12 false ones (still mostly the same
  person entering the plaza zone again under a new track id), plus one false loitering event. So a detector that lifts
  tracking HOTA by 5 points (37.4 -> 42.5) moves the event numbers by one or two events: the events are limited by
  identity switches after occlusion, not by missed detections.
- Small numbers: every difference here is 1-3 events; none of it is statistically solid.
- The ground truth has 40 crossings where the 2026-11-01 table had 38: the walkway line and visibility rule changed
  with the 2026-11-03 fixes, so compare rows within this table only.

## Accuracy batch: day detector fine-tune, ship decision on val, then the test sets once (2026-11-15)

Lab PC (`worker1`, RTX 2000 Ada 16 GB). Training: `training/train_detector.py configs/train/day_x960.yaml` (yolo26x at
960, COCO train 80 classes + CrowdHuman + MOT20, pseudo-labels for non-person classes on the people-only sets),
2026-11-10 to 2026-11-15, **GPU shared**; epochs 1-2 at batch 4, epochs 3-4 at batch 2 (same nominal batch 64).
Budget capped on 2026-11-14 (owner's decision, docs/decisions.md): 8 epochs / 24 h / patience 3.

| Epoch | Val mAP50-95 (all val parts, 80 classes) | Hours | Batch |
|---|---|---|---|
| 1 | **0.5750** | 7.5 | 4 |
| 2 | 0.5691 | 8.1 | 4 |
| 3 | 0.5605 | 4.1 | 2 |
| 4 | 0.5706 | 4.1 | 2 |

Stopped after epoch 4 by the budget's patience (best is epoch 1). best.pt = epoch 1.

**Decision on VAL** (`training/decide_day.py`, 2026-11-15 01:47, both models at imgsz 960, raw
`~/hg-data/runs/train/day_x960/decision.json`). Pre-registered rule: ship the fine-tune if (a) COCO-part 4-class
mAP50-95 >= stock - 0.005 AND (b) person mAP50-95 on CrowdHuman + MOT20 >= stock + 0.02.

| Model | (a) COCO part of val, 4 classes | (b) CrowdHuman + MOT20 val, person |
|---|---|---|
| stock yolo26x@960 | 0.5519 | 0.4652 |
| fine-tuned (epoch 1) @960 | 0.5458 (**-0.0061**, limit -0.005: FAIL by 0.0011) | 0.5891 (**+0.1239**, needed +0.02: pass) |
| yolo26m@640 (light profiles, reference, scored 01:5x with `training/test_day.py`) | 0.5667 | 0.4065 |

**Result: the stock yolo26x@960 stays** (`weights/accuracy_day.pt` is byte-identical to `yolo26x.pt`). The fine-tune
is much better on crowded people and misses the "do not lose COCO" guard by 0.0011. The rule was written before
training to stop exactly this kind of after-the-fact bargaining, so it is applied as written.

**Test sets, scored ONCE after the decision and not acted on** (`uv run --no-sync python training/test_day.py`,
2026-11-15 01:52, **GPU shared**: accuracy only; raw `~/hg-data/runs/train/day_x960/test_report.json`; a second run
refuses):

| Model | COCO val2017, 4 classes (5,000 images) | CrowdHuman test half, person | MOT17 frames, person |
|---|---|---|---|
| yolo26m@640 (light profiles) | 0.5271 | 0.4432 | 0.3654 |
| stock yolo26x@960 (ships in the accuracy profile) | **0.5325** | 0.5132 | 0.4103 |
| fine-tuned yolo26x@960 (NOT shipped) | 0.5295 (-0.0030) | **0.6095** (+0.096) | **0.4730** (+0.063) |

mAP50-95; recall at conf 0.001: MOT17 0.616 -> 0.691, CrowdHuman 0.683 -> 0.773.

Reading:
- The fine-tune does what it was built for: clearly more of the small, crowded people that CCTV shows (+0.06 on
  MOT17, which it never trained on), for a loss on everyday COCO objects that is inside the rule's limit on test
  (-0.003) and just outside it on val (-0.006).
- It is not shipped. Two honest ways to change that, both the owner's call and both to be recorded as such: (1) ship
  it as a stated exception to the pre-registered rule, now that the test has been seen (weakest); (2) pre-register a
  new attempt with a new rule and train again (cleanest; e.g. a lower learning rate to protect COCO).
- yolo26m@640 beats both x@960 models on the COCO part of val (0.567): COCO photos are small, and 960 hurts them
  (same effect as in the stock sweep). On people in crowds it is far behind (0.407 vs 0.465 / 0.589).
- Not measured: whether the fine-tune changes events. The stock x@960 already did not improve them on the held-out
  sequence (previous section), which was one reason for capping the budget.

**Tracking, counting and events with the detector that ships** (`queue_side` jobs `track_accuracy`,
`count_accuracy`, `events_accuracy`, 2026-11-15 01:48-02:06, **GPU shared**): since the shipped detector IS the stock
yolo26x@960, these reproduce the earlier stock rows exactly: MOT17 static HOTA 42.5 / moving 46.1 (IDF1 48.6 / 56.5),
line crossings 33/40 found (39 counted), events 33/38 correct on the tuned sequences and 18/22 on held-out MOT17-02
with 12 false. Raw: `~/hg-data/logs/eval_tracking_20261115_015513.json`, `eval_counting_mot17_20261115_020039.json`,
`eval_events_mot17_20261115_020622.json`.

## Camera-motion veto: dev choice, then one run on the already-seen sets (2026-11-15)

Lab PC (`worker1`), CPU only for the scans (12 worker processes, **CPU shared** with two trainings' data loaders, so no
speed numbers except the one marked). Method and thresholds: `src/homeguard/vision/camera_motion.py` (speed >= 0.15
picture-diagonals/s, response >= 0.10, support >= 0.5 of a 4x3 grid, 2 samples in a row, hold 3 s).
`uv run --no-sync python scripts/camera_motion_scan.py --list <clips> --out <json>` samples every clip 10 times a second,
like the pipeline. Raw: `~/hg-data/logs/camera_motion_scan_20261115/*.json`.

**Simulated pan (dev frames, known speed):** a 1280x720 window slid over real 1920x1080 MEVA dev frames from 4 cameras.
Measured speed equals the true speed from 0.07 to 2.2 diagonals/s (e.g. true 0.27 -> 0.27, true 1.09 -> 1.09).

**Dev (thresholds chosen here, nothing else looked at):**

| Footage | Clips | Length | Clips with camera motion | Moving samples | Time under veto |
|---|---|---|---|---|---|
| MOT17 static cameras (02, 04, 09: busy streets) | 3 | 1.2 min | 0 | 0 | 0 s |
| MOT17 moving cameras (05, 10, 11, 13: handheld / on a vehicle) | 4 | 2.4 min | 4 | 100 | 33.9 s (24 %) |
| MEVA dev, fixed cameras | 34 | 2.83 h | 0 | 0 | 0 s |
| CAUCAFall falls | 50 | 7.9 min | 0 | 0 | 0 s |
| CAUCAFall daily activities | 50 | 8.5 min | 0 | 0 | 0 s |

A walking, handheld camera (MOT17-05/10/11) is mostly slower than 0.15 diagonals/s and is only partly flagged; the
vehicle camera (MOT17-13) is flagged for 79 of its samples. The veto is aimed at swings and knocks, not at slow drift.

**Already-seen sets, ONE run with the frozen settings (comparison only):**

| Footage | Clips | Length | Clips with camera motion | Moving samples | Time under veto |
|---|---|---|---|---|---|
| GMDCSA-24 falls | 79 | 8.9 min | 0 | 0 | 0 s |
| GMDCSA-24 daily activities | 81 | 12.4 min | 0 | 0 | 0 s |
| Surveillance Camera Fight, fight clips (~2 s each) | 150 | 5.4 min | 3 | 6 | 1.9 s (0.6 %) |
| Surveillance Camera Fight, no-fight clips | 150 | 4.9 min | 1 | 2 | 0.5 s (0.2 %) |
| MEVA test + fresh, 14 fixed cameras | 85 | 7.08 h | 0 | 0 | 0 s |
| MEVA test + fresh, pan-tilt camera G339 | 7 | 0.58 h | 6 | 337 | 339 s (16 %) |

- G339 is a patrol camera: it swings to a new view about every 16 s (17-18 moves per 5-minute clip). One of its 7
  clips shows no move at all.
- **Real events not lost, by construction:** on the 260 real fall / daily-activity clips and on every fixed camera
  the veto is never active, so every earlier result on them (falls 28/76 and 74/76, 0/81 and 9/81 flagged, the MEVA
  budgets) is unchanged. On the fight set, 3 of 150 fight clips have handheld camera motion: one (fi108) would be held
  back for its whole 1.9 s, two only in their last 0.2 s.
- **Caveat on GMDCSA-24:** the FIRST version of the measure (phase correlation alone) flagged 4 of its 79 fall clips,
  at the moment of the fall (a person close to the camera in a plain room). The grid "support" check was added
  because of that and its threshold set on dev; the 0 above is therefore a re-check on the set that exposed the
  problem, not a clean test. CAUCAFall (dev) never showed it.

**Live code path with the real video models** (`scripts/camera_motion_replay.py`, 2026-11-15 06:44-07:14, **GPU
shared**; the same `pipeline.guarded_actions` + `VideoActionDetector` + `CameraMotion` as the live system, 10 frames
a second, one made-up person always in view, so these are MODEL firings, not alerts). Raw:
`~/hg-data/logs/camera_motion_replay_20261115.json`.

| Clips | Fall model firings, veto off -> on | Fight model firings, veto off -> on | Time under veto |
|---|---|---|---|
| G339 pan-tilt, 7 clips (0.58 h) | **14 -> 0** | 2 -> 2 | 349.5 s (16.6 %), of which 33.7 s moving |
| G329 stairwell, the 2 clips with earlier fight alarms | 0 -> 0 | 1 -> 1 | 0 s |

Reading:
- The fall model's false firings on the moving camera are gone (14 -> 0). Every one of them started within the
  veto window of a camera move.
- The two fight firings on G339 are NOT camera motion: they come about 7 s after the camera stopped (256.8 s and
  137.8 s; last moves at 251.0 s and 131.3 s). The earlier write-up counted them as "camera movement" because they are
  on the pan-tilt camera; measured, the veto explains 2 of the 6 earlier false firings (the two falls), not 4.
- The live path fires MORE often on this camera than the 2026-11-11 test said (14 fall firings vs 2 in the same
  clips): that test scored windows cut on a fixed grid from a cache, the live code samples 8 frames a second from
  10. The earlier "0.4 fall alarms/h on the fresh days" therefore under-stated the live system on a moving camera.
- Cost: 4.2 ms per 1080p frame (p50; p95 6.3 ms) for the motion check, measured on this CPU while it was busy
  (load average 22), so an upper bound; it runs at most 10 times a second per camera.
- Not measured: a real fall or fight during a camera move (none exists in any of these sets); cameras that shake
  in wind; night footage.

## Accuracy profile on MEVA: rule replay with the accuracy models and the camera-motion veto (2026-11-15)

Lab PC (`worker1`, RTX 2000 Ada 16 GB), queue jobs 2026-11-15 02:06-11:09, **GPU shared** with the night detector
training (accuracy only, no speed numbers). `HG_EVAL_MODELS=accuracy` = stock yolo26x@960 + yolo26x-pose
(`configs/eval/model_sets.yaml`). Caches: `scripts/meva_cache.py` (veto off; the 7 pan-tilt clips rebuilt), seat maps:
`scripts/meva_seats.py`, camera-motion files: `scripts/meva_motion.py`, then
`uv run --no-sync python scripts/meva_rules_eval.py <splits>` with the frozen rules. Baseline rows (yolo26m@640 +
s-pose) re-run the same day from the existing caches with the same script. Raw: `~/hg-data/logs/`
`meva_rules_accuracy_20261115_110712.json` (dev), `..._110857.json` (test + fresh), `meva_rules_baseline_veto_20261115.json`,
and the two `*_noveto_20261115.json` runs.

What this replay covers: every rule that works from tracks and skeletons (zones, lines, bikes, climb, crouch, fall rule
+ GRU, vandalism, fight GRU). NOT covered: the camera-health rules (they need pictures; they added 3 + 3 real
"camera moved" alerts on the pan-tilt camera in the full-pipeline budgets) and the video fight / fall models (their
firings are in the sections above). So this is one part of the accuracy profile's budget, not the whole.
Every split here was used before: comparison only, nothing tuned.

| Split (hours) | Model set | Instant alerts | per h | Digest per h | Fight GRU review items per h |
|---|---|---|---|---|---|
| dev_seen + dev_labelled (2.83 h) | light (m@640, s-pose) | 0 | 0 | 45.9 | 12.4 |
| | **accuracy (x@960, x-pose)** | 1 (climbing, false) | 0.35 | 44.5 | 10.9 |
| test_unseen + test_seen_cameras (2.67 h) | light | 1 (bike ride-off, real) | 0.37 | 48.0 | 14.2 |
| | **accuracy** | 5 (4 bike ride-offs, all real; 1 vandalism, false) | 1.87 | 55.5 | 12.4 |
| fresh (5.0 h) | light (full pipeline 2026-11-08, for reference) | 0 from these rules | 0 | 12.0 | 0.4 |
| | **accuracy** | 0 | 0 | 12.6 | 0.6 |

**Every instant alert of the accuracy set, checked by eye on 2026-11-15** (frames with the cached boxes drawn, plus
close-up crops of the bikes):

| Split | Clip, time | Rule | What happens | Verdict |
|---|---|---|---|---|
| dev | 2018-03-07 17:00 G508, 193 s | climbing | a bus-station corridor; a standing person lifts both arms to their head | **false** |
| test | 2018-03-15 14:55 G638, 198 s | bike_moved | a person goes to a bicycle parked at a planter and moves it | real |
| test | 2018-03-15 15:15 G638, 284 s | bike_moved | a person standing with a bicycle at a bin gets on and rides across the square | real |
| test | 2018-03-15 15:00 G341, 132 s | bike_moved | a person at a bicycle parked beside the transit building gets on and rides off | real |
| test | 2018-03-15 15:00 G436, 182 s | bike_moved | a person takes a standing bicycle at a bus stop and rides off | real |
| test | 2018-03-15 15:00 G340, 90 s | vandalism | a car drives into view; the DRIVER is detected through the windscreen, on a "vehicle" | **false** |

Reading:
- **Bike ride-offs found on real footage: 1 -> 4** with the bigger detector at 960 (small bikes 40-100 px wide that
  yolo26m@640 did not hold as tracks). MEVA is acted footage: these are people taking a bike, which is what the rule
  is for; whether a real owner or a thief, the system cannot know. The light profile's one alert (G638 15:15, 118 s)
  is a different moment that the accuracy set did not flag, so neither finds every one.
- **New false instant alerts with the accuracy models: 2 in 5.5 h of dev + test (0.36/h), 0 in 5 h of fresh:**
  a raised-arms "climb" and a driver inside a moving car read as someone at a vehicle. Both come from seeing MORE
  (smaller people, people through glass). Not fixed: these splits are used up; noted in docs/limitations.md.
- **Camera-motion veto at rule level: no change on these splits** (same counts with `--no-motion-veto` for both model
  sets). The skeleton rules did not fire on the pan-tilt camera's moves here; the veto's measured effect is on the
  video fall model (14 -> 0 firings on that camera, previous section).
- **SUPERSEDED on 2026-11-16 by one measured end-to-end run (section "Accuracy profile, end to end", further down).**
  Kept for the record, it was a SUM OF PARTS measured separately, not a run:
  ~~4 real bike ride-offs + 1 false vandalism from these rules; 0 from the video fall model (its only firings were
  on the moving camera, now vetoed; live path); 6 real "camera moved" alerts from the camera-health rules. False
  instant alerts: 1 in 7.67 h (0.13/h).~~ The measured run gives the same counts.
- ~~Not done: one end-to-end run of the full accuracy pipeline over these clips.~~ Done 2026-11-16, see below.

## Accuracy batch: night detector candidates, choice on val, then the test sets once (2026-11-15)

Lab PC (`worker1`, RTX 2000 Ada 16 GB), queue jobs 2026-11-15 02:16-19:49, **GPU shared** (accuracy only). Both
candidates start from the detector that shipped by day (the stock yolo26x) and train at 960, batch 2 (nominal 64):
`night_x960` = ExDark train (3,000 images, 12 classes) + NightOwls train (13,356 frames, people; other classes
pseudo-labelled) = 16,356 images; `mixed_x960` = the same plus an equal, fixed draw of day images = 32,712.
Splits, scores, router and ship rule: pre-registered in `configs/eval/accuracy_splits.yaml` (detector_night and the
14:00 / 14:45 amendments). `training/night_eval.py val`, then `... test` once. Raw: `~/hg-data/runs/train/night_choice.json`.

Training (val = each run's own early-stopping set, not the decision):

| Run | Epochs done | Best epoch | Its val mAP50-95 | Stopped by | Hours |
|---|---|---|---|---|---|
| night_x960 | 12 of 20 | 7 | 0.5367 | early stopping, patience 5 | 9.8 |
| mixed_x960 | 6 of 20 | 1 | 0.5473 | early stopping, patience 5 | 6.8 |

**Decision on VAL** (2026-11-15 19:20). Night score = mean of ExDark val (4 classes) and NightOwls val (person). Day
score = COCO part of the day val (4 classes). Rule: the candidate with the best night score whose day score is within
0.01 of the day model ships, if it beats the day model at night by at least 0.02.

| Candidate | ExDark val | NightOwls val | **Night score** | **Day score** | Day vs day model | Allowed (within 0.01)? |
|---|---|---|---|---|---|---|
| day (stock yolo26x@960) | 0.3932 | 0.3508 | 0.3720 | 0.5519 | - | - |
| night | 0.5605 | 0.4038 | **0.4821** (+0.110) | 0.3379 | -0.2140 | no |
| mixed | 0.4391 | 0.4046 | 0.4219 (+0.050) | 0.5373 | -0.0146 | no (limit -0.01) |
| routed (day model, or night model when the frame's mean grey < 89) | 0.5564 | 0.3931 | 0.4748 (+0.103) | 0.5185 | -0.0334 | no |

**Result: nothing new ships. The day model (stock yolo26x@960) stays the only detector, day and night.**
Router on val: threshold 89.0 (mean grey of a 64x36 thumbnail), balanced accuracy 0.867; it sends 17.9 % of the COCO
val images to the night model (dark photos), and that is what costs the routed candidate its day score.
The evaluator's own check passed (0.5519 vs Ultralytics' val 0.5519).

**Test sets, scored ONCE after the decision and not acted on** (19:49):

| Candidate | NightOwls test half (person; never seen before: the clean night test) | ExDark test (4 classes; already seen in attempts 1-3) | COCO val2017 (4 classes) |
|---|---|---|---|
| day (ships) | 0.4183 | 0.4195 | **0.5330** |
| night | **0.5319** (+0.114) | **0.5329** (+0.113) | 0.3156 (-0.217) |
| mixed | 0.5168 (+0.099) | 0.4252 (+0.006) | 0.5148 (-0.018) |
| routed | 0.5072 (+0.089) | 0.5275 (+0.108) | 0.4945 (-0.039) |

Router on the test images: day images kept with the day model 81.8 %, night images sent to the night model 93.0 %.

Reading:
- **Night detection can be improved a lot with public data** (+0.11 mAP on night footage never seen in training or
  selection), but every way tried here pays for it by day: the night-only model forgets day (-0.21), the router
  mistakes one in six day photos for night, and the mixed model loses 0.015-0.018.
- **The mixed model missed the rule by 0.0046** (-0.0146 against -0.01) with a night gain of +0.05 on val and +0.10
  on the clean NightOwls test. Like the day fine-tune, it is not shipped: the rule is applied as written.
- This is the fourth night attempt rejected by a "do not lose day accuracy" rule (2026-11-03 twice, 2026-11-08,
  now). What the four have in common: night gains are real, the day guard is what fails. The untried options are
  listed in docs/decisions.md.
- Not measured: night CCTV video. ExDark is photos; NightOwls is a car camera at night.

## Two false alerts fixed on evidence that is not the splits they appeared on (2026-11-15)

The two new false instant alerts of the accuracy models (a raised-arms "climb", MEVA dev; a driver seen through a
windscreen read as "vandalism", MEVA test) were NOT fixed by re-running those clips. New look-alike and event cases
were added to the recall suite first, shown to reproduce the errors with the old rules, then the rules were changed.
Lab PC, CPU only (rules on skeletons, no models). Commands: `uv run --no-sync python scripts/recall_suite.py synthetic`
/ `semi`; the before/after pair below ran the same 20 synthetic draws (seeds 1000-1019) and the same semi-synthetic
clips with the three rule files of commit e5be8f9 ("before") and with the new ones. Raw:
`~/hg-data/logs/recall_climb_vandal_{before,after}_20261115.json`.

Causes, from the numbers of the dev clip (accuracy cache, 2018-03-07 17:00 G508, track 2):
- **Climbing:** a passer-by hid the person's legs. The detector's box bottom jumped from y 694 to 585 in 0.2 s
  (+0.6 body heights) while the hip keypoints moved 14 px (0.05). The rule only looked at the box bottom.
- **Vandalism:** the rule asks for hands moving faster than 3 body heights a second on a vehicle. A driver's "body" is
  a small box in the window area that travels with the car.

Changes: (1) `climbing()` now also needs the HIPS to rise by more than 0.2 of the tallest box of the second, besides
the feet's 0.3 (`vision/actions.py`); (2) a person whose box is surrounded by a car / truck / bus box is left out of
every skeleton rule (`events/geometry.py inside_vehicle`: >= 90 % inside, top >= 10 % of the vehicle's height below
its top, bottom >= 15 % above its bottom; `RuleEngine.on_actions`).

| Evidence | Rule | Scenario | Kind | Before | After |
|---|---|---|---|---|---|
| synthetic | climbing | climb_gate | event | 17/20 | 17/20 |
| synthetic | climbing | walk_up_stairs | look-alike | 0/20 | 0/20 |
| synthetic | climbing | reach_up_shelf | look-alike | 0/20 | 0/20 |
| synthetic | climbing | jump_hands_up | look-alike | 0/20 | 0/20 |
| synthetic | climbing | **arms_up_legs_hidden** (new) | look-alike | **20/20** | **0/20** |
| synthetic | climbing | stand_up_and_stretch (new) | look-alike | 0/20 | 0/20 |
| synthetic | vandalism | hit_parked_car (new) | event | 20/20 | 20/20 |
| synthetic | vandalism | **driver_in_moving_car** (new) | look-alike | **20/20** | **0/20** |
| synthetic | vandalism | **passenger_waving_in_parked_car** (new) | look-alike | **20/20** | **0/20** |
| semi (real dev skeletons) | climbing | real_walker_climbs | event | 27/30 | 27/30 |
| semi | climbing | **real_person_arms_up_legs_hidden** (new) | look-alike | **28/28** | **0/28** |
| semi (real dev skeletons + real dev car tracks) | vandalism | real_person_hits_parked_car (new) | event | 23/30 | 23/30 |
| semi | vandalism | **real_person_in_moving_car** (new) | look-alike | **13/25** | **0/25** |
| semi | vandalism | **real_person_waving_in_parked_car** (new) | look-alike | **30/30** | **0/30** |
| semi | bike_moved, crouching_at_door, fall (6 scenarios) | | | unchanged | unchanged |

- **Recall on the existing climb evidence is not lost:** synthetic 17/20 and semi-synthetic 27/30, both as before.
  With the hip threshold at 0.3 (the same as the feet) one of the 30 real-skeleton climbs was lost (hip keypoints
  jitter more than a box edge); 0.2 loses none and still rejects all 28 look-alikes. That number was chosen on these
  dev-sourced clips. The dev clip's own value is 0.05.
- **Dev replay after the change** (`scripts/meva_rules_eval.py dev_seen dev_labelled`, 2.83 h): accuracy models
  instant alerts 1 -> 0 (the false climb is gone), light models 0 -> 0; digest and review counts identical.
- **"Inside a vehicle" on real dev footage:** of 548,081 person boxes in the dev caches (accuracy models), 47 (0.01 %)
  are surrounded by a car box, 4 tracks for half a second or more; looked at, those four are people standing behind
  or at a vehicle, not drivers. So the exclusion costs almost nothing on dev, and dev holds NO real driver example:
  the evidence that it catches drivers is synthetic and semi-synthetic only.
- **Not done on purpose:** the two fixes were not re-run on the MEVA test clip that showed the vandalism error
  (that split is used up). The clean final set (configs/eval/meva_final_split.yaml) will show whether they hold.
- `homeguard selftest --recall` now also plays the five new scenarios and the vandalism rule: PASS (27 rows).
- Known limits that remain: vandalism by someone standing on the far side of a tall van (only the head shows, inside
  the van's box) is now left out; a slow climb under 0.3 body heights a second is still missed (3 of 30, 3 of 20).

## Recall suite and selftest with the accuracy profile's models (2026-11-15)

Lab PC (`worker1`), 2026-11-15 22:16-23:04, **GPU shared** with a ReID training and the end-to-end MEVA run (accuracy
only). `uv run --no-sync python scripts/recall_suite.py all` for the light models and
`HG_EVAL_MODELS=accuracy ... all` for the accuracy profile's detector and pose model (stock yolo26x@960 +
yolo26x-pose), both with the rules of commit 92a945a (hips condition, inside-a-vehicle exclusion). Raw:
`~/hg-data/logs/recall_suite_20261115_221607.json` (light), `..._230207.json` (accuracy), and the two `semi` re-runs
`..._230341.json` / `..._230356.json` after a fix to one scenario's construction (below).
`uv run --no-sync homeguard selftest --recall`: PASS, 27 rows (rules only, so the same for every profile).

What this covers for the accuracy profile: the SKELETON rules (crouch, climb, vandalism, the fall rule) and the bike
rule. It does NOT cover the video fall and fight models, which replace the fall rule / fight GRU in that profile when
their weights exist: those are in "video action models" above (falls 48/50 dev, 74/76 test; 4/50 and 9/81 daily
activities flagged). The fall rows below are therefore the accuracy profile's FALLBACK, and what a new install gets.

| Evidence | Rule | Scenario | Kind | Light models | Accuracy models |
|---|---|---|---|---|---|
| synthetic (27 scenarios, 20 draws each) | all | | | events and look-alikes as in the selftest | identical (no model involved) |
| semi | climbing | real_walker_climbs | event | 27/30 | 25/30 |
| semi | climbing | real_person_arms_up_legs_hidden | look-alike | 0/28 | 0/28 |
| semi | vandalism | real_person_hits_parked_car | event | 23/30 | 25/30 |
| semi | vandalism | real_person_in_moving_car | look-alike | 0/25 | 0/25 |
| semi | vandalism | real_person_waving_in_parked_car | look-alike | 0/30 | 0/30 |
| semi | fall | real_walker_falls | event | 30/30 | 30/30 |
| semi | crouching_at_door | real_squat_retimed 6-12 s / 2-3 s | event / look-alike | 10/10, 0/10 | not built: the one labelled dev squat is tied to a light-model track id |
| semi | bike_moved | ridden off / lost while carried / hidden | event / event / look-alike | 6/6, 6/6, 0/6 | 9/9, 9/9, 0/9 |
| real | fall (rule only) | CAUCAFall falls (dev) | event | 7/50 | **13/50** |
| real | fall (rule only) | GMDCSA-24 falls (test, already seen) | event | 27/76 | **31/76** |
| real | fall (rule only) | CAUCAFall + GMDCSA-24 daily activities | look-alike | 0/131 | 0/131 |
| real | crouching_at_door | CAUCAFall Kneel (nobody stays low 5 s) | event | alert 0/10, state 7/10 | alert 1/10, state 6/10 |
| real | crouching_at_door | CAUCAFall Pick up object | event | alert 0/10, state 1/10 | alert 0/10, state 1/10 |
| real | crouching_at_door | CAUCAFall Hop, Sit down, Walk | look-alike | 0/30 alerts | 0/30 alerts |

Reading:
- The bigger models help the fall RULE a little on real falls (7 -> 13 of 50, 27 -> 31 of 76) with still 0 false
  alarms on 131 daily-activity clips. Far below the video fall model (48/50, 74/76), which has its own false alarms.
- Climbing with the accuracy models' skeletons: 25/30 (light 27/30). The hips condition is not the cause: the old
  feet-only rule also finds 25/30 on these skeletons. The misses are slow climbs at the rule's 0.3 body heights/s.
- **One scenario construction error found and fixed.** With the accuracy models' skeletons the new look-alike
  "arms up, legs hidden" first fired 1 of 28. Cause: one source track (a person in the G329 stairwell) starts with
  its OWN legs hidden; the scene is rebuilt by lining frames up at the bottom of the box, so that frame put the hips
  half a body lower than the next ones, and the built scene really contained hips that rose. The scenario now uses
  only source frames with visible ankles (as its name says: legs visible, then hidden): 0/28 for both model sets.
  It was a fault of the test case, not a person who climbed; it is reported here because a failing test was changed.
- Still no real video of climbing, of crouching at a lock for 5 s, or of vandalism: for those three, the evidence is
  synthetic and semi-synthetic for both profiles.

## Accuracy profile, end to end: ONE measured run of the whole pipeline (2026-11-16) — already-seen splits, comparison only

**Already-seen splits, comparison only.** MEVA test_unseen + test_seen_cameras (2018-03-15) and fresh (2018-03-09/11/
12/13): 92 five-minute clips, 7.668 h. Every one of these clips has been run and looked at before; nothing here is a
clean test. The clean one is reserved and untouched (`configs/eval/meva_final_split.yaml`).

`uv run --no-sync python scripts/eval_long_footage.py --profile accuracy_cuda --name accuracy_e2e_20261115 --split
test_unseen test_seen_cameras fresh` (queue job, 2026-11-15 18:41 to 2026-11-16 01:02, lab PC `worker1`, RTX 2000 Ada
16 GB, **GPU shared** with two trainings and two evaluations, so no speed claims; 6.24 h of processing for 7.67 h of
video). Report: `uv run --no-sync python scripts/budget_report.py ~/hg-data/logs/eval_long_footage_accuracy_e2e_20261115.json`.
Code: commit 5f05662, i.e. BEFORE the two rule fixes of 92a945a (hips condition, inside-a-vehicle exclusion).

What ran, as `homeguard run` loads it for this profile (recorded in the result file): detector `accuracy_day.pt` at
960 (byte-identical to the stock yolo26x), yolo26x-pose, the VideoMAE fall and fight models, ByteTrack with
re-linking, every rule including the camera-health rules, the camera-motion veto, the alert policy (instant / digest
/ review). A fresh pipeline per clip, 10 frames a second. Recognition off: everybody is a stranger.

| Route (events/policy.py) | Count | Per hour |
|---|---|---|
| all notifications if every event were sent | 223 | 29.1 |
| **instant (phone)** | **11** | **1.43** |
| daily digest (191 driveway by day, 20 loitering) | 211 | 27.5 |
| review list only (fight) | 1 | 0.13 |

| Split | Hours | Instant | Digest | Review |
|---|---|---|---|---|
| test_unseen (2018-03-15, cameras not in dev) | 1.50 | 5 | 124 | 0 |
| test_seen_cameras (2018-03-15) | 1.17 | 3 | 24 | 0 |
| fresh (4 days) | 5.00 | 3 | 63 | 1 |

**Every instant alert and the review item:**

| Rule | Count | What they are | Verdict |
|---|---|---|---|
| camera_moved | 6 | the pan-tilt camera G339, one per clip, 14-27 s into the clip (the same six clips whose alerts were checked by eye in the 2026-11-06 and 2026-11-08 budgets; the motion scan shows the camera swinging there) | real |
| bike_moved | 4 | G638 14:55 at 198 s, G638 15:15 at 284 s, G341 15:00 at 132 s, G436 15:00 at 182 s: the same four moments checked by eye on 2026-11-15 (a person takes a standing bicycle and moves or rides it) | real |
| vandalism | 1 | G340 15:00 at 90 s: a driver seen through the windscreen of a moving car | **false** |
| fall | 0 | no fall alert at all in 7.67 h, with the video fall model on | - |
| fight (review) | 1 | G329 2018-03-12 10:40 at 217 s: five people walking down the stairwell (checked by eye 2026-11-14) | false |

**The headline number: 1 false instant alert in 7.67 h = 0.13 per hour** (10 of the 11 instant alerts are real events:
6 camera moves, 4 bikes taken). It equals the earlier sum of parts, so the parts did add up. With so few events the
uncertainty is wide: 1 in 7.67 h is compatible with anything from about 0.003 to 0.73 per hour (95 %).

Compared with the light profile on the same footage (full-pipeline budgets of 2026-11-06 and 2026-11-08, before
their fixes were all in): instant 8 in 7.67 h (5 + 3), of which 1 false then (a hidden bike, since fixed) and 1 real
bike ride-off; fight review items 38 + 2. The accuracy profile: 11 instant, 1 false, 4 real ride-offs; 1 review item.

Not in this number, said plainly:
- The run is from before the two rule fixes. The one false alert is exactly the case the "inside a vehicle" fix is
  for, so 0 is EXPECTED now, but that is NOT measured: the fixes were deliberately not re-run on these used-up clips.
- Daytime only. No night footage exists in MEVA.
- The digest (27.5 events an hour, a person in a "driveway" zone on a busy campus) was not checked by eye.
- A fresh pipeline per clip: nothing here tests hours of continuous running.

## Compute and data used (accounting, 2026-11-16)

**GPU hours.** One GPU: RTX 2000 Ada, 16 GB, 70 W, in a shared lab PC. These are WALL-CLOCK hours of GPU jobs, taken
from the job queues' own logs (`~/hg-data/logs/run_queue*.log`, each job from its start line to the next line; the
two jobs cut by the 2026-11-11 shutdown are counted up to the shutdown at 09:04). Several jobs often ran at once
and another project used the same GPU part of the time, so this is not exclusive GPU time, and summing overlapping
jobs counts those hours twice. The final-test run is added in its own section.

| Training job (accuracy batch, 2026-11-10 to 16) | Hours | Result |
|---|---|---|
| day detector fine-tune `day_x960` (4 finished epochs = 23.7 h; the rest: a first start at the wrong batch size, the epoch lost to the shutdown, label scans) | 26.7 | not shipped |
| night detector `night_x960` (12 epochs) | 9.8 | not shipped |
| mixed day+night detector `mixed_x960` (6 epochs) | 6.8 | not shipped |
| video fall / fight models, Stage B (4 fine-tunes, 5 folds + final each) | 12.4 | the two "+ HMDB-51" models ship in the accuracy profile |
| video backbones, Stage A features (TimeSformer, MViT) | 0.6 | used to pick VideoMAE |
| OSNet-AIN on Market-1501 (80 epochs) | 2.3 | not shipped |
| OSNet-AIN + RandPerson (30 epochs, plus 0.65 h lost to the shutdown) | 7.4 | not shipped |
| **Training total** | **65.9** | |

| Evaluation and data-preparation jobs in the queues | Hours |
|---|---|
| MEVA caches with the accuracy models (126 clips) + rebuild of 7 | 8.7 |
| end-to-end accuracy run on MEVA test + fresh (92 clips) | 6.4 |
| pose-x MEVA dev cache and recall suite | 1.9 |
| pseudo-labelling for the day and night training sets | 1.4 |
| video model tests (MEVA test, fresh, GMDCSA-24) | 1.7 |
| MEVID ReID embedding and scoring | 1.1 |
| night choice on val + the one night test | 0.9 |
| everything else (tracking, counting, events, seats, rule replays, ship decision; partly CPU only) | 1.1 |
| **Evaluation / data total** | **23.2** |

**Queue jobs in all: 89.2 h** (65.9 training + 23.2 evaluation). Not in the queues, timed from their own logs: the
stock detector sweep 0.35 h, the camera-motion replay 0.5 h, the recall suite with the accuracy models 0.8 h; short
interactive checks are not counted. Before the accuracy batch: four night fine-tunes of yolo26m, 1.3 h together
(from their run folders' timestamps); the evaluations of phases 0-9 were not logged as GPU hours.
Share of training time that produced something that ships: 12.4 + 0.6 = 13.0 of 65.9 h (20 %). The other 80 % bought
the knowledge that those models should not ship.

**Datasets on disk** (`~/hg-data/datasets`, 152 GB; sizes from `du --apparent-size`, 2026-11-16). All public; licences
and what may be shown are in `docs/licenses.md`. Gated sets were not used (`docs/data_requests.md`).

| Dataset | Size | Used for | Licence in one word |
|---|---|---|---|
| MEVID (Kitware) | 28 GB | identity handover test | not stated; evaluation only |
| MEVA (Kitware / IARPA) | 25 GB (183 five-minute clips: dev 34, test 32, fresh 60, final 57) | false-alarm budgets, semi-synthetic sources, the final test | CC BY 4.0 |
| CrowdHuman | 21 GB | day detector training / val / test | non-commercial |
| COCO train2017 | 19 GB | day detector training (80 classes) and val | CC BY 4.0 annotations, Flickr images |
| NightOwls (17,064 frames read out of the 185 GB set) | 18 GB | night detector training / val / clean test | non-commercial |
| MOT20 | 9.5 GB | day detector training / val | CC BY-NC-SA 3.0 |
| HMDB-51 | 8.0 GB | extra windows for the video models | CC BY 4.0 |
| CAUCAFall | 7.9 GB | fall dev set | CC BY 4.0 |
| RandPerson (synthetic people) | 2.8 GB | extra ReID training | Apache-2.0 repo |
| ExDark | 2.6 GB | night training / val / (seen) test | non-commercial annotations |
| GMDCSA-24 | 2.1 GB | fall test | CC BY 4.0 |
| MEVA annotations | 1.8 GB | activity labels (dev only) | CC BY 4.0 |
| COCO val2017 | 1.8 GB | detector and pose benchmarks | CC BY 4.0 annotations, Flickr images |
| MOT17 | 0.85 GB | tracking, counting, event replay, robustness | CC BY-NC-SA 3.0 |
| COCO train subset (3,500 images) | 0.54 GB | night attempts 2 and 3 | as COCO |
| LFW | 0.18 GB | face verification | research use |
| Surveillance Camera Fight | 0.17 GB | fight models | MIT repo, YouTube clips |
| Market-1501 | 0.14 GB | ReID test and fine-tune | research use |

Caches built from them: 25 GB, of which 24 GB are the decoded video windows for the video models. Run folders
(checkpoints): 7.9 GB. Weights: 2.9 GB (manifest with checksums: `docs/weights_manifest.md`). Logs: 97 MB.

## THE CLEAN FINAL TEST: MEVA 2018-03-05 + 03-14, run once (2026-11-16) — this split is now USED

> **This split is now used.** `configs/eval/meva_final_split.yaml` was pre-registered on 2026-11-15 (commit c07a17e)
> from bucket file names only, downloaded on 2026-11-16 after the code freeze, run ONCE, and looked at for the hand
> check below. Every later number on these clips is "already seen, comparison only". Nothing was tuned afterwards.

- **Code:** frozen at commit **`4861033`** ("FREEZE for the clean final test"), recorded inside the result file
  (`"code": {"commit": "48610337c68054e9491d3ec9f2e14319c9ffc2e7", "uncommitted_code_changes": false}`). It holds the
  shipped accuracy profile with the step-C rule fixes (climbing needs the hips to rise; people inside a vehicle box are
  left out of skeleton rules) and the camera-motion veto.
- **Data:** 57 five-minute clips, 4.751 h: 56 from 2018-03-05 (09:55-14:10) and 1 from 2018-03-14, the 14 cameras
  that had zones drawn on 2026-11-03, four clips per camera. Never downloaded, run or seen before 2026-11-16.
- **Command:** `uv run --no-sync python scripts/eval_long_footage.py --profile accuracy_cuda --name final_test_20261116
  --splits-file configs/eval/meva_final_split.yaml --split final` (queue job `final_test_meva`, 2026-11-16 10:38-12:28,
  lab PC `worker1`, RTX 2000 Ada 16 GB; the GPU was idle at the start, nothing else of this project ran during it;
  1.77 h of processing for 4.75 h of video). Raw: `~/hg-data/logs/eval_long_footage_final_test_20261116.json`.
- **What ran** (from the result file): detector `accuracy_day.pt` at 960 (= the public yolo26x), yolo26x-pose, the
  VideoMAE fall and fight models, ByteTrack with re-linking, every MEVA rule including camera health, the camera-motion
  veto, the alert policy. Recognition off (everyone is a stranger). 10 frames a second, a fresh pipeline per clip.

| Route (events/policy.py) | Count | Per hour |
|---|---|---|
| all notifications if every event were sent | 33 | 6.95 |
| **instant (phone)** | **0** | **0.00** |
| **review list (fight)** | **0** | **0.00** |
| daily digest | 33 | 6.95 |

Per rule: `person_in_driveway_day` 28 (digest), `loitering_at_porch` 5 (digest); every other rule 0, including
fall, fight, climbing, crouching, vandalism, bike_moved and the camera-health rules.

**Every event checked by eye (2026-11-17)** on contact sheets with the zones drawn and a fresh detector pass
(`~/hg-data/tmp/final_test_sheets/`, one tile per event, plus 4-frame close-ups where unclear). The question asked for
each: was a real person in the drawn zone at that moment?

| Events | Camera, clip | What is in the picture | Verdict |
|---|---|---|---|
| 5 loitering (#0-#4) | G421 school lobby, 09:55 (4) and 13:20 (1) | a group standing by the doors inside the porch zone for minutes; one person by a chair in the zone | true: people in the zone |
| 15 driveway (#18-#32) + 1 (#17) | G328 school car park, 13:15 and 13:20 | people walking between the parked cars inside the zone; several people re-enter under new track ids, so some events are the same person again | true: people in the zone (many repeats) |
| 4 driveway (#10, #11, #12, #15) | G336 by a red car; G424 car park (2); G341 asphalt in front of the transit building | a person on the paved area inside the zone | true |
| 7 driveway (#5-#8, #13, #14; #9) | G339 car park 11:20 and 13:10 (6), G340 road (1) | real people, but tiny (10-25 px tall) and at the FAR edge of a large zone, on its boundary | borderline: real people, the zone edge decides |
| 1 driveway (#16) | G436 path through a lawn, 13:15 at 120 s | no person visible in the zone from 2 s before to 1 s after; part of the zone is hidden behind a big tree | **false** (or a person hidden by the tree: not resolvable from the video) |

So: **0 false instant alerts and 0 false review items in 4.75 h**; in the digest 25 clearly true, 7 borderline, 1
false (0.21 false digest items per hour).

Reading, without spin:
- **Quiet:** nothing reached the phone or the review list in 4.75 hours of unseen footage. The 95 % interval for a rate
  of 0 events in 4.75 h is 0 to 0.78 per hour, so "below one false phone alert an hour" is what this shows, not "zero".
- **But nothing happened that should have alerted:** MEVA is staged campus life. No fall, fight, climb, crouch at a
  door, vandalism or bike theft is known to be in these clips, so this test says nothing about RECALL. Nobody has
  listed the activities in these clips (the MEVA activity annotations were not opened for this day, on purpose), so a
  missed real event cannot be excluded either.
- **The veto and camera health were not exercised:** the pan-tilt camera G339 did not move on 2018-03-05 (0 moving
  samples in its 4 clips, max speed 0.02 picture-diagonals/s), so 0 "camera moved" alerts is correct and the
  camera-motion veto never switched on. The two rule fixes (hips, inside a vehicle) were not tested by anything in
  these clips either: no raised-arms or driver situation fired.
- **Digest noise:** 6.95 items an hour on busy campus views, half of them one car park (G328, 16 events in 10 minutes,
  many the same people after a track break). On a home driveway the rate depends on the traffic.
- Compared with the already-seen MEVA sets (end-to-end run, 2026-11-16, before the step-C fixes): 1.43 instant/h there
  (mostly real camera moves and bikes, 0.13 false/h), 0 here; digest 27.5/h there, 6.95/h here (quieter day, fewer
  busy views). The two sets differ in what happens in them, so this is not a before/after of the fixes.

## Night, reopened: a routed night model against its new pre-registered rule (2026-11-17) — does NOT ship

The owner overrode the 2026-11-15 night rule for a ROUTED setup (decisions.md) and a new rule was committed first
(`configs/eval/real_video_splits.yaml`, `night_routed`, commit 0b7a7b5). Day frames -> stock yolo26x@960 (unchanged);
night frames -> `runs/train/night_x960` best.pt (epoch 7). No new night data could be obtained (LLVIP needs a form
with personal details, TJU-DHD and BDD100K a sign-in: data_requests.md), so the night model is the one of 2026-11-15.
Router (`src/homeguard/runtime/night_router.py`): mean grey of a 64x36 thumbnail, night below 89, day above 94, a switch
only after 10 s on the other side, per camera / sequence in time order.
`uv run --no-sync python training/night_routed_eval.py`, 2026-11-17 12:08-12:29, lab PC, **GPU shared** (accuracy
only). Raw: `~/hg-data/runs/train/night_routed_eval.json`.

| Criterion (pre-registered) | Needed | Measured | Pass |
|---|---|---|---|
| a. NightOwls test half, person mAP50-95 (already seen) | routed >= day model + 0.05 | day model 0.418, night model 0.532, **routed 0.480 (+0.062)** | yes |
| b1. MEVA daytime CCTV, 183 clips, 55,010 camera-seconds (never used for the router) | >= 99.5 % routed to day | **78.4 %** (11,900 s to night) | **no** |
| b2. MOT17 detection frames (day video), person mAP50-95 | routed >= day model - 0.005 | day 0.407, **routed 0.378** (60 of 533 frames to night) | **no** |
| c. NightOwls test half, frames routed to night | >= 90 % | **86.9 %** | **no** |

**Result: routing does not ship. The accuracy profile keeps the day model day and night.**

Why it fails, per camera (share of daytime MEVA seconds the router sent to the night model):

| Camera | View | Routed to night by day |
|---|---|---|
| G326 | inside an entrance door (indoor) | 100 % |
| G505 | bus station, indoor | 88 % |
| G508 | bus station corridor, indoor | 79 % |
| G421 | school lobby, indoor | 33 % |
| G506 | bus station entrance, outdoor in shade | 18 % |
| G336, G329 | outdoor parking / stairwell | 9 %, 8 % |
| the 10 other cameras (outdoor) | | 0 % |

Reading:
- The night model itself is better at night (+0.114 alone, +0.062 routed), as on 2026-11-15.
- **Image brightness is the wrong signal for an indoor camera:** a dim corridor by day looks like a lit street at
  night. Outdoor cameras are routed correctly. A camera's own day/night switch (IR-cut filter state, or the clock and
  the sunset time) would separate them, but none of the public data carries it, so that router cannot be measured
  here and is not shipped.
- The night half of the router is also not good enough (13 % of night frames kept on the day model), mostly in lit
  street scenes of NightOwls.
- Not tuned afterwards: the threshold, dead band and hold time stay as registered.

## Climbing on REAL video for the first time: HMDB-51 "climb" (2026-11-17)

Pre-registered in `configs/eval/real_video_splits.yaml` (`climbing_hmdb51`, commit 0b7a7b5) before any run: HMDB-51
(CC BY 4.0) class "climb" (real people climbing rock, walls, ropes, roofs; sport and amateur footage, mostly hand-held
cameras) against five look-alike classes (climb_stairs, pullup, jump, handstand, stand), official split 1: train ids =
DEV (70 per class), test ids = TEST (30 per class). The two sets the owner named need an account (data_requests.md).
System: the shipped accuracy profile through `scripts/eval_video_set.py` (one camera per clip, camera-wide rules, 10
fps), lab PC, **GPU shared** (accuracy only). Raw: `~/hg-data/logs/eval_hmdb_climb_{dev,dev_noveto,test}.json`,
`~/hg-data/runs/climb_gru/{cv,test}.json`.

| Part | Setup | Real climbs found | Look-alikes with a climbing alert |
|---|---|---|---|
| DEV (code d7dad1c) | **rule as shipped** | **0 / 70** | 1 / 350 (a pull-up) |
| DEV, diagnostic | rule, camera-motion veto off | 0 / 70 | 1 / 350 (same clip) |
| DEV, 5-fold CV by video | rule OR skeleton GRU, threshold 0.6 (chosen on DEV) | 38 / 70 (0.54) | 8 / 350 (2.3 %) |
| TEST, once (code 61ac1d5) | **rule as shipped** | **0 / 30** | 0 / 150 |
| TEST, once | rule OR skeleton GRU (final model, threshold 0.6) | **18 / 30 (0.60)** | 5 / 150 (3.3 %) |

Other alerts on these clips (not climbing): TEST 1 false **fall** alert on a handstand clip and 1 fight review item on a
bouldering clip; DEV 1 false fall alert, 6 fight review items and 2 "camera moved" alerts on climbing clips (hand-held
cameras). Those are the real false-alarm cost of the shipped system on this kind of footage.

**The skeleton model** (`training/train_climb_gru.py`): the fall GRU's architecture and features (2 s of one person's
x-pose skeleton), trained on DEV only (285 positive, 530 negative windows), no MEVA data. Pre-registered ship rule:
CV recall up by >= 0.15 over the rule (0.54 vs 0: met), look-alike false alarms <= 1/350 + 0.02 (8/350: met, exactly
on the limit) AND **0 climbing alarms on MEVA dev: NOT met: it alarms in 23 of 34 normal MEVA dev clips (2.83 h)**.
**Not shipped.** A model trained only on sport climbing calls ordinary people on a campus "climbing".

A bug of mine, found and fixed before the test: the threshold choice compared a ROUNDED false-alarm rate (0.0229)
with the exact limit (0.022857), which wrongly excluded threshold 0.6 and picked 0.8 (recall 0.51, 7/350). Fixed to
compare counts (commit 61ac1d5), re-run; the decision is the same, because a lower threshold can only add MEVA alarms
(23 of 34 at 0.8 and at 0.6).

Reading:
- **The explainable climbing rule is inert on real climbing video: 0 of 100.** It was built on stick figures that
  climb a gate in profile; real climbers are seen from behind at close range, often cut by the frame, on a moving
  camera, and the rule's conditions (feet AND hips rising 0.3 body heights in one second with both hands above the
  head) almost never hold together. The veto is not the cause (same 0/70 with it off).
- A learned model does find real climbs (0.60 on unseen test clips), so the signal is in the skeletons, but trained
  on sport footage it is not specific enough for normal life. It needs negatives from normal CCTV and, above all, real
  climbs over walls or gates (Wall Security Dataset, data_requests.md row 2).
- HMDB-51 is not home CCTV: these numbers say the rule misses real climbing in general; they do not measure an
  intruder at night.

## UCF-Crime: real crimes and real normal CCTV, run once (2026-11-17)

Pre-registered in `configs/eval/real_video_splits.yaml` (`ucf_crime`, commit 0b7a7b5) before download. Copy: Hugging
Face `jinmang2/ucf_crime` (archives SHA-256-checked; the authors state no licence: **evaluation only**, nothing
redistributed). TEST = the official test videos of Burglary (13), Fighting (5), Robbery (5), Stealing (5), Vandalism
(5) with their frame-level windows, and all 150 Normal test videos; 7.19 h in all (1.19 h incident videos, 6.01 h
normal). System: the shipped accuracy profile via `scripts/eval_video_set.py ucf_crime --part test` (code ef8bff5:
the shipped pipeline of the final test), MEVA rule set camera-wide, no zones (zone rules inactive), 10 fps; lab PC,
**GPU shared**, 2026-11-17 12:16-18:27. Raw: `~/hg-data/logs/eval_ucf_crime_test.json`. **Every instant alert and
review item (246) was checked by eye** on contact sheets (`~/hg-data/tmp/ucf_sheets/`).

**Incidents.** "Pre-registered" = the rule mapped to the category before the run fired inside the annotated window
(start - 2 s, end + 5 s): Fighting -> fight; Robbery -> fight or vandalism; Burglary and Stealing -> bike_moved (the
only theft rule); Vandalism -> vandalism. "Any alert" (NOT pre-registered, reported as a second view) = any instant
alert or review item inside the window, whatever its rule.

| Category | Videos | Pre-registered rule in the window | Any alert in the window (which) | Checked by eye |
|---|---|---|---|---|
| Fighting | 5 | **5 / 5** (fight review) | 5 / 5 (fight 16, fall 4) | real fights; the falls are people knocked to the floor |
| Robbery | 5 | **3 / 5** (fight review) | 3 / 5 (fight 6) | real struggles at a shop door, by a car, at a counter |
| Burglary | 13 | **0 / 13** | 5 / 13 (fight 15, fall 1) | burglars kicking in a door, forcing a door with tools, moving through an office at night: the incident, under the wrong name |
| Stealing | 5 | **0 / 5** | 3 / 5 (fight 8) | men lifting a motorbike over a gate, people at a car at night: bike_moved did not fire (the bike is behind a gate) |
| Vandalism | 5 | **0 / 5** | 3 / 5 (fight 4) | a man smashing a shop fridge, people by cars at night; the vandalism rule never fired (it needs fast hands ON a vehicle) |

Outside the windows on incident videos: 2 "camera moved" and 1 "camera covered" alert are video edits (cuts, a title
card), 1 fight review is a poster frame, the rest are the same incident before or after its annotated window.

**Normal videos: 6.01 h, all 168 alerts checked by eye.**

| Alert | Count | Per hour | By eye |
|---|---|---|---|
| fall (instant; VideoMAE model in this profile) | 38 | 6.32 | **all false**: shop counters seen from above, an office from straight above, malls, streets of motorbikes, a fisheye shop camera, and one store camera mounted rotated 90 degrees (everyone looks lying down) |
| climbing (instant) | 4 | 0.67 | **all false**: the rotated store camera |
| camera_moved (instant) | 6 | 1.00 | 4 real view changes (cuts / moves in these edited videos), 1 no visible change, 1 people standing at the lens |
| bike_moved (instant) | 4 | 0.67 | ambiguous: people moving two-wheelers that may have been parked (no theft: Normal video; the rule cannot tell an owner) |
| fight (review list) | 116 | 19.3 | **all false**: shop queues, mall crowds, people walking side by side, staff at counters |
| **instant alerts, clearly false** | **44** | **7.3** | (38 fall + 4 climbing + 2 camera moved) |

Reading, plainly:
- **On real, varied CCTV the accuracy profile is NOT quiet.** 7.3 clearly false phone alerts and 19 false review items
  an hour, against 0 to 0.13 an hour on MEVA. MEVA is one campus with mostly mid-height outdoor cameras; UCF's normal
  videos are shops, offices, malls, buses, overhead and fisheye cameras, many indoors. The VideoMAE fall model alone
  gives 6.3 false falls an hour there; it was trained with CAUCAFall, HMDB-51 and MEVA windows, none of which look
  like a shop counter from above. **The MEVA false-alarm numbers do not transfer to cameras unlike MEVA's.**
- **Fights are caught (5/5 as review items), and so are robberies with a struggle (3/5)**, but the same fight model
  also flags 19 normal scenes an hour, so the review list is not usable as is on busy indoor cameras.
- **Burglary, stealing and vandalism: 0 by the rules meant for them.** The system has no burglary or robbery rule,
  its theft rule only knows a parked bike disappearing in plain view, and its vandalism rule needs fast hands on a
  vehicle. The fight model fires during half of these incidents, which says "something physical is happening", not
  what.
- Caveats: UCF videos are edited compilations (cuts, title cards, overlays), which cause some camera-health alerts a
  real camera would not; two "normal" videos appear twice under different names (936/937, 439/874), so their alerts
  count twice. Low resolution (320x240) and old cameras throughout.

## False-alarm budget re-run on an already-seen split, with everything decided so far (2026-11-17) — comparison only

The same 92 MEVA clips (test_unseen + test_seen_cameras + fresh, 7.668 h, **already seen**) as the end-to-end run of
2026-11-16, with the system that ships today: code e5fd63d (the shipped pipeline is byte-identical to the final-test
freeze 4861033: step-C rule fixes and camera-motion veto in; no night routing, no climbing model: neither passed its
rule). `uv run --no-sync python scripts/eval_long_footage.py --profile accuracy_cuda --name accuracy_e2e_20261117
--split test_unseen test_seen_cameras fresh`, 2026-11-17 13:3x-18:5x, lab PC, **GPU shared**. Raw:
`~/hg-data/logs/eval_long_footage_accuracy_e2e_20261117.json`.

| Run | Instant | False instant | Review (false) | Digest |
|---|---|---|---|---|
| 2026-11-16, before the step-C fixes | 11 (1.43/h): 6 camera moves, 4 bike ride-offs, 1 vandalism | 1 (the driver seen through a windscreen) | 1 (stairwell) | 211 (27.5/h) |
| **2026-11-17, as shipped** | **10 (1.30/h)**: the same 6 camera moves and 4 bike ride-offs | **0** | 1 (the same) | 211 (the same) |

Reading: the one change is the one the "inside a vehicle" fix was written for; nothing else moved (same alerts at
the same moments, camera-move times within 2 s). This was measured on clips that had shown the error, so it confirms
the fix does what it says; whether it holds on new footage was shown only by the clean final test (no such
situation occurred there) and by the synthetic / semi-synthetic cases. Compare with UCF-Crime above: on different
cameras the same system is far noisier.

## Street Scene (MERL): loitering and false alarms on a street seen from above (2026-11-17)

Pre-registered (`street_scene` in `configs/eval/real_video_splits.yaml`) with a dated amendment before any run: the
published ground truth has no anomaly types, so loitering RECALL cannot be selected and was dropped; only the 46
normal TRAIN sequences (1.04 h, 15 fps JPEG frames played at 7.5 fps) were run. Archive MD5 equal to Zenodo's.
Zone: `configs/eval/street_scene_zones.yaml` (near sidewalk to the entrance steps), drawn on Train001 frame 1 only and
committed (91ac5c5) before the run. System: the shipped accuracy profile, `scripts/eval_video_set.py street_scene
--part dev --zones configs/eval/street_scene_zones.yaml`, 2026-11-17 22:5x-23:24, lab PC, GPU otherwise idle at the
start. Raw: `~/hg-data/logs/eval_street_scene_dev.json`. All events checked by eye.

| Rule | Events in 1.04 h | Per hour | By eye |
|---|---|---|---|
| loitering_at_porch (digest) | **0** | 0 | nobody stayed 30 s in the sidewalk zone in this normal footage |
| fall (instant; VideoMAE model) | **33** | **31.7** | **all false**: pedestrians and cyclists seen from a steep angle above; in several frames no person is visible at all |
| every other rule | 0 | 0 | - |

Reading: loitering produced no false events here (one camera, 1 h, a sidewalk people pass along). The video fall
model is the problem again: a camera that looks down from a few floors up triggers it every two minutes. With the
UCF-Crime overhead and counter cameras, this makes the video fall model the main source of false phone alerts on
cameras that look down. It was never trained or tested on such views (CAUCAFall, GMDCSA-24 and MEVA are eye-level or
mid-height).


## Batch 2026-12, task 1: fall model with hard negatives (done 2026-12-09: not shipped)

Rule pre-registered before training: `configs/eval/batch_2026_12.yaml` (`fall_hardneg`, commit d08ddc6). Primary
metric = MODEL-level alarms: a window every 0.5 s, an alarm = two consecutive windows with fall probability >= 0.5
(gaps <= 0.55 s), counted on whole clips, no person gating and no cooldown. These are therefore higher than the
pipeline-level numbers of 2026-11-17 (7/h on UCF normal, 32/h on Street Scene), which include the pipeline's gating;
both models are measured with the same code (`training/video_score.py`), so the comparison is like for like.

**Before (shipped model `video_fall_videomae_hmdb`)**, lab PC (RTX 2000 Ada, GPU shared with the day detector),
`uv run --no-sync python training/video_score.py score --model fall_base --sets ucf_normal_test street_scene_train
meva_seen gmdcsa24` (2026-12-09 04:05-05:14), report 2026-12-09 08:25:

| Held-out set | Hours / clips | Fall alarms | Per hour |
|---|---|---|---|
| UCF-Crime official TEST normal videos | 6.00 h, 150 videos | 167 | **27.84** |
| Street Scene TRAIN sequences (camera looking down) | 1.04 h, 46 sequences | 100 | **96.59** |
| MEVA test_unseen + test_seen_cameras + fresh (already seen in earlier reports, never tuned on) | 7.66 h, 92 clips | 17 | **2.22** |

| Recall set | Result |
|---|---|
| GMDCSA-24 (all four subjects) | falls found **74/76**, daily activities flagged **9/81** |
| CAUCAFall 5-fold cross-validation (2026-11-11 run) | falls found **48/50**, daily activities flagged 4/50 |

**After, first part (candidate `video_fall_videomae_hmdb_hn`)**: training + CAUCAFall cross-validation finished
2026-12-09 21:42 (12.82 h wall clock, GPU shared with the day detector;
`uv run --no-sync python training/video_finetune.py run --task fall --backbone videomae --hmdb --hardneg`, state file
`<data>/runs/video/video_fall_videomae_hmdb_hn.json`):

| CAUCAFall 5-fold cross-validation by actor | Baseline (2026-11-11) | Candidate |
|---|---|---|
| Falls found | 48/50 | **43/50** |
| Daily activities flagged | 4/50 | **44/50** |
| MEVA dev (1.33 h) fall alarms | 0 | 0 |

Check e of the rule (falls found >= 46/50) already fails, so the candidate cannot ship, whatever the false-alarm sets
show. The candidate flags almost every CAUCAFall daily activity, walking included (per fold 3-5 of 5 hops, kneels,
walks flagged). Likely cause, not tested: the recipe's loss weight for positives is negatives / positives with no cap;
9,054 hard-negative windows from other cameras (counted 2026-12-09) raise it several-fold, and since all those negatives look unlike
CAUCAFall's room, the cheapest way to fit them is "CAUCAFall room + a person moving = fall". Task 2's pre-registered
recipe already caps its class weights at 10. No second attempt under this rule (that would be tuning on the
cross-validation numbers just seen).

**After, all sets** (`uv run --no-sync python training/video_score.py score --model fall_hn --sets ucf_normal_test
street_scene_train meva_seen gmdcsa24`, 2026-12-09 21:43-22:35, GPU shared with the day detector; then
`training/decide_fall_hn.py`, 22:35, `<data>/runs/video/decision_fall_hn.json`):

| Set | Before (shipped) | After (hard negatives) | Rule check |
|---|---|---|---|
| UCF-Crime TEST normal, fall alarms/h (6.00 h) | 27.84 | **3.00** (18 alarms) | a (<= half): pass |
| Street Scene TRAIN, fall alarms/h (1.04 h) | 96.59 | **0.00** | b (<= half): pass |
| MEVA seen, fall alarms/h (7.66 h) | 2.22 | **0.00** | c (<= +0.2): pass |
| GMDCSA-24 falls found / 76 | 74 | **0** | d (>= 71): FAIL |
| GMDCSA-24 daily activities flagged / 81 | 9 | 0 | d (<= 12): pass |
| CAUCAFall cross-validation falls found / 50 | 48 | 43 | e (>= 46): FAIL |

**Decision: NOT shipped** (pre-registered rule; checks d and e fail). The accuracy profiles keep
`video_fall_videomae_hmdb`.

What the numbers say: the false alarms did not fall because the model learned what a fall looks like, but because it
learned which CAMERA it is looking at. It fires on almost everything in CAUCAFall's room (43/50 falls but also 44/50
daily activities, walking included) and on almost nothing anywhere else, falls included (GMDCSA-24: 0/76, highest
fall probability on any of its 157 clips 0.55; median per-clip highest 0.08, against 0.83 for the shipped model). The
scores themselves are sane (UCF normal median per-clip highest 0.05, Street Scene 0.005). Most likely reason: all
9,054 hard negatives come from cameras with no falls at all, and the positives' loss weight (negatives / positives,
no cap) grew several-fold with them, so "is this CAUCAFall / HMDB footage?" became the cheapest feature. What would
test this (a new pre-registration, not run): hard negatives FROM the fall datasets' own cameras (more of their daily
activities), a capped positive weight, and a source-balanced sampler; task 2 already caps class weights at 10.

## Batch 2026-12, task 2: one large video model for fall / fight / climb (done 2026-12-10: fight and climb ship, fall does not)

Rule pre-registered before training: `configs/eval/batch_2026_12.yaml` (`actions_large`). Same model-level alarm
metric as task 1 (`training/video_score.py`).

**Fight baseline (shipped `video_fight_videomae_hmdb`)**, lab PC, GPU shared with the day detector,
`uv run --no-sync python training/video_score.py score --model fight_base --sets ucf_normal_test street_scene_train
meva_seen` (2026-12-09 22:35-23:37):

| Held-out set | Hours | Fight alarms | Per hour |
|---|---|---|---|
| UCF-Crime TEST normal videos | 6.00 | 218 | **36.35** |
| Street Scene TRAIN sequences | 1.04 | 0 | **0.00** |
| MEVA seen | 7.66 | 4 | **0.52** |

(Model level: no person gating, no "long and near a home zone" condition and no review-only policy, so these are far
above what the pipeline sends; the 2026-11-11 pipeline-level figure was 0.75 false reviews/h on MEVA.)

**Training** (`uv run --no-sync python training/train_actions_large.py train`, lab PC, alone on the GPU, 2026-12-10
03:16-08:20): VideoMAE-large (Kinetics-400), batch 4 accumulated to 16, ~1.0 h per epoch, 15,748 windows per epoch.
Stopped by the pre-registered patience (4) after epoch 5; the best val epoch, kept, is epoch 1:

| Epoch | Train loss | Val AP fall | Val AP fight | Val AP climb | Val mean (the stopping metric) |
|---|---|---|---|---|---|
| 1 | 0.515 | 0.844 | 0.543 | 1.000 | **0.796** |
| 2 | 0.146 | 0.811 | 0.507 | 1.000 | 0.773 |
| 3 | 0.072 | 0.858 | 0.510 | 1.000 | 0.789 |
| 4 | 0.057 | 0.808 | 0.445 | 1.000 | 0.751 |
| 5 | 0.051 | 0.732 | 0.534 | 1.000 | 0.755 |

Val windows: 7,512 (fall 31, fight 513, climb 31 positives). The climb AP of 1.0 rests on 31 windows; the model fits
the training set within two epochs (loss 0.52 -> 0.15) and val does not improve after epoch 1.

**Test, each set measured once for epoch 1** (`training/video_score.py score --model actions_large --sets gmdcsa24
ucf_fight_test hmdb_climb_test ucf_normal_test street_scene_train meva_seen`, 08:21-11:21, GPU shared with the day
detector; shipped fight model on `ucf_fight_test` 11:22; `training/decide_actions_large.py` 11:23,
`<data>/runs/actions_large/decision.json`). False alarms are model-level alarms/h of that class on the three normal
sets (14.7 h pooled):

| Class | Test | Shipped component | New model | Rule | Ships? |
|---|---|---|---|---|---|
| Fall | GMDCSA-24 Subjects 3-4: falls found / 35 | 34 | 31 | >= 33 | **no** |
| | daily activities flagged / 42 | 3 | 5 | (reported) | |
| | fall alarms/h pooled (UCF / Street / MEVA) | 19.32 (27.84 / 96.59 / 2.22) | 0.00 (0 / 0 / 0) | <= 0.8 x | |
| Fight | UCF-Crime TEST Fighting + Assault videos found / 8 | 8 | 7 | >= 7 | **yes** |
| | fight alarms/h pooled (UCF / Street / MEVA) | 15.11 (36.35 / 0.00 / 0.52) | **2.65** (6.34 / 0.00 / 0.13) | <= 0.8 x, no set +1/h | |
| Climb | HMDB-51 split-1 TEST climbs found / 30 | 0 (skeleton rule) | **28** | >= 15 | **yes** |
| | look-alikes flagged / 150 (stairs, pull-up, jump, handstand, stand) | 0 | 0 | <= 7 | |
| | climb alarms/h pooled | (rule, 2026-11-17: 4 false alerts on a rotated shop camera) | 0.00 (0 / 0 / 0) | <= 0.2, each set <= 0.5 | |

What ships (accuracy profiles, `configs/profiles.yaml`): fight and climb come from `video_actions_large.pt` (one
model run per window, both read from it); fall stays `video_fall_videomae_hmdb.pt`. Routing unchanged: fight goes to
the review list (policy since 2026-11-06), the climbing rule stays experimental (review list) until it has a
pipeline-level result on real CCTV climbs: HMDB-51 clips are films and home videos, not security cameras, and only 8
UCF fight videos decide the fight recall. Run-time check: the pipeline's detector class gives the same
probabilities as the scorer (6 windows of an HMDB climb clip, largest difference 0.00004).

## Follow-up 2026-12-19: fall becomes a review item except on eye-level cameras (owner's decision)

Pre-registered before the change (`configs/eval/batch_2026_12.yaml`, `fall_review_default`, commit 4bb1a7c; code
511bf69). The fall rule is `review: true, instant_views: [eye_level]`; no evaluation camera is marked eye_level.
Same models, sets, commands and scoring as the 2026-12-14 b202612 runs, with `--tag fall_review` (queue_actions, lab
PC, GPU not shared): Street Scene 00:39-01:14 (code 511bf69), UCF-Crime 01:14-05:14 (code 43417a3). Raw:
`~/hg-data/logs/eval_*_fall_review.json`. "Before" = the b202612 runs, every alert of which was checked by eye on
2026-12-14. Clip by clip, the two runs give **the same alerts at the same moments**: every fall is there at the same
second, now as a review item, and the only other differences are four camera-health alerts 0.4-2 s apart (timing,
as between any two runs). So no instant alert is new and none needed a new eye check.

| Set | Clearly false phone alerts, before -> after | Review items (dashboard) before -> after |
|---|---|---|
| Street Scene dev, 1.04 h (camera looking down at a street) | **40 (38.5 / h) -> 0 (0 / h)**: all 40 were falls | 0 -> 40 falls |
| UCF-Crime TEST normal, 6.01 h (shop, office, street CCTV) | **40 (6.7 / h) -> 5 (0.83 / h)**: 35 falls left; 4 camera_moved with no visible change + 1 person at the lens stay | 13 fight -> 13 fight + 35 falls |
| UCF-Crime normal, other phone alerts (not counted as clearly false) | 2 real cuts (camera_moved) + 6 ambiguous bike_moved, unchanged | |
| MEVA budget, 7.67 h (test_unseen + test_seen_cameras + fresh; outdoor campus, mid-height) | **0 -> 0**: the fall model never fired in either run; the 10 instant alerts are identical (6 camera_moved on the pan-tilt G339, 4 bike_moved), all real by the earlier eye checks | 0 -> 0 |

What it costs, on the same runs (UCF-Crime TEST incident videos, checked by eye today on frames at the alert):
- 3 real "person down" moments in fights (Fighting018 at 18.3 s; Fighting033 at 24.4 s and 33.3 s: people knocked to
  the floor) were phone alerts and are now review items. Both videos still have their fight review items; fight
  recall (5 / 5) and robbery (2 / 5) are unchanged.
- One fall alert on Burglary005 (163.8 s) was not a fall: a man kicking at a building's window / door. As a phone alert
  it happened to point at a break-in under the wrong name; it is now a review item.
- On a camera marked eye_level nothing changes: falls there are phone alerts as before (unit-tested; no eye-level
  CCTV set was run, since none of the evaluation cameras was set up by an owner).

MEVA budget (queue_actions, lab PC, GPU not shared; speeds not claimed): after = `--name fall_review_after_20261219`
(shipped rules, 05:14-09:08, code 43417a3), before = `--name fall_review_before_20261219 --rules
configs/eval/meva_rules_fall_instant_29f62f5.yaml` (the fall rule frozen as it was at 29f62f5, 09:08-13:02, code
398eaf1, docs-only after 43417a3). Same 92 clips, 7.67 h, accuracy_cuda (accuracy_day.pt@960, yolo26x-pose, video
models climb / fall / fight, camera-motion veto on). Raw: `~/hg-data/logs/eval_long_footage_fall_review_*_20261219.json`.
- Both runs: 10 instant, 214 digest (190 person_in_driveway_day + 24 loitering_at_porch), 0 review. The instant
  alerts are the same clip and second in both (one camera_moved at 20.5 vs 20.0 s), and they are the 10 moments
  judged real in the MEVA budget above (6 G339 camera moves, 4 bikes taken). So no new eye check was needed.
- The fall model fired 0 times in 7.67 h in either run, so on MEVA-like cameras the change costs nothing and gains
  nothing.
- Against the 2026-11-16 budget above (11 instant, 1 false; 1 false fight review item): the false vandalism alert (a
  driver behind a windscreen, G340) and the false fight review (G329 stairwell) do not come back. The first is what
  the "inside a vehicle" fix was for, the second follows the December fight model. **These are already-used clips,
  so this is a consistency check, not a held-out result.** Clearly false instant alerts on this footage: 0 in 7.67 h
  (95 % upper bound about 0.39 / h).

## Batch 2026-12, task 4 follow-up: the clock router's night side on BDD100K val (2026-12-19: PASSES)

Rule (c) as pre-registered (`configs/eval/batch_2026_12.yaml`, `night_clock_router.bdd100k_router_test`, commit
4bb1a7c, written before either zip was unpacked): BDD100K val, the annotators' `timeofday` (daytime vs night;
dawn/dusk and undefined left out), capture time = the video's start time + the frame's offset (10 s), place = the
nearest GPS fix within 60 s; router as shipped (mode sun, no brightness confirmation: night = sun below -6 degrees).
Pass: >= 97 %. Run once: `uv run --no-sync python training/router_bdd100k.py` (queue_data), 2026-12-19 00:41-01:03, lab
PC, CPU only, code 19a1010. Raw: `~/hg-data/runs/train/night_llvip/router_bdd100k.json`. Data: `bdd100k_info.zip`
(sha256 862f878c...) and `bdd100k_labels.zip` (sha256 7f1f9043...), 100,000 files each, every CRC good.

| BDD100K val images | Images | Routed right | Rate |
|---|---|---|---|
| labelled daytime | 5,255 | 5,218 | 99.30 % |
| labelled night | 3,927 | 3,769 | 95.98 % |
| **both (the rule)** | **9,182** | **8,987** | **97.88 %: passes (needed 97 %)** |
| left out | 818 | | dawn/dusk 778, undefined 35, no GPS fix 5 |

Where the 195 misses are (information only, nothing changed because of it):
- 139 are labelled night with the sun between -6 and +3 degrees: twilight the annotators called night and the
  router, by its definition, calls day. This is the router's real limit: in the half hour after sunset a street can
  already look like night. The optional brightness confirmation (`confirm_brightness: true`) exists for exactly this
  band but was not tested here (off by default, and the rule tested the default).
- 19 are labelled night with the sun more than 3 degrees up, and 33 labelled daytime with the sun more than 12
  degrees down. The four most extreme (sun +48.7 / +46.4 labelled night; -61.9 / -61.7 labelled daytime) were checked
  by eye: **in all four the label is wrong and the router right** (two plain daylight streets with snow, two dark
  streets under street lights). They are still counted as misses; the score is not corrected.

What this does NOT show: BDD100K is dash-cam video from cars in US cities (and some in Israel), so it tests the sun
arithmetic and the time/GPS handling over thousands of places and dates, not a home camera's configuration. On a
home camera the risk is a wrong setting (time zone, location), which `homeguard doctor` prints per camera.

## README demo run on replayed MEVA cameras (2026-12-19: not a measurement)

`TMPDIR=~/hg-data/demo/tmp uv run --no-sync --with playwright python scripts/demo_capture.py`, lab PC (RTX 2000 Ada
16 GB, GPU idle before: 288 MiB, 0 %), code 967b205 + this commit's demo changes, 2026-12-19 23:12:20-23:16:29. Two MEVA
clips (CC BY 4.0) replayed through MediaMTX at 30 fps: `meva_front` = G638 2018-03-15 14:55, `meva_path` = G436
2018-03-15 15:45; profile accuracy_cuda, rules = `configs/eval/meva_rules.yaml` with the night window moved off the run
time (the footage is daytime; decisions.md), zones `configs/demo/meva_demo_zones.yaml`. Raw: `~/hg-data/demo/run_20261219_231215/`
(stats.json, pipeline.log, bot log, events, frames). These are already-used evaluation clips and one short run:
**nothing here is evidence of accuracy**; it shows the parts working together.

- What fired: 1 instant alert (bike_moved, meva_front, 198.7 s after the cameras started; the MEVA evaluation had it at
  197.5 s in the same clip), its clip 5 s later, 7 low events held for the digest (loitering_at_porch 2,
  person_in_driveway_day 5), and the daily summary at 220.8 s as scheduled. A first run (23:07, run_20261219_230712, the
  same code before a layout change) gave the same alert at 198.8 s, 8 low events and the same counts.
- Counts in the digest: door person IN 7 / OUT 7, bicycle OUT 1; road car IN 2 / OUT 3, person OUT 1 (not checked by
  eye: the demo lines are not a counting test; MOT17 is the counting result).
- Speed while the browser recorded (GPU not shared with other users; the capture itself used the CPU): 7.98 and 7.99
  processed fps per camera of 29.9 delivered, latency p50 117 / 123 ms, p95 237 / 243 ms, 0 reconnects, process CPU 242 %.
- Output (outside the repo): `~/hg-data/demo/homeguard_demo.mp4` (1600x720, 58.8 s, 7.9 MB; quiet parts 8x, the alert
  and the digest at real speed), `homeguard_alert.gif` (960 px, 18 s, 2.0 MB), `stills/1-4_*.png`.
- Re-composed 2026-12-20 00:15 from the same captured frames (`--compose`; MP4 58.7 s, 7.9 MB; GIF unchanged in
  size): still 4 was taken 3 s after the digest, when a bicycle had already crossed again, so its table showed bicycle
  OUT 2 against the message's OUT 1. It is now the first Counts-tab frame after the digest (220.9 s, 0.2 s after), where
  every total in the table equals the message (checked by eye). The GIF and stills 1 and 4 are in the repo since
  2026-12-20 (`docs/images/demo/`, for the README). The MP4 was committed the same day (ba285a3) and taken out of the
  tree on 2026-12-21: it is meant to be a release asset (tag `demo-2026-12-19`, sha256 54b35882...); it is still in the
  git history.

## "More demos" clips (2026-12-21: not a measurement)

Lab PC (RTX 2000 Ada 16 GB), code 49c5dfe + this commit's demo scripts, outputs outside the repo in `~/hg-data/demo/`.
Already-used evaluation clips and single runs: **nothing here is evidence of accuracy**.

- **Severity routing** (`TMPDIR=~/hg-data/demo/tmp uv run --no-sync --with playwright python scripts/demo_routing.py`,
  cameras started 2026-12-21 03:08:20, stopped ~03:12:26; raw `routing_20261221_030736/`). MEVA G339 (pan-tilt) + G638, 2018-03-15 14:55, profile
  accuracy_cuda, rules = eval rules + shipped `experimental:` flags. Fired: camera_moved HIGH on meva_ptz at 38.7 s
  (phone message + its clip), bike_moved REVIEW on meva_front at 198.8 s (no phone message), 23 LOW
  (person_in_driveway_day 21, loitering_at_porch 2; 18 of them before the digest at 220.9 s, which says "1 high,
  18 low" and "1 detection(s) waiting for review"). A first run at 03:02 gave the same 1 / 1 / 23 (HIGH 38.8 s, REVIEW
  197.9 s). Speed, second run, **GPU shared** with the night clip below: 6.97 processed fps per camera of 29.9,
  latency p50 115 / 123 ms, p95 410 / 414 ms, 0 reconnects (first run, GPU not shared: 8.42 fps, p95 198 ms on
  meva_ptz). MP4 `homeguard_routing.mp4`: 1920x1080, 70.2 s, 9.5 MB.
- **Zone and line drawing** (`scripts/demo_zones.py`, cameras started 03:16:20, ran ~2 min; raw `zones_20261221_031546/`). One camera (G638)
  started with nothing drawn. The browser saved 1 zone + 1 line at 44.2 s; the first zone event came at 03:17:06,
  i.e. ~2 s later (the page's "Rules now use them" message, no restart); 14 person_in_driveway_day LOW events in the
  remaining ~70 s; the line drew IN / OUT totals on the Live tab. 24.9 processed fps of 29.9 (one camera), p95 105 ms.
  MP4 `homeguard_zones.mp4`: 1920x1080, 52.6 s, 4.5 MB.
- **Night model side by side** (`uv run --no-sync python scripts/demo_night.py`, 03:11, detector only, 960 px FP16,
  conf 0.35). CAUCAFall subjects 6 and 8, walk + fall forward, 0 lux (infrared), 403 frames shown: a person found in
  **390 (accuracy_day.pt) vs 388 (accuracy_night.pt)** frames: **no gain on these infrared clips** (decisions.md).
  `--source llvip` (first 160 LLVIP visible test frames in file order, one scene; NOT for publication): 154 vs 158.
  MP4 `homeguard_night.mp4`: 1920x1080, 40.4 s, 4.4 MB (not published, decisions.md); `homeguard_night_llvip_NOT_FOR_PUBLICATION.mp4`: 16 s, 18.2 MB.
- **Selftest GIF**: `homeguard selftest --recall`, 12.7 s, exit 0, 27 scenarios (26 PASS + 1 known limit); GIF 52 KB.

## Still-image climbing posture cue from Roboflow photos (2026-12-19: does NOT ship, fails the CCTV rule)

**What these data are:** STILL web photographs from four CC BY 4.0 Roboflow Universe sets (licenses.md), most of
them watermarked stock photos taken at eye level. **They are not home CCTV, and a still photo cannot measure recall
for the temporal climb rule (hips and feet rising over a second) or for the video climb model.** What they can test
is a single-frame posture cue. Pre-registered before any split or training: `configs/eval/still_image_climb.yaml`
(13:14, amendment 13:19). Held out: the whole Climbing Fence set (another uploader) plus the only CCTV-angle frames
(2 videos). Lab PC (RTX 2000 Ada 16 GB), code 22d5c87 for every scored number.

- C = yolo26s-cls crop classifier, trained on climbing-detection + 攀登识别 (train 385 files / 170 source photos /
  97 groups; 448 positive crops, 1,344 COCO person crops), `uv run --no-sync python training/train_still_climb.py`,
  13:21-13:22, 0.9 min. Threshold set on val COCO negatives only: p >= 0.448 (val FPR 1.94 %, val recall 0.922).
- B = `hands_above_head`, the single-frame part of the shipped climb rule. Both scored on the same yolo26x-pose@960
  person boxes.

| Held-out test (`eval_still_climb.py heldout`, 13:24) | Positive boxes | Pose found | Recall B | Recall C | C - B (95 % CI, bootstrap over source photos) |
|---|---|---|---|---|---|
| Climbing Fence (whole dataset) | 354 (107 photos) | 83 % | 0.085 | **0.444** | 0.359 [0.270, 0.454]: **rule (a) passes** |
| CCTV-angle frames (2 videos) | 25 (11 frames) | 100 % | 0 | 0.44 | 0.44 [0.19, 0.70]: reported only, too few |
| Look-alikes: people standing near the fence, labelled by eye BEFORE scoring | 67 | | 0 flagged | **19 flagged** | |

| CCTV normal video, no climbs (`eval_still_climb.py cctv --set ...`, queue_actions, 13:25-14:50) | Hours | B episodes/h | C episodes/h | B or C episodes/h |
|---|---|---|---|---|
| Street Scene train | 1.04 | 0 | 5.77 | 5.77 |
| UCF-Crime normal (test) | 6.01 | 7.66 | 6.32 | 12.98 |
| MEVA (test unseen + seen cameras + fresh) | 7.67 | 1.04 | 8.48 | 9.26 |
| **pooled** | **14.72** | **3.67** | **7.41** | **10.53** |

Rule (b): B or C <= 1.25 x B = 4.59 / h. **10.53 / h: fails** (C alone, 7.41 / h, would fail too). Rule (c) (a
pipeline run) was therefore not run, and **C does not ship**. Episode = firing frames < 10 s apart in one video,
frames at 2 fps, persons >= 48 px. Eye check of a seeded random 60 of the 109 C episodes: **0 real climbs**: people
walking, standing at counters, bending over a desk, bodies cut off by the frame edge. B's rate is the hands-up
posture alone, not climb alerts: the shipped rule also needs the hips to rise. Report:
`uv run --no-sync python training/eval_still_climb.py report` -> `~/hg-data/runs/still_climb/report.json`.

What it shows: on web photos the classifier finds 5 times as many climbers as hands-up, but on real CCTV it fires on
ordinary people about 7 times an hour, and on 19 of 67 people merely standing at a fence. Trained on eye-level web
photos against COCO people, it learned a look, not the act. Recall suite (step 5, whatever the outcome): the 67
standing-near-fence people as 3 s frozen clips through the whole pipeline: climbing 0/67, fall 0/67
(`uv run --no-sync python scripts/recall_suite.py stills`, 2026-12-19 13:29).

## Still-image lock / break-in cues from Kaggle thief photos (2026-12-19: neither ships)

**What these data are:** STILL frames (2,364, stretched to 640 x 640 by Roboflow) from the Kaggle "thief detection
dataset" (CC BY-SA 4.0, licences.md): ~2,250 frames cut from about a dozen YouTube doorbell / home CCTV clips and 111
staged phone photos of one person at a corridor door. **A single frame cannot measure recall for the crouch rule (5 s
at a lock, feet still) or any temporal rule**; it tests a single-frame posture cue. Pre-registered before any split or
training: `configs/eval/still_image_thief.yaml` (14:57). Held out: 5 whole scenes (blue door, Detroit IR porch, porch
at night, plus 2 scenes of people at a door doing nothing), CCTV / doorbell only. Lab PC (RTX 2000 Ada 16 GB), code
1aea65b for every scored number.

- C = yolo26s-cls crop classifier, 3 classes (lock = human_lockunlocking, breakin = human_brakingdoor, other = human /
  human in hurry; gun, weapon, face hiding ignored). Train 112 lock / 79 break-in / 573 other crops, val 9 / 65 / 222.
  `uv run --no-sync python training/train_still_thief.py`, 14:59, 0.5 min. Thresholds on val 'other' crops only (2 %
  FPR): lock p >= 0.003 (val 8/9), break-in p >= 0.117 (val 0.46).
- B (lock only) = the crouch rule's single-frame leg test (hip over ankle <= 1.40 shin lengths, knee <= 130 degrees,
  legs visible). No shipped rule has a single-frame part for break-in.

| Held-out scenes (`eval_still_thief.py heldout`, 15:01) | Boxes (runs) | Pose found | Recall B | Recall C | Rule (a) |
|---|---|---|---|---|---|
| lock (blue door, porch at night) | 86 (5) | 56 % | 0 | **0** | fails (needs C >= B + 0.10) |
| break-in (blue door, Detroit IR porch) | 121 (15) | 32 % | - | **0** | fails (needs C >= 0.25) |
| other people in the test scenes | 181 matched | | 0 flagged | lock 3, break-in 0 | |

Of the people pose did find, the classifier's highest p(lock) was 0.0015 and p(break-in) 0.0058: it scores the
held-out scenes as "other" outright, so the misses are not a threshold matter.

| CCTV normal video, no incidents (`eval_still_thief.py cctv --set ...`, queue_actions, 15:01-16:26) | Hours | leg test (B lock) /h | C lock /h | B or C lock /h | C break-in /h |
|---|---|---|---|---|---|
| Street Scene train | 1.04 | 0 | 3.85 | 3.85 | 0 |
| UCF-Crime normal (test) | 6.01 | 12.65 | 49.93 | 48.93 | 53.92 |
| MEVA (test unseen + seen cameras + fresh) | 7.67 | 5.48 | 12.52 | 12.52 | 9.91 |
| **pooled** | **14.72** | **8.02** | **27.18** | **26.77** | **27.18** |

Rule (b): lock B or C <= max(1.25 x 8.02, 8.02 + 0.25) = 10.03 / h: **26.77, fails**; break-in C <= 0.5 / h: **27.18,
fails**. (B or C can be below C alone: merging the two firing lists joins neighbouring episodes.) Rule (c) not run;
**neither cue ships**. Eye check of a seeded random 60 of each cue's 400 episodes: **0 real** (lock: people at desks,
counters, walking; break-in: mostly people cut off by the frame edge, people sitting on a shop floor).
Report: `uv run --no-sync python training/eval_still_thief.py report` -> `~/hg-data/runs/still_thief/report.json`.

What it shows: about 1,500 labelled frames from a dozen clips teach a classifier the clips, not the act. On scenes it
never saw it found nothing, and on ordinary CCTV it fired about 27 times an hour for each cue.

Trespasser Detection (same day, owner: never train on it): its 442 person-free files (124 source photos, all `aug_`
copies) were screened (yolo26x-pose@960 found a person in 1) and 82 upright fence / gate / wall photos joined the
recall suite as look-alikes: climbing 0/82, fall 0/82 (`uv run --no-sync python scripts/recall_suite.py stills`,
2026-12-19 15:05).

## Batch 2026-12, task 2 follow-up: the whole accuracy pipeline on the 2026-11-17 real-video sets (2026-12-14)

Same sets, same command and the same scoring as the 2026-11-17 rows, so the two runs can be compared directly. The
system is the accuracy profile as it stands after this batch: fight and climb come from `video_actions_large.pt`
(task 2), the detector is the 30-epoch fine-tune (task 3), and fall is unchanged. Lab PC, GPU not shared (the night
training had finished). Command: `uv run --no-sync python scripts/eval_video_set.py <set> --part <part> --tag
b202612` (queue `queue_actions`). Runs: HMDB 18:49-18:54 (code cfe3b1d), Street Scene 18:54-19:20, UCF-Crime
19:20-23:18 (code 2b933f9). Raw: `~/hg-data/logs/eval_*_b202612.json`. **Every alert and review item (204) was
checked by eye** on contact sheets (frames at the alert time; for camera alerts, 5 s and 1 s before as well).
- The Street Scene run started at 18:54:05, while the night-model wiring was uncommitted. Its process may have loaded
  the night model but cannot have used it: that script names each camera after its clip, and unlisted cameras stay
  on the day model. Its json records "uncommitted changes: true" for this reason.
- The night model is never used in these runs (no camera has a night setting).

| Set | Measure | 2026-11-17 | 2026-12-14 | By eye (2026-12-14) |
|---|---|---|---|---|
| HMDB-51 climb TEST | real climbs found / 30 | 0 (skeleton rule) | **14** | all 15 climbing alerts (one clip alerted twice) are people climbing: walls, bouldering, pole, rock, a fence |
| | look-alikes with an alert / 150 | 1 (a fall alert on a handstand) | 1 (the same clip, the same fall alert) | a handstand; fall model unchanged |
| Street Scene dev, 1.04 h | false fall alerts | 33 (31.7 / h), in 21 of 46 sequences | **40 (38.5 / h)**, in 25 of 46 | all false: pedestrians and cyclists seen from a few floors up; nobody fell |
| | other rules | 0 | 0 | |
| UCF-Crime TEST, normal 6.01 h | fight review items | 116 (19.3 / h) | **13 (2.2 / h)** | all false: a crowded shop counter (7, one video), people sitting on a passage floor (3), a dark restaurant (2), a lobby (1) |
| | fall (instant) | 38 (6.3 / h) | 35 (5.8 / h) | all false: counters and an office seen from above, streets, a fisheye shop camera, people sitting on a floor |
| | climbing (instant) | 4 (0.67 / h) | **0** | |
| | camera_moved (instant) | 6 | 7 | 2 real cuts in these edited videos; 1 person at the lens; 4 with no visible change (2 at night) |
| | bike_moved (instant) | 4 | 6 | ambiguous, as before: people riding or wheeling two-wheelers that may have been parked |
| | **instant alerts, clearly false** | **44 (7.3 / h)** | **40 (6.7 / h)** | 35 falls + 4 camera_moved with no visible change + 1 person at the lens |
| | normal videos with any alert or review item / 150 | 45 | 26 | |
| UCF-Crime TEST incidents | Fighting, pre-registered rule / 5 | 5 | 5 | real fights; the fall alerts in them are people knocked to the floor |
| | Robbery / 5 | 3 | **2** | Robbery048 (a man with a stick at a shop door), Robbery102 (a struggle by a car); Robbery137, flagged on 2026-11-17, is no longer flagged |
| | Burglary / 13, Stealing / 5, Vandalism / 5 | 0, 0, 0 | 0, 0, 0 | no rule exists for them (see 2026-11-17) |
| | any alert inside the window (not pre-registered): Burglary, Stealing, Vandalism | 5 / 13, 3 / 5, 3 / 5 | 6 / 13, 3 / 5, 3 / 5 | fight reviews during burglars forcing doors, men loading a truck, a motorbike lifted over a gate, a man smashing a fridge |
| | fight reviews on incident videos | 69 | 81 | 57 inside the windows; most outside ones are the same incident before or after its window |

Reading:
- **Fight is now usable as a review list on busy indoor cameras.** On normal CCTV the large video model gives 2.2 false
  reviews an hour, down from 19.3, and it still flags every test fight. It also flags *more* moments during real
  incidents (69 -> 81). On these sets it separates "people near each other" from "people physically struggling"
  much better. One robbery that was flagged on 2026-11-17 is no longer flagged (3/5 -> 2/5).
- **Climbing goes from inert to half.** 14/30 HMDB test climbs through the pipeline, with no climbing alert on any
  look-alike or on 7 h of normal video. The other 16 are all HMDB clips filmed with a moving camera ("cm"); the
  camera-motion veto keeps skeleton and video rules quiet while the camera moves. By that label, found is 3/3 for
  fixed cameras and 11/27 for moving ones. That is an observation on a test set; nothing was changed because of it.
- **The video fall model is still the main source of false phone alerts on cameras that look down**: 5.8 / h on UCF
  normal, 38.5 / h on Street Scene. It is unchanged (task 1's replacement failed its rule). The Street Scene rise
  (33 -> 40) is consistent with the new detector finding more of the small, distant people there. Likely, not
  tested.
- Camera-health alerts differ slightly between runs (6 -> 7). They depend on timing, as noted on 2026-11-06, and
  these are edited compilations with cuts.

**The fight / robbery trade (recorded 2026-12-19, owner's instruction).** The large fight model's gain has a price:

| | 2026-11-17 (fight model before) | 2026-12-14 (VideoMAE-large) |
|---|---|---|
| false fight review items on UCF-Crime normal CCTV (6.01 h) | 116 (19.3 / h) | 13 (2.2 / h) |
| UCF-Crime TEST robberies flagged / 5 | 3 | 2 (Robbery137 lost) |
| UCF-Crime TEST fights flagged / 5 | 5 | 5 |

So 17 fewer false review items an hour cost one of five robberies. This is the trade as measured, and it stays:
nothing is tuned to win Robbery137 back, because these test videos decided it, and a threshold tuned on them would
be reported on data it was tuned on (docs/decisions.md, 2026-12-19). Robbery recall rests on 5 videos; 3/5 -> 2/5 is one
video, not a measured rate.

## Batch 2026-12, task 3: day detector to all 30 epochs (done 2026-12-14: SHIPS)

Rule pre-registered before training: `configs/eval/batch_2026_12.yaml` (`detector_day_full`) = the unchanged
2026-11-10 rule (`accuracy_splits.yaml`, `detector_day`): best VAL epoch; ship if (a) COCO 4-class mAP50-95 >= stock
- 0.005 and (b) person mAP50-95 on CrowdHuman val half + MOT20-02 >= stock + 0.02. Test reported once either way.

**Run:** `day_x960` continued from its epoch-4 checkpoint to epoch 30 (`training/train_detector.py
configs/train/day_x960_full.yaml`, queue_detector), yolo26x at 960, same data, recipe and seed; lab PC, RTX 2000 Ada
16 GB, GPU shared with the batch's other jobs until 2026-12-10, then alone. Batch 2 from the 2026-12-10 08:21 restart
(the free-VRAM check left 7 GB for other users), ~4.0 h per epoch. Two interruptions, both resumed from the last
checkpoint: a systemd-oomd kill on 2026-12-09 22:12 (~3.5 h of epoch 6 lost) and a planned pause for task 2
(2026-12-10 03:15-08:21). Finished 2026-12-14 12:16. Best VAL epoch: **25** (Ultralytics fitness 0.6075; epochs 26-30
slightly lower, 0.6046-0.6073).

**Choice on VAL** (`training/decide_day.py day_x960_full`, 2026-12-14 12:17-12:25, imgsz 960, conf 0.001):

| VAL part, mAP50-95 | stock yolo26x | fine-tune, best of 30 epochs | rule | fine-tune after 4 epochs (2026-11-15) |
|---|---|---|---|---|
| COCO, 4 classes (held-out 4 % of COCO train) | 0.5519 | **0.5670** | >= 0.5469: **pass** | 0.5458 (fail by 0.0011) |
| person, CrowdHuman val half + MOT20-02 | 0.4652 | **0.6371** | >= 0.4852: **pass** | 0.5891 |

**SHIPS**: `weights/accuracy_day.pt` is now the fine-tune (sha256 `a508bb8c...`, = `runs/train/day_x960_full/weights/best.pt`),
used by the `accuracy` / `accuracy_cuda` profiles and as the start of the night training.

**TEST, run once** (`training/test_day.py day_x960_full`, 2026-12-14 12:25-12:35, imgsz 960 except the light model):

| TEST set, mAP50-95 (mAP50 / recall) | stock yolo26x@960 | **fine-tune@960** | fine-tune after 4 epochs | light yolo26m@640 (reference) |
|---|---|---|---|---|
| COCO val2017, 4 classes, 5,000 images | 0.5325 (0.797 / 0.721) | **0.5663** (0.798 / 0.721) | 0.5295 | 0.5271 |
| CrowdHuman test half, person | 0.5132 (0.770 / 0.683) | **0.6452** (0.883 / 0.796) | 0.6095 | 0.4432 |
| MOT17 detection frames, person | 0.4103 (0.676 / 0.616) | **0.4807** (0.789 / 0.684) | 0.4730 | 0.3654 |

What this does and does not say:
- The gain held on the test sets, including MOT17, whose frames are not in the training data (MOT20 and CrowdHuman
  are, other parts of them). CrowdHuman test is the same distribution as its training half, so +0.13 there is the
  in-domain number; MOT17 (+0.07) is the closer guide to a new camera.
- COCO val2017 went UP (+0.034), the opposite of the 4-epoch run (-0.003): the longer schedule recovered the general
  4-class accuracy that the first epochs of person-heavy training had cost.
- These are detection scores on still frames. Whether tracking, line counting and events on video get better is
  measured next with the same scripts as 2026-11-15/16 (queued; results below when they land).

**Follow-up 1: tracking on MOT17** (`scripts/eval_tracking.py --experiments bytetrack_accuracy_960`, queue_side,
2026-12-14 12:35-12:45, lab PC, GPU shared with the night training, so the detector time is an upper bound; raw:
`/home/jawad/hg-data/logs/eval_tracking_20261214_124500.json`). Same sequences, TrackEval setup and tracker settings
(ByteTrack + re-link by position, 3 s) as the stock row of 2026-11-10; only the detector differs. The tracker settings
were chosen on these sequences in Phase 3, so the absolute numbers are on seen data; the comparison between the two
detectors is the point.

| Detector | Group | HOTA | AssA | IDF1 | MOTA | ID switches | FP | FN | detector ms/frame |
|---|---|---|---|---|---|---|---|---|---|
| yolo26x@960 (stock, 2026-11-10) | static | 42.5 | 50.4 | 48.6 | 37.0 | 180 | 4389 | 40435 | 64.6 |
| **fine-tune@960** | static | **53.4** | **56.2** | **63.5** | **51.8** | 257 | 11951 | 22255 | 61.4 |
| yolo26x@960 (stock, 2026-11-10) | moving | 46.1 | 46.4 | 56.5 | 47.1 | 294 | 6729 | 14570 | 64.6 |
| **fine-tune@960** | moving | **46.6** | 45.1 | **57.1** | **53.0** | 283 | 4892 | 14019 | 61.4 |

Reading: on the static cameras (the home-CCTV case) HOTA +10.9: the fine-tune finds 18,180 more people (FN 40,435 ->
22,255) at the cost of 7,562 more false boxes; MOTA still rises by 14.8 points. On the moving cameras the gain is small
(+0.5 HOTA): fewer false boxes and slightly fewer misses, association a little worse. Same speed (61 vs 65 ms; both
measured on a shared GPU).

**Follow-ups 2 and 3: line counting and the MOT17 event replay** (queue_side, 2026-12-14 12:45-12:50, lab PC, GPU
shared with the night training; `HG_EVAL_MODELS=accuracy uv run --no-sync python scripts/eval_counting_mot17.py` and
`... scripts/eval_events_mot17.py --figure -`; raw: `~/hg-data/logs/eval_counting_mot17_20261214_124753.json`,
`eval_events_mot17_20261214_125024.json`). Same code, lines, zones and tracker as the stock rows of 2026-11-14; the
`accuracy` model set now loads the fine-tune.

| Line counting (ground truth 40 crossings) | Pipeline total | Crossings found | Missed | Extra | Counted that are correct |
|---|---|---|---|---|---|
| yolo26x@960 (stock, 2026-11-14) | 39 (-3 %) | 33/40 (83 %) | 7 | 6 | 33/39 (85 %) |
| **fine-tune@960** | 38 (-5 %) | **34/40 (85 %)** | 6 | 4 | **34/38 (89 %)** |

| Event replay | Sequences | Expected | Pipeline | Correct | Missed | False | Recall | Precision |
|---|---|---|---|---|---|---|---|---|
| yolo26x@960 (stock) | 04 + 09 (zones tuned here) | 38 | 42 | 33 | 5 | 9 | 87 % | 79 % |
| **fine-tune@960** | 04 + 09 | 38 | 40 | 33 | 5 | 7 | 87 % | 82 % |
| yolo26x@960 (stock) | **02 (held out)** | 22 | 30 | 18 | 4 | 12 | 82 % | 60 % |
| **fine-tune@960** | **02 (held out)** | 22 | 27 | 17 | 5 | 10 | 77 % | 63 % |

Reading: the much better tracking on static cameras turns into only small changes downstream: one more crossing of
40, two fewer extra counts, and on the held-out sequence one event fewer found and two fewer false ones (the plaza
re-entries under new track ids are still 9 of the 10 false events). With 22 held-out events, a difference of one or
two is within noise: the fine-tune is "not worse, slightly cleaner" for counting and events, not a measured gain.
What limits these rules now is re-identification after occlusion (new track id -> a second "entry"), not detection.

## Batch 2026-12, task 4: night detector on LLVIP, routed by the clock (done 2026-12-14: SHIPS)

Lab PC (RTX 2000 Ada 16 GB), GPU not shared during the decision. Rule pre-registered before LLVIP arrived:
`configs/eval/batch_2026_12.yaml` (`night_clock_router`, `llvip_split`). Training: `configs/train/night_llvip.yaml`
(`uv run --no-sync python training/train_detector.py configs/train/night_llvip.yaml`, queue `queue_detector`), from the
shipped day model, LLVIP visible TRAIN minus the val scenes (10,532 images, 16 scenes) + ExDark / NightOwls night list;
val = LLVIP scenes 01 / 04 / 25 (1,493 images); 960 px, batch 2 (the GPU is shared with the owner's Ollama), 20 epochs
at most, patience 5. 2026-12-14 12:35-18:43 (6.1 h).

| Epoch | 1 | **2** | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| VAL mAP50-95 (LLVIP val scenes) | 0.4772 | **0.4965** | 0.4873 | 0.4816 | 0.4749 | 0.4893 | 0.4789 |
| train box loss | 1.053 | 1.015 | 0.990 | 0.962 | 0.957 | 0.946 | 0.926 |

Best at epoch 2; no gain in the next 5 epochs, so early stopping ended it at 7 of 20. Training loss kept falling while
val did not: with 16 training scenes the model learns the scenes, not more about night. Epoch 2's weights are used.

The decision, run once (`uv run --no-sync python training/night_clock_eval.py`, 2026-12-14 18:43-18:48, commit 024451f;
`~/hg-data/runs/train/night_llvip/decision_clock.json`):

| Check (pre-registered) | Day model | Night model | Needed | Result |
|---|---|---|---|---|
| (a) LLVIP TEST, person mAP50-95 (3,463 images, scenes 19-24 + 26, 8,302 people; used once) | 0.4948 | **0.5602** | night >= day + 0.05 (0.5448) | **passes (+0.065)** |
| (b) MOT17 day, person mAP50-95 (533 frames, 12,636 people) | 0.4807 | (not run: the cameras are always_day) | routed >= day - 0.005 | passes by construction |
| (c) router: MEVA day side, 183 clips, capture time in the file name (Indiana) | | | >= 99.5 % routed day | **passes: 182 / 183 = 99.89 %** |

- LLVIP TEST at mAP50: 0.838 -> 0.933; recall 0.752 -> 0.884 at Ultralytics' chosen threshold. The gain is in people
  found, not only in tighter boxes.
- The one MEVA clip routed to night: `2018-03-14.07-30-04...school.G336`, sun at -6.05 degrees, i.e. 0.05 degrees
  below the night line at dawn. By the rule's own definition it is night; it is counted as a miss anyway, as the rule
  says the day side is all day.
- **What this does NOT show:**
  - The night side of the router was untested at the decision: BDD100K arrived without its time-of-day labels and
    GPS + time files, so (c) ran on the fallback named in the rule. **Tested on 2026-12-19, once they arrived: 97.88 %
    on BDD100K val (night 95.98 %, day 99.30 %), passes** (section "task 4 follow-up" below).
  - (b) is true because MOT17 has no capture times, so its cameras are always_day. The rule says so, but it means
    the night model's own DAY performance was not part of the decision. It was measured afterwards, for information
    only (`uv run --no-sync python training/night_misroute_cost.py`, 2026-12-14 23:18-23:23, GPU alone,
    `misroute_cost.json`): what a camera loses when it is wrongly routed to night:

    | Day images | Day model | Night model |
    |---|---|---|
    | MOT17 person mAP50-95 (533 frames, in neither model's training) | 0.4807 | 0.4286 (-0.052) |
    | VAL COCO 4-class mAP50-95 (already used to choose the day model) | 0.5670 | 0.4543 (-0.113) |

    So a wrong location or schedule costs real day accuracy, mostly on cars / bikes (COCO 4-class) and less on people.
    That is smaller than the November night-only model (-0.214 on COCO), because this one started from the day model,
    but too large to ignore. Hence the default: always_day.
  - LLVIP is one place: a campus filmed from a few fixed, high cameras, with visible-light images at night. It has no
    indoor rooms, no IR (black-and-white) home cameras, and none of the owner's homes.
- Shipped as `weights/accuracy_night.pt` (sha256 `1c1f35ee...`, `docs/weights_manifest.md`), named in
  `configs/profiles.yaml` (`detector_night`, accuracy profiles only). The pipeline loads it only when some camera can be
  night in `configs/night.yaml`. Out of the box every camera is always_day, so nothing changes until the owner gives
  a camera its location (sun mode) or a schedule. Smoke-tested with the real weights: a scheduled camera at 23:00
  got the night model, and an unlisted camera at the same moment got the day model.

## Compute and data, batch 2026-12 (running tally)

Hours are WALL-CLOCK hours of queue jobs since the batch started (2026-12-09), read from the queues' own logs
(<data>/logs/run_queue_*.log): each attempt runs from its start line to the first of: the runner's next line (another
job, a pause, a failure), the job's .done marker, or now (still running). Jobs on the CPU only (downloads, unpacking,
frame decoding, decisions) are listed apart. Jobs often overlap and the GPU is shared, so rows must not be read as
exclusive GPU time. Sizes: `du --apparent-size` of each folder under <data>/datasets and <data>/cache.

<!-- TALLY:BEGIN (training/compute_tally.py) -->
Updated 2026-12-14 23:24 (lab PC; batch started 2026-12-09).

| GPU job (batch 2026-12) | Wall-clock hours | State |
|---|---|---|
| `day_x960_full` | 121.11 | includes a kill at an unknown time: upper bound |
| `vft_fall_hn` | 13.47 | finished or paused |
| `night_llvip` | 6.15 | finished or paused |
| `actions_large_train` | 5.08 | finished or paused |
| `pipeline_ucf_crime_b202612` | 3.97 | finished or paused |
| `score_actions_large` | 3.02 | finished or paused |
| `score_fall_base` | 1.16 | finished or paused |
| `score_fight_base` | 1.02 | finished or paused |
| `cache_hardneg` | 0.93 | finished or paused |
| `score_fall_hn` | 0.87 | finished or paused |
| `pipeline_street_scene_b202612` | 0.43 | finished or paused |
| `track_accuracy_full` | 0.17 | finished or paused |
| `test_day_full` | 0.16 | finished or paused |
| `night_misroute_cost` | 0.09 | finished or paused |
| `pipeline_hmdb_climb_b202612` | 0.08 | finished or paused |
| `night_clock_decision` | 0.08 | finished or paused |
| `count_accuracy_full` | 0.04 | finished or paused |
| `events_accuracy_full` | 0.04 | finished or paused |
| `score_fight_base_fight_test` | 0.03 | finished or paused |
| **GPU jobs, total** | **157.90** | |

| CPU-only job | Hours |
|---|---|
| `watch_incoming` | 37.82 (running) |
| `pause_detector_for_actions_large` | 3.65 |
| `fetch_batch_2026_12` | 1.23 |
| `actions_large_prep` | 0.90 |
| `decide_day_full` | 0.13 |
| `decide_fall_hn` | 0.01 |
| `decide_actions_large` | 0.00 |
| `actions_large_register` | 0.00 |
| `prep_llvip` | 0.00 |
| `actions_large_index` | 0.00 |
| `prep_day_full` | 0.00 |
| `resume_detector_after_actions_large` | 0.00 |
| `wait_for_llvip` | 0.00 |

Datasets on disk: **513 GB**; caches (frames, features, scores): **110 GB**.

| Folder | GB |
|---|---|
| datasets/ucf_crime | 205.7 |
| datasets/street_scene | 97.9 |
| datasets/xd_violence | 34.7 |
| datasets/mevid | 30.1 |
| datasets/meva | 26.8 |
| datasets/crowdhuman | 22.1 |
| datasets/coco_train2017 | 19.7 |
| datasets/nightowls | 18.6 |
| datasets/mot20 | 10.1 |
| datasets/hmdb51 | 8.6 |
| datasets/caucafall | 8.5 |
| datasets/camnuvem | 6.6 |
| datasets/bdd100k | 6.0 |
| datasets/llvip | 4.1 |
| datasets/randperson | 3.0 |
| datasets/exdark | 2.7 |
| datasets/gmdcsa24 | 2.2 |
| datasets/meva_annotations | 1.9 |
| datasets/coco_val2017 | 1.9 |
| datasets/MOT17 | 0.9 |
| datasets/coco_train2017_subset | 0.6 |
| datasets/lfw | 0.2 |
| datasets/surv_fight | 0.2 |
| datasets/market1501 | 0.1 |
| cache/frames8 | 62.5 |
| cache/video_windows | 46.6 |
| cache/mevid_test_embeddings.pkl | 0.4 |
| cache/mevid_test_embeddings_osnet_ain_market.pkl | 0.4 |
<!-- TALLY:END -->
