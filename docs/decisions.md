# Decisions

One entry per choice: what we picked, the alternatives, and why.

## Template

### YYYY-MM-DD: <decision>

- **Choice:**
- **Alternatives:**
- **Why:**
- **Trade-offs / revisit if:**

---

### 2026-10-29: uv + Python 3.12 + committed lockfile

- **Choice:** `uv` manages Python 3.12 and the virtual env. Dependencies are declared in `pyproject.toml` with `uv add`, and the exact resolved versions go in `uv.lock`, which is committed. Everything runs through `uv run`.
- **Alternatives:** pip + `requirements.txt` in a venv; conda/mamba; apt packages (`python3-torch`, `python3-opencv`); Poetry.
- **Why:** the same lockfile gives the same versions on the lab PC and the laptop (WSL2), which matters for torch/CUDA builds. `uv sync` takes seconds rather than minutes. uv also installs Python itself, so I don't depend on the OS Python. apt's torch is old and CPU-only. `sudo pip` mixes packages into the system Python and can break Ubuntu tools. conda works, but it is slower and heavier, and the lockfile story is weaker. Python 3.12 is the newest version that torch, ultralytics, insightface and torchreid all support.
- **Trade-offs / revisit if:** uv is newer than pip, so fewer people know it. If a package ships only as a conda package (not the case so far), reconsider.

### 2026-10-29: Phone stream format: RTSP H.264 (`/h264_ulaw.sdp`) from IP Webcam

- **Choice:** `rtsp://<phone>:8080/h264_ulaw.sdp`, 1280x720 at 30 fps.
- **Alternatives:** the app's MJPEG over HTTP (`/video`), single JPEG snapshots (`/shot.jpg`), and lower resolutions.
- **Why:** real CCTV cameras speak RTSP with H.264/H.265, so the phone exercises the same code path (FFmpeg backend, RTSP over TCP, PTS timestamps, reconnects). H.264 needs far less Wi-Fi bandwidth than MJPEG at the same resolution. 720p is close to what a home camera's substream gives, and it measured a steady 30.0 fps over a 30-minute soak (docs/metrics.md).
- **Trade-offs / revisit if:** H.264 has decoder delay and keyframe waits that MJPEG doesn't have. If glass-to-glass latency (still TODO) turns out too high, try MJPEG for comparison.

### 2026-10-29: Latest-frame slot instead of a frame queue

- **Choice:** `CameraReader` runs one thread per camera that reads as fast as the camera sends. It keeps only the newest frame (one slot, behind a lock, with a frame id). Consumers call `read_latest()` and skip frames they couldn't keep up with.
- **Alternatives:** read frames directly in the main loop; a bounded `queue.Queue` (drop oldest or block when full); `cv2.CAP_PROP_BUFFERSIZE=1` alone; `grab()` several times then `retrieve()`.
- **Why:** for alarms, a fresh frame matters more than every frame. Measured on the phone (docs/metrics.md): with 100 ms of work per frame, the naive loop was 40 s behind after one minute, while the reader stayed at p95 39 ms. A queue either grows the same lag (if it blocks) or needs extra logic to drop frames, and a one-element queue that drops the oldest is just a slot with more code. FFmpeg mostly ignores BUFFERSIZE. Grab-skipping has to guess how many frames to skip.
- **Trade-offs / revisit if:** dropped frames are lost, which is bad for recording clips and for tracking at low fps. Recording should get its own path (ffmpeg remux of the stream, phase 9) instead of reading frames from the slot.

### 2026-10-29: RTSP over TCP, not UDP

- **Choice:** `OPENCV_FFMPEG_CAPTURE_OPTIONS=rtsp_transport;tcp`, set before a capture opens. The fake camera also uses TCP only.
- **Alternatives:** UDP (FFmpeg's default for RTSP), or letting FFmpeg try UDP and fall back to TCP.
- **Why:** on Wi-Fi, lost UDP packets show up as grey smears or torn frames until the next keyframe, and a detector would see ghosts. TCP retransmits, so frames are complete. It also works through NAT and firewalls that block the UDP ports.
- **Trade-offs / revisit if:** a retransmission can stall a frame (likely the single 760 ms spike in the lag demo), and TCP head-of-line blocking adds latency on a bad link. On wired PoE cameras, UDP could be tested.

### 2026-10-30: Synthetic COCO video for speed tests, COCO val for accuracy

- **Choice:** `scripts/make_coco_video.py` builds `~/hg-data/videos/coco_loop.mp4`: 60 COCO val2017 images that contain our classes, letterboxed to 1280x720, each held 1 s, 30 fps, H.264. Detector speed, the fake camera and the replay check use this video. Accuracy (mAP) comes only from Ultralytics val on the 5000 COCO val images.
- **Alternatives:** clips recorded in the lab, public CCTV datasets (e.g. VIRAT, MOT17), or a single repeated frame.
- **Why:** the lab PC is shared, so no recordings of people there (privacy rules). COCO is public and already on disk. Speed depends on input size, model and number of boxes, not on whether the scene is "real", so a slideshow at the real camera resolution is a fair speed test. Holding each image for 1 s also gives the tracker something stable later.
- **Trade-offs / revisit if:** the video has no motion, blur or night noise, and its mAP isn't meaningful (COCO photos, not CCTV angles). Phase 8 (own data) replaces it for accuracy on real home scenes.

### 2026-10-30: Fake camera = MediaMTX + ffmpeg from imageio-ffmpeg

- **Choice:** MediaMTX v1.21.2 (a single static binary in `~/hg-tools/mediamtx/`, checksum verified) as the RTSP server. The ffmpeg binary from the `imageio-ffmpeg` wheel (`uv add`, no sudo) publishes the looped file with `-re -stream_loop -1 -c copy`. MediaMTX listens on `127.0.0.1:8554` only, RTSP over TCP, with its HLS/WebRTC/RTMP/SRT/MoQ servers off.
- **Alternatives:** read the mp4 directly with `cv2.VideoCapture(file)`; GStreamer `rtsp-server`; VLC's RTSP output; system ffmpeg via apt.
- **Why:** reading a file directly skips the RTSP, network and reconnect code and runs faster than real time, so it doesn't test what runs at home. MediaMTX is one binary that works on Linux and Windows, and it is widely used. `-c copy` costs almost no CPU because the video is already H.264. Localhost only, because the lab network is shared (by default MediaMTX listens on all interfaces, and v1.21 also starts a MoQ server on :8892).
- **Trade-offs / revisit if:** a v1.21.3 came out on 2026-10-25. I used v1.21.2 on purpose because it had been out for three weeks. Update when there is a reason to.

### 2026-10-30: Benchmark each model/precision in its own process

- **Choice:** `benchmark_detect.py` starts a fresh Python subprocess per (model, precision).
- **Alternatives:** loop over all models in one process and call `torch.cuda.empty_cache()` between them.
- **Why:** PyTorch's caching allocator, cuDNN workspaces and the CUDA context stay alive inside a process, so "peak VRAM" of the second model would include the first one's leftovers. A new process starts from zero, the same as the real service does.
- **Trade-offs / revisit if:** each run pays a few seconds of startup. That is fine for 6 runs.

### 2026-10-30: Detector = YOLO26m, FP16, imgsz 640 (provisional until laptop benchmark and full pipeline)

- **Choice:** `yolo26m.pt` with FP16 on GPU, imgsz 640, conf 0.35, classes person/bicycle/car/motorcycle (`configs/detector.yaml`).
- **Alternatives:** yolo26n and yolo26s (FP32 or FP16); yolo26m FP32. Larger models (l/x) were not benchmarked.
- **Why:** measured on the lab PC (docs/metrics.md, 2026-10-30). On the 4-class COCO val, m FP16 has mAP50-95 0.527, against 0.486 for s and 0.402 for n. Bicycle (+0.04 over s) and car (+0.05) matter for the "bike moved" and vehicle rules. It costs 5.4 ms p50 per frame against 4.9 ms for s, because n and s are overhead-bound at batch 1. It runs at 182.7 FPS and uses 266 MB of process VRAM, far below the 5 GB runtime budget. Live on the fake camera, it processed every frame of a 30 fps stream. FP16 gave the same mAP as FP32 (0.527 for both), with 34% less inference time and 74 MB less VRAM.
- **Trade-offs / revisit if:** the laptop RTX 4060 hasn't been measured yet. With 4+ cameras plus face/ReID/pose on the same GPU, per-frame time could matter more, so fall back to yolo26s FP16 (−0.041 mAP) if the full pipeline can't keep up. In phase 9, TensorRT FP16 should cut the overhead that currently makes n and s equally fast. COCO mAP is not CCTV night accuracy; phase 8 fine-tuning re-evaluates this.
