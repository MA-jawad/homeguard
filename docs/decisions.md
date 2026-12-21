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

### 2026-10-30: Tracker = ByteTrack from Roboflow's `trackers` package

- **Choice:** ByteTrack (`trackers.ByteTrackTracker`, trackers 2.6.1) behind our own `homeguard.vision.track.Tracker`. It takes and returns `supervision.Detections` and passes on only confirmed tracks.
- **Alternatives:** our greedy IoU baseline (no motion model); SORT (Kalman + Hungarian, confident boxes only); DeepSORT / StrongSORT / BoT-SORT (add an appearance ReID network and/or camera-motion compensation); OC-SORT (better for non-linear motion). All except DeepSORT/StrongSORT are in the same `trackers` package, so they are cheap to compare later.
- **Why:** measured on MOT17 train with our yolo26m detections (docs/metrics.md, 2026-10-30), ByteTrack beat the IoU baseline everywhere. Static cameras: HOTA 36.9 vs 31.0, IDF1 40.4 vs 30.5, 106 vs 189 ID switches. Moving cameras: 250 vs 622 ID switches. It needs no extra network, so no extra VRAM, and it costs 0.4 ms per frame on CPU. Its low-confidence second stage is worth +4.5 HOTA on static cameras, which matters for people half-hidden behind gates and cars. Appearance-based re-identification is planned anyway as a separate step (OSNet, phase 5), so I don't need it inside the tracker now.
- **Note:** CLAUDE.md says "ByteTrack via supervision". supervision 0.31 no longer has `sv.ByteTrack`; Roboflow moved it into the `trackers` package. Same authors, same `sv.Detections` interface.
- **Trade-offs / revisit if:** ByteTrack uses only box motion and overlap, so two people crossing paths can swap IDs. If home tests show many swaps, try BoT-SORT (appearance + camera-motion compensation) or feed OSNet features in phase 5.

### 2026-10-30: ByteTrack settings

- **Choice** (`configs/tracker.yaml`): activation 0.5, high/low split 0.5, low floor 0.1 (the detector runs at conf 0.1 when it feeds the tracker), lost-track buffer 30 frames (1 s at 30 fps), minimum IoU 0.2, 2 consecutive matches to confirm an ID.
- **Alternatives tested:** no low-confidence stage, buffer 10 and 90. Not tested: other activation and split thresholds (the ByteTrack paper uses 0.6 for "high" and 0.1 for "low").
- **Why:** keeping the low stage was clearly better (above). The buffer made no measurable difference on MOT17 (±0.2 on every metric), so 30 stays as the middle value. 2-frame confirmation hides one-frame false detections from the rule engine. The tracking path uses detector conf 0.1, unlike detector.yaml's 0.35, because ByteTrack can only rescue low-score boxes it receives. Only confirmed tracks reach the rules, so this doesn't add false alarms by itself.
- **Trade-offs / revisit if:** all of this was chosen on MOT17 train (no held-out split) and on street scenes. Re-check the buffer on home footage, where a person can stay hidden behind a parked car for several seconds.

### 2026-10-30: Tracking evaluation = TrackEval on MOT17 train, our own detections

- **Choice:** the `trackeval` PyPI package (1.3.0, a packaged fork of the official TrackEval, github.com/kovalp/TrackEval) for HOTA, IDF1, MOTA and ID switches. MOT17 train, 7 sequences, scored separately for static cameras (02, 04, 09) and moving cameras (05, 10, 11, 13). The detections are our own YOLO26 boxes, cached per model and input size.
- **Alternatives:** py-motmetrics (no HOTA); MOT17's public DPM/FRCNN/SDP detections; MOT20 (very crowded); a home video I would label myself.
- **Why:** TrackEval is the reference implementation used by the MOTChallenge leaderboard, and it installed cleanly with `uv add`. Using our own detector measures the system as it will run. Static sequences are closest to a fixed CCTV camera. Caching detections makes each tracker experiment take seconds, not minutes.
- **Trade-offs / revisit if:** the scores aren't comparable to published leaderboard numbers (different detector, train split, our imgsz 640). MOT17 is crowded street footage, while a home has 1–5 people.

### 2026-10-30: Process every 2nd frame is acceptable for static cameras

- **Choice:** keep `--stride` as an option. Use stride 1 by default, and stride 2 when the laptop needs room for more cameras.
- **Why:** on static MOT17 sequences, stride 2 cost only 0.2 HOTA and 0.6 IDF1 while halving detector load. On moving cameras it cost 1.5 HOTA and more ID switches. Home cameras are fixed.
- **Trade-offs / revisit if:** fast events (someone running past a gate) get half as many frames for the behaviour classifier in phase 8.

### 2026-10-30: Detector input size 1280 is a candidate, not adopted yet

- **Observation:** with yolo26m at imgsz 1280, static MOT17 tracking went from HOTA 36.9 to 49.3 and MOTA from 29.4 to 48.7, because far-away small people are detected. Detector time went from 5.6 to 15.4 ms per frame.
- **Decision:** keep imgsz 640 in `detector.yaml` for now. Decide per camera in phase 9 from the laptop's measured budget; VRAM at 1280 hasn't been measured yet. A wide-angle gate/driveway camera is the most likely to need 1280.

### 2026-11-01: Face models = InsightFace buffalo_l (SCRFD-10G + ArcFace R50), run with ONNX Runtime

- **Choice:** InsightFace's buffalo_l pack: SCRFD-10G for detection and 5 landmarks, ArcFace ResNet-50 trained on WebFace600K for 512-d embeddings. Run as ONNX with onnxruntime-gpu 1.31.1. We create the ORT sessions ourselves and reuse only InsightFace's SCRFD decoding and alignment template (`insightface` 2.1).
- **Alternatives:** buffalo_s (SCRFD-500M + MobileFaceNet), dlib / face_recognition, FaceNet, AdaFace / MagFace, other detectors (RetinaFace, YuNet, MediaPipe).
- **Why:** measured on LFW (docs/metrics.md, 2026-11-01). buffalo_l gets 99.65 % official 10-fold accuracy and TAR 0.99868 at FAR 1e-5. buffalo_s gets 99.33 % and 0.99529, so 3.5× more misses at the strict threshold we use. buffalo_l costs 9.1 + 4.0 ms per face and 566 MB VRAM (buffalo_s: 4.1 + 0.8 ms, 206 MB). Faces run only on the door camera, so the extra time is affordable.
- **Licence:** InsightFace's pretrained weights are for non-commercial research only. HomeGuard is personal and non-commercial; a product would need other weights.
- **Trade-offs / revisit if:** CCTV faces turn out much harder than LFW (low resolution, IR). Then try AdaFace/MagFace, which are trained for low-quality faces. buffalo_s stays the fallback if the laptop is short on time or VRAM.

### 2026-11-01: onnxruntime-gpu packaging on CUDA 13

- **Choice:** a uv `override-dependencies` entry stops insightface's dependency on the CPU `onnxruntime` from installing. `nvidia-curand` (CUDA 13) was added, and `face.py` preloads CUDA/cuDNN from torch's `nvidia/cu13` and `nvidia/cudnn` wheel folders before creating sessions. If the CUDA provider still fails, the session falls back to CPU and logs a warning.
- **Why:** both ORT packages install the same `onnxruntime` module, and the CPU one overwrote the GPU build (only CPU providers were listed). ORT 1.31 needs CUDA 13 + cuDNN 9. torch's wheels already ship them, except cuRAND, but ORT's own `preload_dlls()` only searches the CUDA 12 folder layout. This avoids a system CUDA install on the shared lab PC and works the same on the laptop.
- **Measured:** ArcFace R50 on CUDA 4.0 ms vs about 23 ms on CPU (rough check, 2026-11-01).

### 2026-11-01: One face per ArcFace call (no batching)

- **Choice:** `FaceAnalyzer.embed` calls ArcFace once per face.
- **Why:** with ORT's CUDA provider, every call whose batch size differed from the previous call took ~45 ms instead of ~4 ms. This happened every time, not only the first, and it did not change with `arena_extend_strategy`, `cudnn_conv_algo_search` or `enable_mem_pattern`. Batched, embed p95 was 64 ms; one face per call it is 7.9 ms, at 566 vs 636 MB VRAM. A door camera sees 1–3 faces, so batching would gain little anyway.
- **Revisit:** in phase 9 with TensorRT, a fixed-size batch (pad to 4) may be faster.

### 2026-11-01: Match threshold 0.33 (FAR 1e-5 on LFW)

- **Choice:** cosine ≥ 0.33 = same person (`configs/face.yaml`).
- **Alternatives:** 0.270 (FAR 1e-4), 0.208 (FAR 1e-3), or the official-protocol accuracy-optimal threshold (mean 0.255).
- **Why:** a false accept is the dangerous error at home: an intruder treated as family gets no alert. A false reject only means an "unknown person" alert. On LFW all pairs, moving from FAR 1e-4 to 1e-5 costs 0.03 % TAR (0.99900 → 0.99868). With N enrolled people, every comparison is a chance for a false accept, so a per-comparison FAR around 1e-5 keeps the per-face rate near 1e-4 for 10 people.
- **Trade-offs / revisit if:** LFW is press photos. CCTV faces score lower for the same person (degradation: mean genuine score 0.67 → 0.59 at 24 px), so 0.33 will miss more at home. Re-check with my own face on the door camera before the home deployment, and match a track on its best few frames, not on one.

### 2026-11-01: Quality gate thresholds from measurements

- **Choice** (`configs/face.yaml`): face box ≥ 32 px, SCRFD score ≥ 0.6, sharpness (variance of the Laplacian on the aligned crop) ≥ 15, |yaw| ≤ 0.7, |pitch| ≤ 0.6, with yaw and pitch estimated from the 5 landmarks.
- **Alternatives:** the first guesses (40 px, sharpness 30, yaw/pitch 0.45); a learned quality model (SER-FIQ, CR-FIQA, MagFace's feature norm); a 3D head-pose model (InsightFace's 1k3d68).
- **Why:** degrading one image per LFW pair gave TAR at 0.33 of 0.989 at 32 px, 0.982 at 24 px, 0.932 at 16 px and 0.70 at 12 px. Blur σ 2 / 3 / 4 gave median sharpness 17.9 / 8.8 / 5.9 and TAR 0.985 / 0.962 / 0.876. The cut-offs sit just before TAR falls fast. The first yaw/pitch limits rejected 20 % of clean LFW, yet genuine scores did not drop with yaw (0.673 at 0–0.15, 0.676 at 0.45–0.6). So the limits moved to about LFW's 99th percentile, the edge of what the data covers. The final gate passes 95.4 % of LFW. Rule-based checks need no extra model, and each one is easy to explain.
- **Trade-offs / revisit if:** the landmark-based pose is a rough proxy. LFW has few profiles, low-light faces or masks, so the gate is untested on those; re-check on home footage. Rejecting a face is cheap because a track offers many more frames.

### 2026-11-01: Enrolment design and privacy guard

- **Choice:** a person's template is the normalised mean of ≥ 3 good embeddings. Each enrolment photo must contain exactly one face, pass the gate, and agree with the mean of the others (cosine ≥ 0.33). The gallery is an `.npz` saved with chmod 600 under `~/hg-data/private/`. `FaceGallery.save()` refuses any path inside the repo, and `scripts/enrol_face.py` refuses to run unless `HG_PRIVATE_MACHINE=1`.
- **Alternatives:** keep every embedding and take the max (more robust to pose, but more storage, and one bad photo can match strangers); a vector database (pointless for under 20 people).
- **Why:** a wrong template causes wrong answers for months, so enrolment is strict. The mean cancels per-photo noise. The guards turn the CLAUDE.md privacy rule (no face data on the shared lab PC, nothing biometric in Git) into code, not just a habit. Nobody is enrolled; tests use random vectors.

### 2026-11-01: torchreid from the official GitHub repo, not PyPI

- **Choice:** `torchreid @ git+https://github.com/KaiyangZhou/deep-person-reid@f8cd150` (1.4.0, Jan 2026), with its undeclared build dependencies listed under `[tool.uv.extra-build-dependencies]`.
- **Alternatives:** PyPI `torchreid` 0.2.5; copying only OSNet's model file into the repo.
- **Why:** the PyPI package is a 2022 third-party repackaging (uploaded by `kadirnar`, not the author) and fails on import (`No module named 'gdown'`). The official repo is maintained by OSNet's author. Its `setup.py` executes the package's `__init__` to read the version, which imports torch, tensorboard, gdown and more, so they must exist at build time. Pinning the commit keeps the build reproducible. Copying the model file would have been lighter but would lose `evaluate_rank` (Cython) and the weight loader.
- **Cost:** it pulls in dev tools we don't use (flake8, yapf, isort 4.3.21, tb-nightly). Acceptable in the dev environment; trim in the phase 9 Docker image if needed.

### 2026-11-01: ReID data and weights: Market-1501 for testing, MSMT17-trained OSNet, no DukeMTMC

- **Choice:** evaluate on Market-1501. Use OSNet weights trained on MSMT17 (the author's Hugging Face repo), so the Market numbers are cross-domain. Market-1501 comes from a Hugging Face mirror, verified by SHA-256 and the published image counts.
- **Alternatives:** Market-trained weights (same-domain; torchreid's model zoo lists about 94 % Rank-1 for osnet_x1_0, not measured by us, but such numbers would overstate how a home camera will do); DukeMTMC-reID (withdrawn by its authors over privacy, never used); fine-tuning on Market's train split (not done yet).
- **Why:** home cameras are a new domain for any public model. A cross-domain test predicts that better than the usual same-dataset score. Our result (70.0 / 43.3) matches the OSNet-AIN paper's MSMT17 → Market figure (70.1 / 43.3), which also checks the pipeline. Market-1501's original host and torchreid's link are offline.
- **Trade-offs / revisit if:** MSMT17 itself is distributed only on request by its authors; we use weights trained on it, not its images. Market-1501 images are used only on the lab PC for evaluation, plus a few thumbnails in docs/images, as is common in papers.

### 2026-11-01: OSNet-AIN x1.0 in FP16, no flip

- **Choice:** `osnet_ain_x1_0`, FP16, 256×128, batch up to 32, no test-time flip (`configs/reid.yaml`).
- **Alternatives:** osnet_x1_0 (66.3 / 40.0), osnet_x0_25 (60.1 / 33.7, 194 MB vs 364 MB), FP32, flip averaging.
- **Why:** best cross-domain accuracy (Rank-1 70.0, mAP 43.3) at the same cost as osnet_x1_0 (~1.2 ms per crop at batch 8). Its instance normalisation was designed for new domains, which is exactly the home case. FP16 gives the same accuracy as FP32 (70.0 vs 70.0 Rank-1) at half the time. Flip adds only +0.5 Rank-1 and doubles the time.
- **Revisit if:** the laptop runs short on VRAM; osnet_x0_25 saves 170 MB for −10 Rank-1.

### 2026-11-01: Identity fusion: face names a track, body carries the name for the same day

- **Choice** (`vision/identity.py`, `configs/identity.yaml`):
  - 2 agreeing face matches name a door track (KNOWN). Its body crops go into a same-day gallery.
  - Tracks elsewhere compare their **average** embedding (≥ 3 crops) with each person's same-day template. PROBABLE needs cosine ≥ **0.80** and a lead of ≥ **0.05** over the next person; otherwise the track is UNKNOWN or AMBIGUOUS.
  - Face beats body. Different face names on one track → CONFLICT. The same name on two non-overlapping cameras at the same moment → CONFLICT for the weaker match.
  - Galleries clear at 04:00. A presence hook (Wi-Fi later) can downgrade a match to AMBIGUOUS when that person is away.
- **Alternatives:** matching body crops one by one (TAR only 0.38 at FAR 1e-3 per pair); a long-lived body gallery (clothes change daily); per-person max-score instead of the mean template; letting body evidence override faces.
- **Why:** measured in a Market-1501 simulation (docs/metrics.md). Thresholds were chosen on even ids under a rule fixed before the run (≤ 2 % strangers named, ≤ 2 % wrong names). On held-out ids: 73 % of family tracks named correctly, 0.2 % wrongly, 0.8 % of strangers given a family name. Averaging a track and comparing with only today's few people makes the problem much easier than Market's 750-person gallery. When unsure, the status is UNKNOWN or AMBIGUOUS, so the failure is a false alarm, not a missed intruder.
- **Trade-offs / revisit if:** about 1 in 4 family tracks stays unnamed (e.g. seen from behind at the door, from the front later). The stranger rate grows with the number of people in the day's gallery (2.0 % with 8). Thresholds come from Market's outdoor summer scenes; re-check on home footage, and at night under IR, where colour disappears.

### 2026-11-01: Event engine as pure logic with one debounce/cooldown state machine

- **Choice** (`src/homeguard/events/`, `configs/zones.yaml`, `configs/rules.yaml`):
  - Rules are data: zone intrusion, line crossing with direction, loitering, object (bike) moved/gone, camera offline, camera covered, camera moved.
  - Each rule has one `Trigger` per (rule, camera, object), with `debounce_s`, `grace_s` and `cooldown_s`.
  - The engine receives tracks (class, box, known-or-not from Phase 5) and camera health with timestamps, and returns events. It has no I/O.
- **Alternatives:** hard-coded `if` statements per alert; a general rules library or a complex event processing (CEP) system; per-rule timers without a shared state machine.
- **Why:**
  - One small state machine (IDLE → PENDING → FIRED → CLEARED) covers "must last N seconds", "ignore short gaps" and "don't repeat for M minutes". The loitering time is simply its debounce.
  - Pure functions of (observations, time) can be unit-tested with made-up tracks and clocks: 25 tests, at least one per rule.
  - Zones are in normalised coordinates, and a track's position is the bottom centre of its box (its feet or wheels, which touch the ground the zone is drawn on).
  - Line direction is defined "as seen on screen" (image y grows downward; the sign of the cross product is flipped for that), and a crossing must pass between the segment's end points.
- **Bike moved:** a bicycle or motorcycle that stayed still for `settle_s` is "parked". It alerts if it then moves more than `min_move`, or vanishes after an unknown person was near it, unless a known person was on that camera within `known_person_window_s` (the owner taking it). Hidden with nobody near: no alert.
- **Tamper:**
  - Covered: a very dark or featureless small grey frame (mean < 15 or Laplacian variance < 20) for 5 s.
  - Moved: the Canny edge map of the normal view vs now, with 2 px slack, **corrected for chance** ((raw − chance) / (1 − chance)). On a busy synthetic scene, raw overlap was 0.58 even for a different view; corrected, a different view scores 0.19, a 25 % shift 0.15, and the same view at half brightness 0.84. Alert below 0.35 for 10 s. The reference refreshes every 10 min while the view matches (score ≥ 0.8).
  - Offline: `CameraReader.frame_age()` > 10 s, with a "back to normal" event on recovery.
- **Trade-offs / revisit if:**
  - All thresholds are set from synthetic tests and the rule logic. None is measured on real home cameras yet. A 10 % nudge of the camera (score 0.44) is not detected.
  - Night without IR looks "dark", which could read as covered: check on the real cameras and raise `dark_brightness` or use a night-only rule if needed.
  - A real home needs its zones and lines redrawn, and the example geometry on the `replay` camera is only for tests and demos.

### 2026-11-01: Alert severity: body ReID may silence only LOW-risk alerts

- **Choice:** every rule in `configs/rules.yaml` has `severity: low | high`.
  - **Low** (daytime zone entry, daytime gate entry, loitering): a person named by face **or** same-day body ReID silences it (`ignore_known`).
  - **High** (night intrusion, night gate entry into the house, bike moved/gone, camera offline/covered/moved, and later climbing/crouching): only a **fresh face match on that same track**, within `fresh_face_s` = 120 s, can silence it. Body ReID never can.
  - Tamper/offline rules must be high; the config loader refuses otherwise. `TrackObs.trusted()` holds the policy in one place, and it also decides who counts as "a known person nearby" for the bike rule.
- **Alternatives:** one rule for all alerts (any known identity silences everything); never silencing anything (every family movement alerts, so people start ignoring alerts); a per-alert confidence score instead of two classes.
- **Why:** in the Market-1501 simulation (docs/metrics.md), body ReID gave a stranger a family name in **0.8 % of tracks with 4 family members and 2.0 % with 8**. For a daytime "someone in the driveway" alert, a 2 % chance of silencing a stranger is an acceptable price for not alerting on family every few minutes. For a break-in, a missed alert costs too much, and a stranger in the same clothes as a family member is exactly the case to worry about. A face match is about 1000× stricter (LFW: FAR 1e-5 at threshold 0.33), and "fresh" means the face was seen within 2 minutes on this track, not inherited through a body match on another camera.
- **Trade-offs:** family members walking in the garden at night will cause high alerts unless they pass the door camera within 2 minutes. At home, tune the night hours, or add a "family home" switch (Wi-Fi presence) that changes notification behaviour, not the rule severity. Tests: `tests/test_events.py` (severity section).

### 2026-11-01: One process for all cameras, shared models

- **Choice:** `python -m homeguard.main` runs every camera in one process: one reader thread per camera, one main loop, and one copy of each model (YOLO, face, OSNet). Per-camera state is only the tracker. The identity resolver and the rule engine are shared.
- **Alternatives:** one process per camera (measured); a process per model with queues between them; batching frames from all cameras into one detector call (not built yet).
- **Why:** measured with 4 public 1080p/720p fake cameras (docs/metrics.md, 2026-11-01):
  - **Shared:** 870 MB VRAM and 230 % CPU, about 14 fps per camera, latency p50 26–48 ms.
  - **Per camera:** 105 fps total, but 1686 MB VRAM and 485 % CPU.
  - The deciding point is **identity**: the door camera's face matches fill the same-day body gallery that every other camera reads, and the "same person in two places" check needs all cameras. In one process this is a shared Python object. Separate processes would need a shared store and messaging, which adds latency, failure modes and code to explain.
  - 14 fps per static camera is enough: Phase 3 showed half the frame rate costs 0.2 HOTA on static scenes. The latest-frame reader means a slow loop skips frames instead of falling behind (latency stays ~30–50 ms).
- **Revisit if:** more cameras or the laptop drop below ~10 fps per camera. The first fix is batching all cameras' frames into one YOLO call (one GPU call instead of four), then TensorRT (phase 9), before splitting processes.

### 2026-11-01: Line hysteresis and spatial dedupe against flickering events

- **Choice:**
  - Line crossings compare two positions that are both more than `line_margin` (0.02 of the frame) from the line.
  - Zone entry and loitering do not fire again within `dedupe_s` (10 s) and `dedupe_dist` (0.05) of an earlier firing of the same rule on that camera, even for a new track id.
  - Line crossings are **not** deduplicated: two people crossing at the same doorway seconds apart are two events (tested).
- **Alternatives:** a per-zone cooldown (merges different people too); smoothing the anchor over several frames (adds latency); requiring N frames on the new side; re-linking new tracks to lost ones with OSNet embeddings (better, more work, planned).
- **Why:** in the MOT17 replay test (docs/metrics.md), a track standing on a line fired up/down/up/down within 0.4 s, and a reflection re-detected under new ids fired 7 zone entries. Hysteresis also removed a real bug: whole-pixel positions landing exactly on the line were never counted as crossing. On the held-out MOT17-02 (zones fixed before the change), precision rose from 56 to 60 % with recall about the same (80 → 82 %).
- **Trade-offs:** a person who steps 1–2 % past a line and back is not counted. Dedupe can merge two different people entering at the same spot within 10 s. The remaining false entries (~2 in 5 events) come mostly from tracker ID switches during occlusion.

### 2026-11-01: Storage: SQLite + SQLAlchemy, embeddings encrypted with Fernet

- **Choice** (`src/homeguard/storage/`, `configs/storage.yaml`):
  - SQLite file under `~/hg-data/db/` through SQLAlchemy 2.0 ORM, with tables cameras, persons, guests (with `expires_at`), embeddings, events and visits.
  - Embeddings are stored only as Fernet tokens (AES-128-CBC + HMAC-SHA256), with the key `HG_EMBEDDING_KEY` from `.env`. Without a key, storing or reading embeddings raises an error; there is no plaintext fallback.
- **Alternatives:** Postgres now (a server to run; planned in Docker for phase 9, and the ORM makes it a URL change); the `.npz` gallery from Phase 4 (no expiry, no history); full-disk encryption only (doesn't protect a copied database file); SQLCipher for the whole database (an extra native dependency; events and paths are less sensitive than biometric vectors).
- **Why:** a face embedding is biometric data: it identifies a person and can't be changed like a password. Encrypting it at the field level means a leaked database file or backup is useless without the key, and Fernet's authentication tag rejects a wrong key instead of returning garbage (tested). Guests are a person plus a pass with an expiry: an expired guest drops out of the gallery at once and is deleted with their embeddings by `remove_expired_guests`. Embeddings of an unknown person (kept so the owner can say "allow as guest") are "pending" and purged after `pending_embedding_days` (2).
- **Clips and retention:** a 5 s ring buffer per camera (10 fps, ≤ 1280 px) plus 5 s after the event, encoded to H.264 MP4 in a background thread. Snapshots and clips are deleted after 14 days, or oldest-first above 20 GB.

### 2026-11-01: Consent and India's DPDP Act (not legal advice)

- **Context:** the Digital Personal Data Protection Act, 2023 governs digital personal data in India. As I read it, it does not apply to personal data processed by an individual for a personal or domestic purpose (Section 3(c)(i)), which is what a home camera is. It has no special "sensitive data" category, but biometrics are clearly personal data.
- **What HomeGuard does anyway** (the Act's principles are good engineering):
  - **Notice and consent:** each person gets a `consent_note` (who agreed, when). Family members are asked before enrolment, and guests are added only by the owner after seeing them, with an expiry.
  - **Purpose limitation:** embeddings are used only for recognition at home, never shared or sent out.
  - **Data minimisation:** body embeddings for one day only; guest data deleted when the pass expires; an unknown person's vectors purged after 2 days unless the owner decides.
  - **Storage limitation:** media retention of 14 days / 20 GB.
  - **Security:** encrypted embeddings, secrets only in `.env`, and nothing biometric on the shared lab PC (only synthetic or public data there).
  - **Erasure:** removing a person deletes their embeddings (cascade).
- **Open points:** cameras that see the street or a neighbour's gate capture people who never agreed, so point cameras at our own property and mask public areas. If HomeGuard were ever offered to others as a product, the domestic exemption would not cover it: check the Act and its Rules as notified then.

### 2026-11-01: Hardware profiles instead of one target machine

- **Choice:** `runtime/hardware.py` probes the machine. The first matching profile in `configs/profiles.yaml` sets the detector model, size, precision and backend, the frame skip and a camera limit, and the reasons are logged and shown by `homeguard doctor`.
  - Backends are Ultralytics exports, built once per machine and cached in `~/hg-data/weights/exports/`.
  - Ultralytics' runtime auto-install is disabled; optional backends are uv extras (`tensorrt`, `openvino` with `nncf`).
- **Profile settings, from the benchmark (docs/metrics.md, Runtime profiles):**
  - **NVIDIA:** yolo26m FP16, TensorRT if installed, else PyTorch. TensorRT FP16 has the same mAP (0.553 vs 0.550) and is 15 % faster. **INT8 is not used:** −0.053 mAP and more VRAM.
  - **CPU:** OpenVINO yolo26s FP32 (0.498 mAP, 14.6 ms on 4 cores here), frame skip 3, 2 cameras. OpenVINO is about 2× faster than ONNX Runtime at the same accuracy. ONNX Runtime yolo26n is the fallback (any CPU, no extra install).
  - **Apple:** PyTorch MPS, yolo26s. Untested: no Mac available.
- **TensorRT 10.16, not 11:** Ultralytics' TensorRT 11 export path needs NVIDIA ModelOpt, which pins its own onnxruntime-gpu and could clash with ours. TensorRT 10 still has the FP16/INT8 builder flags.
- **Caveat:** the benchmark CPU has AMX, so OpenVINO runs "FP32" in bf16 and INT8 brought no speed-up. On CPUs without AMX, INT8 may be worth enabling (`int8: true`); a user can switch it in the profile.
- **Revisit if:** benchmarks on real home machines (laptop, mini PC, Raspberry Pi-class hardware) disagree. Add profiles for them rather than changing these.

### 2026-11-03: Keep the default detector; ExDark-only fine-tune rejected

- **Choice:** YOLO26m (COCO) stays the default for day and night.
- **Why:** under the rule fixed before training (night must improve and day may drop ≤ 0.01 mAP50-95), the ExDark fine-tune failed. Night went 0.432 → 0.494, but day (COCO val, 4 classes) fell 0.527 → 0.223. It forgot daytime scenes.
- **Next:** mix day and night data (COCO train2017 as replay, about 19 GB), fewer epochs, and select the checkpoint on day + night together. Weights trained on ExDark are non-commercial (docs/licenses.md).

### 2026-11-03: Fight detections go to a review list

- **Choice:** the fight rule creates a `review` event (stored, shown in the dashboard and the daily summary, no push alert). It escalates to a HIGH alert only if the same pair keeps a high score for 5 s with one of them in a home zone.
- **Why:** the fight model is weak (CV F1 0.687) and fires on people walking close together (48 % of windows on MOT17-10). Under the policy, normal footage gave 0 reviews and 0 alerts in 274 s. Recall on real fights under the 2 s / 5 s persistence is not measured yet (public clips are about 2 s long). Staged recordings (`docs/recording_guide.md`) or RWF-2000 are needed.

### 2026-11-03: Reliability: background writer, Telegram outbox, re-linking; batching off

- **Background writer:** one thread, a bounded FIFO queue (512), drops counted rather than blocking. Busy-camera p95 254 → 116 ms.
- **Outbox in SQLite:** backoff 5 s → 15 min with jitter, in-order delivery, give up after 24 h. 0 of 60 alerts lost in a simulated 5-minute outage with a restart, vs 30 lost before.
- **Re-linking by predicted position and size:** ID switches −13 % (static) / −14 % (moving). OSNet appearance added nothing at 24× the cost, so position is the default.
- **Batched detection across cameras: off.** It was measured slower: 8.05 vs 8.54 fps per camera, and +240 MB VRAM.

### 2026-11-03: Night detector, second try: plan and keep rule (fixed before training)

- **Plan:** fine-tune YOLO26m on a **day + night mix** (`training/prepare_night_mix.py`, `training/finetune_night_mix.py`):
  - ExDark train (3,000) with **all 12 ExDark classes** labelled under their COCO ids (the first try dropped 8 of them, so buses, dogs and chairs in the dark were taught as background);
  - 3,000 random **COCO train2017** images containing a person / bicycle / car / motorcycle, with all 80 classes labelled (seed 0), so daylight stays in training. Downloaded one by one (~0.5 GB) instead of the 18 GB zip;
  - backbone frozen (10 layers), AdamW **lr 0.0002** (was 0.001), **10 epochs** (was 30);
  - checkpoint chosen on **day + night validation** (ExDark val + 500 other COCO *train* images), never on a test set.
- **Keep rule (unchanged):** replace the default only if ExDark **test** mAP50-95 (4 classes) improves **and** COCO **val2017** mAP50-95 (4 classes, 5,000 images) drops by ≤ 0.01.

### 2026-11-03: Gating and batching ReID and pose; whole-frame pose stays

- **ReID:** `reid_schedule: adaptive`. Undecided tracks (pending or ambiguous) are embedded every 2nd frame, decided ones every 15th; door tracks named by face stay fast because they build today's gallery. All cameras' crops go through OSNet in one call.
  - Alternative: the old fixed "every 5th frame for every track", kept as `reid_schedule: fixed`. It spent ~9 ms per camera frame on tracks already decided.
- **Pose gating follows the rules, not just the zones.** Pose runs only when the action monitor takes a 10 fps sample, and only for people some active skeleton rule can use: a camera-wide rule means everybody, a zone rule means people at that zone, vandalism means people near a parked vehicle.
  - Rejected: "only people in any zone". It changed which pair the camera-wide fight model sees and produced a new false review on MOT17-04.
  - Consequence: with the shipped camera-wide fight/fall/climb/run rules, gating by place saves little. Users who bind those rules to zones get the saving.
- **Whole-frame pose, not crops.** Crops batched across cameras were measured slower whenever more than ~2 people need a skeleton (~1 ms per crop even with TensorRT vs ~5 ms per whole frame). Kept as `pose_mode: crops`.
- **One round for all cameras when ReID or pose is on:** fps +32 % (PyTorch) / +77 % (TensorRT) on the clean re-run, slowest-camera p95 lower. The cost is that the first camera's latency rises to the round time (~110 ms / ~85 ms p50). Accepted, because alerts need debounce of 0.5–5 s anyway. Without ReID/pose (CPU profiles) cameras are handled one by one.
- **Pose and OSNet follow the detector's backend** (TensorRT / OpenVINO / ONNX). The OSNet TensorRT engine keeps its instance-norm layers in FP32: plain FP16 crashed (CUDA error 720) in TensorRT 10.16 on this GPU.

### 2026-11-03: Keep the default detector; day + night mix also rejected

- **Choice:** YOLO26m (COCO) stays the default for day and night. Under the unchanged rule, the mix fine-tune failed: night 0.432 → 0.553 (+0.120), day 0.527 → 0.479 (−0.048, limit −0.01).
- **Why not loosen the rule or tune again:** the rule was fixed before training, and a third try picked after seeing test results would start fitting the test sets.
- **Alternatives for later (owner's call, not done):** a separate night model loaded only during night hours avoids the day loss, but it costs a second model, inherits ExDark's non-commercial terms, and needs real night footage to judge. More replay data (full COCO train) may also close the gap.

### 2026-11-06: Recovery from a hard kill: atomic files, start-up clean-up, at-least-once alerts

- **Choice:** files that must be whole (clips, snapshots, `zones.yaml`, ONNX and TensorRT exports) are written to `<name>.part.<ext>`, fsynced and renamed (`storage/atomic.py`). At start-up, `homeguard run` deletes leftover `.part` files, clears event paths to media that never appeared, and cuts a torn last line from `events.jsonl`.
- **Alternatives:** check every file at start-up (slow, and a truncated MP4 is hard to tell from a short one); a job journal for clips (more code for a few seconds of video).
- **Alert delivery stays at-least-once:** exactly-once is not possible without Telegram's help, and a repeated alert is better than a lost one.
- **Alerts older than 24 h are not sent after a restart** (marked failed, kept in the database): a three-day-old "person at the gate" is noise.
- **Not changed:** events still pass through the in-memory writer queue. Writing them synchronously would bring back the camera-loop latency removed on 2026-11-03 (busy p95 254 → 116 ms). The risk is losing queued events in a kill; none were lost in 441.

### 2026-11-06: Notification policy: HIGH instant, LOW digest, REVIEW dashboard

- **Choice:** one table in `events/policy.py`. An unknown severity counts as HIGH, so a mistake is loud rather than silent. Everything is still stored and shown on the dashboard.
- **Why:** 53 notifications per hour on normal footage trains an owner to mute the app.
- **Fight is review-only.** This replaces the 2026-11-03 escalation to HIGH: both escalations on dev were false. The escalation code stays in the rule engine, but no shipped rule uses it.
- **Cost:** a daytime stranger in the driveway is no longer a ping. Night rules stay HIGH. Guest buttons come only with instant alerts.

### 2026-11-06: Crouch = head down, feet still, no seat; rules tuned on dev only

- **Choice:** compare with the track's last upright box, plus a seat map from the detector's chair / bench / couch classes (every 30 s; the map only grows). Leg checks apply only when the ankles are visible.
- **Alternatives:** leg geometry alone (failed: a seated person from a high camera looks the same); requiring visible ankles (rejected the real crouch); a trained classifier (too few real crouches to train on).
- **Rule of the batch:** split by day and camera before changing anything, freeze by commit, replay test once. Problems found on test were reported, not fixed: the false bike alert, seats the detector misses, and 0 of 2 recall. Fixing them needs fresh held-out footage.

### 2026-11-06: Fight pair limit 2.0 body heights

- **Choice:** the tightest limit that lost no public fight clip. 1.0 cut more false reviews but lost 8 of 111 detected fight clips.
- **Persistence stays 2 s:** longer cuts much more on dev, but public clips are too short to show what it does to real fights.

### 2026-11-06: Clip spool on disk during events only

- **Choice:** while an event records, frames (including the memory ring buffer) also go to `<media>/.spool` as JPEGs; a kill's clips are rebuilt at start-up. Normal clips still encode from memory.
- **Alternatives:** continuous segment recording per camera (constant disk writes and an ffmpeg per camera, for footage almost never used); streaming into one ffmpeg per event (dozens at once on a busy camera).
- **Why:** a kill lost 22 % of clips; now none in the test, under 0.4 s of footage each. Cost: 4–8 s more at a restart after a kill.

## 2026-11-08: seat scan = whole frame + 4 tiles at confidence 0.10
- **Choice:** `Detector.detect_seats` runs the detector on the frame and a 2 x 2 grid of overlapping crops (each 56 % of
  the frame), confidence 0.10, every 30 s per camera.
- **Alternatives:** larger input (1280 px): same gain on dev (89 % of sitting frames on a seat) but impossible with
  fixed-size TensorRT / ONNX exports; learning seats from where people sit still for long: would also learn the
  spot where a thief crouches at a lock for a minute, so a door could become a "seat".
- **Why:** a missed seat is the main cause of "sitting = crouching" false alerts. MEVA dev: 74 % -> 95 % of sitting
  frames on a seat, sit-as-crouch frames 91 -> 0, no change for the real squat or the bend-downs. Cost: 5 detector
  calls every 30 s per camera instead of 1 (~0.15 calls/s, negligible next to 10 fps).

## 2026-11-08: falls latch; parked bikes judged only in plain view
- **Fall:** a fall now stays on until the box is tall again, needs the head to come down 45 % of the standing height
  within 1 s and not onto a known seat. Before, the rule could never fire (fell() true ~1 s, debounce 2 s). The
  head-drop condition costs recall on CAUCAFall's high corner camera (held-out ablation, docs/metrics.md); kept,
  because without it GMDCSA-24 daily activities gave 2/81 false alarms (6/81 with the old seat map) and 0/81 with it.
- **Bike gone:** only unseen time with no person box over the parked spot counts toward gone_s. Alternative: a
  longer gone_s (would also delay real "carried off" alerts by the same amount, and still fail for a person who
  stands there longer).

## Furniture zones for the fall rule (2026-11-08, batch 3), fixed BEFORE any measurement

**Problem:** the shipped fall path (frozen rule OR GRU) fires on 7 of 20 synthetic slow lie-downs. Nobody lies down
slowly on a floor; they lie down on a bed or sofa. The rule path already ignores a drop onto a known chair, bench
or couch, but the GRU path had no such check, and beds were not scanned at all.

**Choice:** a fall whose body point is over a detected bed or couch is not alerted (`furniture: auto` on the fall rule,
the default); zones the user draws can be excluded too (`exclude_zones: [...]`), for furniture the detector misses.
`furniture: off` restores the old behaviour.
- Furniture = COCO bed (59) and couch (57), found by the seat scan that already runs every 30 s (same call, one more
  class, so no extra GPU work). Chairs and benches are NOT furniture here: collapsing in a chair can be real.
- Body point = mean of the hips (if both are seen with confidence >= 0.3), else 60 % down the box: the same point the
  seat check uses. Inside the furniture box with NO margin, so someone lying on the floor beside a bed still counts.
- Applies to both paths (rule and GRU) because the check sits in the rule engine, after the action monitor.

**Alternatives:** a learned "lying on furniture" classifier (no labelled data); a time-of-night rule (people nap by
day); the user drawing every bed by hand (the default should work without drawing).

**Known cost, accepted:** a fall ONTO a bed or sofa (fainting onto the sofa) is no longer alerted, and from a high
camera the floor right beside a bed can fall inside the bed's box. Measured on CAUCAFall (dev); GMDCSA-24 is checked
once with these settings, not tuned on.

## Night detection, attempt 3 (2026-11-08, batch 4), fixed BEFORE any training

**Rule (unchanged from tries 1-2):** a candidate passes only if mAP50-95 for person/bicycle/car/motorcycle on the
ExDark TEST split (night) rises AND mAP50-95 on 4-class COCO val2017 (day, 5,000 images) drops by at most 0.01.
Same evaluation as before: conf 0.001, 640 px, FP16, classes 0-3. Base: yolo26m.pt (0.432 night, 0.527 day).
**Splits (as before, prepare_night_mix.py, seed 0):** training = night_mix train (3,000 ExDark train + 3,000 COCO
train2017); selection only on ExDark val (1,800, "night val") and the 500 held-out COCO train2017 images ("day val").
ExDark test and COCO val2017 are each used ONCE per attempt, after its selection is final.
**Order:** a, then b, then c; the first that passes is kept and later attempts are not run.

- **(a) Head only:** freeze layers 0-22 of YOLO26m (24 modules: backbone 0-10, neck 11-22), train only the Detect
  head (layer 23); AdamW lr0 0.0001, lrf 0.1, 10 epochs, batch 16, seed 0, night_mix data. Checkpoint: the epoch
  chosen by rule (b)'s selection below (same per-epoch night/day val), so (a) and (b) differ only in what is trained.
- **(b) Fewer epochs, early stopping on the combined metric:** as try 2 (freeze backbone 0-9, lr0 0.0002, lrf 0.1)
  but 5 epochs, a checkpoint every epoch. Per epoch: night val and day val mAP50-95 (classes 0-3). Selection: the
  epoch with the highest night val among epochs whose day val is within 0.005 of the base model's day val; stop
  at the first epoch where day val is more than 0.01 below base (later epochs are not considered). If no epoch
  qualifies, the attempt fails without a test run.
- **(c) Separate night model, routed by brightness:** the default model by day, a night model when the frame is
  dark. Router: mean grey level of the frame (0-255), threshold chosen on val as the value that best separates
  night val (dark) from day val (bright) by accuracy. Night model: the candidate (try 1, try 2, (a), (b)) with the
  best night val mAP. System scores on the tests: every image goes to the model its brightness picks, predictions
  pooled, mAP50-95 computed by `training/night_eval.py` (checked against Ultralytics' own val on the default model).
  Shipped as an optional profile only if it passes; costs reported: extra VRAM, ms per frame.

## Multi-camera identity handover, measured on MEVID (2026-11-08, batch 4), protocol fixed BEFORE scoring

**Data:** MEVID test split (Kitware, WACV 2023; annotation layer on MEVA, published on MEVA's public bucket; MEVA is
CC BY 4.0, MEVID's own pages state no licence: evaluation only, docs/licenses.md). 54 people, 113 outfits, real
crops from MEVA's outdoor/indoor cameras. Ground-truth tracklets are used as tracks (our detector/tracker are not in
this test). Frame rate of the chips assumed to be MEVA's 30 fps (MEVID gives per-tracklet frame numbers only).
**System under test, frozen:** `IdentityResolver` with configs/identity.yaml (body_threshold 0.80, margin 0.05,
min_body_crops 3; chosen on Market-1501 in Phase 5), OSNet-AIN as in configs/reid.yaml, the live adaptive schedule
(10 fps processing; unsettled tracks embedded every 2nd frame, settled every 15th; crops under 64 px skipped).
Nothing is tuned on MEVID.
**Protocol:** one outfit = one person's clothes on one day. Per outfit, the "door" track = its tracklet with the
largest median crop height (the closest view). The door track is named (we give it the true name: "face succeeded"),
its body crops build the same-day gallery. Every tracklet of that outfit on ANOTHER camera is a query: correct name,
wrong name, or no name (unknown / ambiguous / pending), and the seconds from the query track's first frame to its
first name. Strangers: tracklets of people NOT in the gallery; any name on them is a wrong name.
- Setting H (home-like): a household of 4 random outfits of different people as the day's gallery; 200 random
  households (seed 0); queries = their other-camera tracklets + all tracklets of 20 random other people (strangers).
- Setting A (crowded): all test outfits of a pseudo-day in the gallery (outfit k of each person -> pseudo-day k), a
  stress test with ~50 enrolled people, far more than a home.
- Separately, face at the door: InsightFace (configs/face.yaml, frozen) on the door tracklet's crops, enrolled from
  MEVID's actor check-in photos, in memory only (nothing written to disk): how often the door track gets KNOWN.

### 2026-11-10: Accuracy detector: yolo26x, fine-tuned at 960 on COCO + CrowdHuman + MOT20, all 80 classes
- **Choice:** fully fine-tune yolo26x at imgsz 960, from the COCO weights, on COCO train2017 (all 80 classes, minus a 4 % val
  hold-out), CrowdHuman (visible person boxes) and MOT20 (CCTV-angle crowds). Splits and the ship rule were committed first
  (`configs/eval/accuracy_splits.yaml`, commit c8dced3).
- **Alternatives:** x@640 (best stock COCO, but MOT17 0.370 vs 0.410); x@1280 (best stock MOT17, +0.013 over 960, but ~1.8x the
  training time and COCO images are at most 640 px, so most of the data would only be upscaled); l@960 (half the cost, -0.004
  COCO / -0.010 MOT17 stock). Training only the 4 classes was rejected: the fall and crouch rules use the detector's chairs,
  couches, beds and benches (seat map), so a 4-class model would silently switch that off.
- **Why 960:** stock models lose COCO accuracy at 960 only because they never saw that scale; training at 960 should give back
  the COCO loss while keeping most of the gain on small CCTV people. Largest model that trains on 16 GB at that size (asked for).
- **Box style:** CrowdHuman gives full-body (incl. hidden parts), visible and head boxes. We use VISIBLE boxes, which is how COCO
  (~88 % of the images) draws people; mixing full-body boxes in would teach two conventions. MOT20/MOT17 boxes are full-body,
  but MOT20 is only ~2 % of the images. Cost: a person half hidden behind a car gets a box of the visible half, so the "feet"
  anchor for zones is the visible bottom.
- **Recipe (not searched):** MuSGD (YOLO26's default optimiser for long runs), lr0 0.002 (a fifth of the from-scratch value,
  since we start from converged weights), cosine to lrf 0.05, 1 warm-up epoch, up to 30 epochs (batch 4 so that ~6 GB stay free for evaluation jobs; ~9 img/s measured at batch 6), early stop after 6 epochs
  without val improvement, standard YOLO augmentation (mosaic, HSV, flip, scale 0.5) with mosaic off for the last 5 epochs.

### 2026-11-10: Accuracy batch data details (decided before training)
- **Pseudo-labels for person-only datasets:** CrowdHuman, MOT20 and NightOwls box people only. Their cars, bikes, chairs etc.
  get boxes from the stock yolo26x@960 at confidence >= 0.5 (people keep the human labels). Alternative: leave them
  unlabelled, which teaches the model that a car in a crowd photo is background. Cost: the stock model's mistakes at >= 0.5
  become training targets (few at that confidence; measured on val, not assumed).
- **ExDark with all 12 classes** (`prepare_exdark.py --all-classes`, at their COCO ids) for the night models, so chairs,
  tables, buses are not taught as background at night. Scoring stays on the 4 classes.
- **No empty COCO images:** the Hugging Face copy leaves out the 1,021 train2017 images with no annotation; every other
  image is byte-identical (checked on val). NightOwls frames without people (every 30th) are the only pure negatives.
- **Video backbones:** X3D would load through torch.hub, which runs code from GitHub; this machine's permission policy blocks
  that, so torchvision's MViT-v2-S (packaged weights) stands in as the efficient backbone next to VideoMAE and TimeSformer.

### 2026-11-10: Face pack for the accuracy profile: buffalo_l (not the larger antelopev2)
- **Choice:** keep buffalo_l. **Alternative:** antelopev2 (ArcFace R100, Glint360K), the largest public InsightFace pack.
- **Why:** same LFW accuracy and TAR at FAR 1e-5 on clean faces, but at equal false-accept rate it accepts far fewer genuine
  pairs once the face is small or blurred (16 px: 0.783 vs 0.932; blur σ 4: 0.648 vs 0.876), and costs 2-4x the time.
  "Strongest" on clean benchmarks is not strongest on CCTV faces. Both are non-commercial (InsightFace terms).

### 2026-11-10: Body ReID: the Market-1501 fine-tune is not shipped
- **Choice:** keep the public MSMT17 osnet_ain_x1_0 weights. **Alternative:** OSNet-AIN fine-tuned on Market-1501.
- **Why:** pre-registered rule: ship only if MEVID wrong-name rates do not rise. They rose (household 0.1 % -> 1.2 %,
  strangers 0.6 % -> 4.4 %) while correct names rose only 16 % -> 21.7 %. A wrong name can silence a LOW alert, so this
  trade is the wrong way round for a security camera. The in-domain Market gain (mAP 43.3 -> 77.4) does not carry over.
- **Gated data that would help:** MSMT17 (signed agreement, docs/data_requests.md). A RandPerson (synthetic) variant is
  still queued and is judged by the same rule.

### 2026-11-11: Video action models ship in the accuracy profile; rules and GRUs stay as the fallback
- **Choice:** in the `accuracy` / `accuracy_cuda` profiles, the fine-tuned whole-frame VideoMAE models (both trained with
  MEVA dev_labelled + HMDB-51 extra windows) replace the fight GRU and the fall rule-or-GRU, when their weight files
  exist. Everywhere else, and whenever the files or the `train` dependency group are missing, the explainable rule / GRU
  runs (`vision/video_actions.py`, `Pipeline.video`). Fight stays review-only; fall stays HIGH.
- **Why (pre-registered rule, dev only):** fight F1 0.687 (GRU) -> 0.844 at 0 alarms/h on MEVA dev (GRU: 4.5 review
  items/h); fall recall 32/50 -> 48/50 at 0 alarms/h on MEVA dev. The test splits are run once afterwards, reported either way.
- **Cost the rule did not cover:** the video fall model flags 4 of 50 CAUCAFall daily activities (the rule-or-GRU 0 of 50).
  It also needs ~2 extra VideoMAE passes per camera per second, and its weights are non-commercial (VideoMAE, HMDB is
  CC BY 4.0, CAUCAFall CC BY 4.0, MEVA CC BY 4.0).
- **How it runs:** as evaluated: 8 fps, 2 s windows every 0.5 s, fires on 2 consecutive windows >= 0.5, held 3 s so the
  rules' 2 s debounce passes. Whole-frame: it does not know WHICH person; the observation names the lowest person (fall)
  or the two largest (fight) so zones and snapshots still work.
- **x-pose in the accuracy profile:** with fight on video, x-pose's only measured cost (fight GRU +40 % reviews) is gone;
  its small gains on falls/kneeling remain (+0.087 OKS).

### 2026-11-14: Long trainings after the shutdown: own session, batch from free VRAM, room left for other users
- **What happened:** the lab PC was shut down on 2026-11-11 09:04 (orderly, in the system log) and stayed off for most
  of three days. The detector lost the hour it had spent in epoch 3; a ReID run lost 3 epochs because it only saved
  every 5th.
- **Choice 1, start-up:** `training/start_background.py` starts each queue in its own session (what `setsid` does), with
  output to a log file and a pid file against double starts. **Alternatives:** `nohup ... &` typed by hand (works, but
  nothing stops a double start and the command is easy to get wrong); a systemd user service or an `@reboot` cron
  line, which would also survive a reboot. **Why not those:** a job that grabs 6-10 GB of a SHARED lab GPU at every
  boot, without anyone deciding to start it, is not mine to install unasked. After a reboot the same one command restarts
  everything from the checkpoints. If you want it automatic: `crontab -e`, then
  `@reboot cd ~/homeguard && uv run --no-sync python training/start_background.py`.
- **Choice 2, batch size:** chosen at every (re)start from the free VRAM (`batch_needs_gb`, `fallback_batch`), minus
  `reserve_gb: 7` for another project's Ollama, which loads and unloads a 6.9 GB model on the same GPU. Batch 4 needs
  10.4 GB; 10.4 + 6.9 does not fit in 16, so the detector now runs at **batch 2** (5.9 GB). **Alternative:** take batch
  4 whenever the other model happens to be unloaded: it would then fail to load, or we would crash mid-epoch.
  **Cost:** gradients still accumulate to a nominal batch of 64 (accumulate 32 instead of 16), so the learning-rate
  recipe is unchanged, but batch-norm statistics come from 2 images instead of 4 (noisier). Epochs 1-2 ran at batch 4,
  the rest at batch 2: stated wherever the result is reported. Measured speed at batch 2 with the GPU otherwise free:
  4.4 it/s = 8.8 images/s (batch 4 next to the video fine-tunes on 2026-11-10: 1.1-1.2 it/s = 4.6 images/s).
- **Choice 3, checkpoints:** every epoch (Ultralytics' last.pt; OSNet now too), plus `last_ok.pt`, a copy written
  fully and then renamed, used if a shutdown cuts last.pt in half. **Not done:** checkpoints inside an epoch.
  Ultralytics cannot resume mid-epoch, so a shutdown still costs the epoch in progress (about 4 h at today's speed).

### 2026-11-14 21:20: Day detector fine-tune capped: a compute-budget decision, not a failure
- **Choice (the owner's):** cap the yolo26x@960 day fine-tune at 8 epochs in total or 24 more hours, whichever comes
  first, with early-stopping patience 3 (was: up to 30 epochs, patience 6). Then apply the pre-registered ship rule,
  unchanged, to the best val epoch. **Alternative:** let it run: 27 more epochs at ~4.1 h each is about 5 days of a
  shared GPU.
- **Evidence at the time:** (1) after 3 epochs the best val was still epoch 1 (0.5750, then 0.5691, 0.5605); (2) even
  the stock yolo26x@960 does not improve events on the held-out MOT17-02 over yolo26m@640 (recall 82 vs 86 %, precision
  60 vs 61 %; differences of 1-3 events), so a still better detector is unlikely to change what the user sees; (3) every
  epoch is 4.1 h on a PC where a reboot loses the epoch in progress; (4) the night work is worth more per GPU hour
  (night is where detection is measurably weak).
- **What this does and does not show:** the cap was chosen after looking at val, so it is recorded as a dated amendment
  in `configs/eval/accuracy_splits.yaml`. The honest statement is "the fine-tune did not pass within a 4-epoch budget",
  not "fine-tuning cannot help". A longer run with a lower learning rate, or frozen early layers, was not tried.
- **How it is enforced:** `budget:` in `configs/train/day_x960.yaml`, checked by `training/train_detector.py` after every
  epoch and at every start (`budget_reached`, tested). Ultralytics' own early stopping could not be used: on a resume
  it restores its patience and counter from the checkpoint and ignores a new value.
- **Outcome:** epoch 4 val 0.5706, below epoch 1, so the run stopped by patience at 01:36 on 2026-11-15 after 4 epochs
  (epochs 1-2 at batch 4, 3-4 at batch 2). best.pt is epoch 1. The ship rule result is in the next entry.

### 2026-11-15: Day detector: the fine-tune is NOT shipped (pre-registered rule, missed by 0.0011)
- **Choice:** the accuracy profile keeps the stock yolo26x at 960. **Alternative:** the fine-tuned model (epoch 1).
- **Why:** the rule written before training needs BOTH (a) COCO-part val mAP >= stock - 0.005 and (b) crowded-person
  val mAP >= stock + 0.02. Result: (a) 0.5458 vs 0.5519 = -0.0061, fails by 0.0011; (b) 0.5891 vs 0.4652 = +0.124,
  passes six times over. One failed condition = not shipped.
- **Why not bend it:** a threshold that is waived when the miss is small is not a threshold. The test numbers (COCO
  -0.003, CrowdHuman +0.096, MOT17 +0.063) were looked at after the decision; using them to overturn it would be
  choosing on test.
- **What I would do next (owner's call):** either ship it as an explicit, written exception, or pre-register a second
  attempt (lower learning rate or frozen early layers to protect COCO, same splits, a fresh rule) and judge that one.
  The weights are kept: `~/hg-data/runs/train/day_x960/weights/best.pt`.
- **yolo26m@640** stays the detector of the light profiles; it was never a candidate for the accuracy profile (far
  behind on crowded people: val 0.407 vs 0.465).
- **Consequence for the night work:** the night and mixed candidates start from the shipped day model, i.e. the stock
  yolo26x, as pre-registered.

### 2026-11-15: Camera-motion veto for pose-driven alerts
- **Choice:** while the camera itself moves, and for 3 s after, fall / fight / climb / crouch / run / fast-limb
  observations are held back and the models' motion histories are cleared (`vision/camera_motion.py`,
  `pipeline.guarded_actions`; `motion_veto: true` in pipeline.yaml). Zone, line, bike and camera-health rules are not
  touched: `camera_moved` still reports the move itself.
- **Why:** the video fall model fired while a pan-tilt camera swung with nobody in view, and skeleton rules read a
  moving picture as moving people. A veto on the cause is simpler and more honest than retraining a model to ignore it.
- **How "moving" is measured:** phase correlation between consecutive 160x90 grey copies gives one global shift;
  speed = shift per second in picture-diagonals. A sample moves if speed >= 0.15, the correlation peak >= 0.10, and
  the shift explains the change in at least half of a 4x3 grid of cells; two such samples in a row = moving.
- **Alternatives:** (a) mean frame difference: also fires on lighting changes and on one large moving person;
  (b) optical flow of feature points with RANSAC: the textbook answer and more exact, but much more code to explain
  and slower; (c) reuse the `camera_moved` tamper check: it compares against a reference view once a second and says
  "the view is different now", not "it is moving right now"; (d) phase correlation alone: tried first, and it would
  have vetoed 4 of 79 real falls (a person falling close to the camera in a plain room is the only detail that moves,
  so the "global" shift is the person's). The grid check answers exactly that case.
- **Where the thresholds come from:** dev only (MOT17 static and moving sequences, 2.83 h of fixed MEVA dev cameras,
  CAUCAFall, simulated pans over dev frames). The already-seen sets (GMDCSA-24, the fight clips, MEVA test + fresh)
  were then run once with the frozen settings. The first version's failure WAS found on GMDCSA-24, so its "0 clips
  vetoed" afterwards is a re-check on the set that exposed the problem, not a clean test.
- **Scope note:** you named fall, fight, climb and crouch. Running and fast limbs (vandalism) use the same skeletons
  and are fooled the same way, so they are in `motion_veto_kinds` too; remove them there if you disagree.
- **Costs, accepted:** a real fall or fight during a camera move is not reported; with too little detail in view
  (a blank wall) the camera is never called moving; a slow drift under 0.15 diagonals/s is ignored; ~4 ms per
  1080p frame on this (busy) CPU, up to 10 times a second per camera.
- **Evaluations:** caches hold no pictures, so a per-clip motion file (`scripts/meva_motion.py`) carries the moving
  times and `replay()` gates exactly like the live code. Caches themselves are built with the veto off.

### 2026-11-15 (owner's decision): the day-detector fine-tune stays unshipped; no second attempt for now
- **Decision (Jawad):** do NOT ship the fine-tuned yolo26x@960. It missed the pre-registered rule by 0.0011 (COCO part
  of val -0.0061 against a limit of -0.005). The baseline, the stock yolo26x@960, stays in the accuracy profile.
- **Why, in the owner's words:** "a pre-registered threshold I decline to bend for a 0.001 difference."
- **This is deliberate, not an oversight:** the fine-tune is clearly better on crowded people (val +0.124; test, seen
  once after the decision: CrowdHuman +0.096, MOT17 +0.063, COCO -0.003). Shipping it anyway would turn every later
  "pre-registered rule" in this project into a suggestion. The price is paid knowingly.
- **No second attempt for now.** The weights are kept (`~/hg-data/runs/train/day_x960/weights/best.pt`); a new try
  would need a new, dated rule before any training.

### 2026-11-15 (owner's decision): camera-motion veto scope confirmed
- **Decision (Jawad):** running and fast-limb (vandalism) observations stay inside the veto, together with fall, fight,
  climb and crouch: `motion_veto_kinds: [fall, fight, climb, crouch, run, fast_limb]`. All six come from the same
  skeletons, and a moving picture fools them the same way.
- **What is measured and what is not:** the veto's ONLY measured effect so far is on the video fall model on the
  pan-tilt camera (14 -> 0 false firings, live code path). For the skeleton rules (climb, crouch, run, fast limb) and
  the fight models no effect has been measured: on every clip set we have, they either did not fire during camera
  moves or the camera never moved. For those kinds the veto is a precaution with a reasoned argument, not a
  measured gain.

### 2026-11-15: A clean final MEVA test set, registered before download
- **Choice:** `configs/eval/meva_final_split.yaml`: 57 five-minute clips (4.75 h), 2018-03-05 (56) and 2018-03-14 (1),
  the 14 zoned cameras, four clips per camera at 1/5 .. 4/5 of the day's file list. Chosen from S3 file names and
  sizes only; committed before any download; nothing has been downloaded or run.
- **Why now:** every other MEVA split has been looked at (dev, test, fresh), some many times, so any number on them is
  "comparison only". The final report needs one number from footage nobody has seen.
- **Why its own file:** every evaluation script takes a split NAME from meva_splits.yaml. A list that is not in that
  file cannot be run by accident; the final run will have to name the file on purpose. A test checks that it shares
  no clip and no day with the used splits.
- **Limits, known in advance:** it is one day and one site layout (the same campus as all MEVA footage), daytime,
  acted activity. It includes the pan-tilt camera G339 (4 clips). It says nothing about night or about a real home.
- **Alternative:** hold out more clips of the already-used days: rejected, those days' other clips share actors,
  weather and events with footage that was looked at.

### 2026-11-15: Night detector: nothing new ships (pre-registered rule; fourth rejected attempt)
- **Choice:** the stock yolo26x@960 stays the only detector of the accuracy profile, day and night. **Candidates:**
  night-only fine-tune, mixed day+night fine-tune, and the day model routed to the night model on dark frames.
- **Why:** the rule allows a candidate only if its day score stays within 0.01 of the day model. Night-only -0.214,
  routed -0.033, mixed -0.0146: none qualifies, so the night gains (val +0.110 / +0.103 / +0.050) are not taken.
  The mixed model misses by 0.0046. Same reasoning as for the day fine-tune: the guard was written to be kept.
- **What the clean test says (seen once, after the decision):** on NightOwls frames never used before, night-only
  +0.114, mixed +0.099, routed +0.089 over the day model (0.418). So the gain is real and transfers; the cost is too.
- **Why the router fails:** a brightness threshold cannot tell a dark indoor photo from night; 18 % of COCO val goes to
  the night model, which is weak by day. A home camera is not a photo collection: its own day/night switch (IR-cut
  filter, or the clock) would route far better, but that was not the pre-registered router and is not measured.
- **Untried, each needing its own rule written first:** (1) route by the camera's IR mode or by time instead of image
  brightness; (2) mixed training with more day images than night (here 1:1) or a lower learning rate; (3) night
  CCTV video data (BDD100K and LLVIP need an access request: docs/data_requests.md).
- **Consequence for users:** at night the detector is the day model: about 0.42 mAP on night footage against about
  0.53 by day. Night alerts stay unproven (docs/limitations.md).

### 2026-11-15: Climbing needs the hips to rise; people inside a vehicle are left out of the skeleton rules
- **Choice 1:** `climbing()` = feet rise > 0.3 body heights in a second (as before) AND hips rise > 0.2 of the tallest
  box of that second AND hands above the head AND little sideways movement. **Alternatives:** hips only (fails on
  "stand up from a squat and stretch": hips rise, feet do not); ignore frames whose ankle keypoints are not confident
  (also drops real climbs seen from behind a wall); a longer debounce (the false case lasted over a second).
- **Choice 2:** an action whose person is INSIDE a car, truck or bus box (surrounded on all sides) is dropped before
  any `action` or `vandalism` rule sees it. **Alternatives:** require the vehicle to be parked (the live pipeline
  already computes pose only near parked vehicles, but a passenger waving in a parked car fails the same way);
  measure wrist speed relative to the shoulders instead of in the picture (better physics, and it would also cover a
  jogger passing a car, but it changes every fast-limb number measured so far: left for later, written here).
- **How they were validated:** new synthetic and semi-synthetic cases that reproduce both errors with the old rules
  (20/20, 28/28, 13/25, 30/30) and pass with the new ones (0), with the event cases unchanged (docs/metrics.md).
  Not by re-running the test clip that showed the vandalism error.
- **Thresholds:** 0.2 for the hips was chosen on dev-sourced semi-synthetic clips (0.3 lost one climb in 30). The
  three "surrounded" margins (90 %, 10 %, 15 %) were set from geometry before any run and checked on dev footage
  only for how rarely they apply (0.01 % of person boxes).

### 2026-11-17 (owner's decision): the night rule is overridden for a ROUTED night model, and a new rule written first
- **Decision (Jawad), deliberate:** reopen the night decision of 2026-11-15. The pre-registered rule then rejected every
  candidate whose day score dropped more than 0.01 when each COCO photo went through it. For a routed setup (night model
  only at night) that measures the wrong thing: on a fixed camera the night model never sees a day frame unless the
  router is wrong. So the owner overrides that rule for routing, knowingly, and after the 2026-11-15 numbers were seen
  (routed: NightOwls night test 0.418 -> 0.507; COCO by day 0.533 -> 0.495, because the per-photo router sent 18 % of
  COCO day photos to the night model).
- **What keeps this honest:** a NEW rule for the routed setup, committed before any new measurement
  (`configs/eval/real_video_splits.yaml`, `night_routed`): night must improve by >= 0.05; day must be unchanged, which
  for a routed camera means the router keeps >= 99.5 % of daytime CCTV on the day model (MEVA, never used for the
  router) and routed mAP on MOT17 day video stays within 0.005; the router must send >= 90 % of night frames to the
  night model. Part of the night evidence (NightOwls test half) was already seen, and says so.
- **Why not the old per-photo test:** a photo collection mixes dark indoor photos with daylight; a home camera sees one
  scene whose brightness changes slowly with the time of day. The hysteresis (10 s) is part of the routed design.

### 2026-11-17: Real-video climbing evidence from HMDB-51, not from the two sets named
- **Situation:** the Wall Security Dataset needs an IEEE DataPort subscription and the Roboflow climbing sets need a
  Roboflow account; both are images or need an account, so neither can be fetched unattended (data_requests.md).
- **Choice:** HMDB-51's "climb" class (109 real videos, CC BY 4.0, already on disk, never used for anything climbing)
  with look-alikes climb_stairs, pullup, jump, handstand and stand, split by HMDB's official split 1 into dev / test.
- **Limits stated in advance:** sport and amateur climbing, close views and hand-held cameras, not an intruder at a
  gate at night. It is real people climbing, which is more than the project had.

### 2026-11-17: The routed night model does not ship either (new rule, applied as written)
- **Result:** night better (+0.062 routed on NightOwls), but the brightness router sent 21.6 % of daytime MEVA camera
  time to the night model (indoor cameras 33-100 %), lowered MOT17 day mAP by 0.030, and routed only 86.9 % of night
  frames to night. Three of four criteria fail. metrics.md has the table.
- **What would make it work, not tried (needs data we do not have):** route by the camera's own IR / day-night mode or
  by the clock and the local sunset time instead of image brightness; that needs footage with known capture times at
  night (LLVIP, or the owner's cameras). If that data arrives, a new rule must be written before it is measured.
- **The router code stays** (`runtime/night_router.py`, tested) but is not wired into the pipeline: nothing ships.

### 2026-11-17: Climbing: the rule stays (inert on real video), the skeleton model is not shipped
- **Measured:** the shipped climbing rule found 0/70 (dev) and 0/30 (test) real climbs on HMDB-51. The pre-registered
  fallback, a skeleton GRU trained on dev, found 38/70 (CV) and 18/30 (test) but would alarm in 23 of 34 normal MEVA
  dev clips, which the pre-registered rule forbids. Neither is good: the rule is quiet and blind, the model sees and
  cries wolf.
- **Choice:** keep the rule (it does no harm: 0 false climbing alerts in 10.4 h of MEVA and the clean final test),
  state plainly that it has no demonstrated recall on real video, and do not ship the model.
- **Alternatives for later, each needing its own rule first:** train with normal-CCTV negatives (MEVA dev) and real
  wall-crossing videos (Wall Security Dataset, once you have access); or use a video model as for falls.

### 2026-11-17: What the UCF-Crime result changes (nothing shipped; the claims change)
- **Measured:** on real, varied CCTV the accuracy profile sends ~7 false alerts an hour to the phone (6.3 of them from
  the VideoMAE fall model) and lists ~19 false fights an hour; MEVA had 0-0.13. Theft, burglary and vandalism rules
  catch 0 of 23 real crimes; fights 5/5 (review).
- **Choice:** no rule or model is changed on this test set (it is TEST, run once). The documents stop presenting the
  MEVA rate as the false-alarm rate in general; it is the rate on MEVA-like cameras. The README and the limitations
  now say the GPU profile is noisy on indoor and overhead cameras.
- **For a next version (needs its own pre-registration, and training data that is not this test):** retrain the
  video fall model with normal indoor / overhead CCTV as negatives (UCF-Crime's TRAIN normal videos are the obvious
  source and are untouched), or drop the video fall model back to the rule (+ GRU) on cameras that look down.


### 2026-12-09: Batch 2026-12 (vacation runs): what was decided before any training
Pre-registration: `configs/eval/batch_2026_12.yaml`, committed before training and before the new videos were used.
- **UCF-Crime TRAINING videos are used for training (owner's instruction).** The authors state no licence, so
  `docs/licenses.md` had it as evaluation only. Training on it makes the resulting weights non-distributable, which
  every video model here already is (VideoMAE weights are CC BY-NC 4.0). Recorded in licenses.md; nothing is
  redistributed. Alternatives: no hard negatives (the problem stays), or wait for licence-clear overhead footage (none
  is reachable without an account, data_requests.md).
- **Street Scene: the TEST sequences become training negatives, not the TRAIN ones.** The owner asked for "Street Scene
  training sequences", but the 46 TRAIN sequences are exactly the held-out set that measured 33 false falls on
  2026-11-17. Training on them would make the before/after comparison meaningless. The 35 TEST sequences were never run
  and contain no fall. Cost: the Street Scene after-number is in-domain (same camera), stated next to it.
- **Hockey Fight and Movies Fight are not used:** no licence stated (NHL broadcast footage; film clips). "Licence-clear"
  was the owner's condition.
- **Day detector: run to all 30 epochs** from the epoch-4 checkpoint with Ultralytics' patience raised from 6 to 100,
  in a new run folder (`day_x960_full`, the stopped run stays as it was). The ship rule is the original one.
- **GMDCSA-24 is split by subject for the big model** (S1-2 train, S3-4 test) because the owner listed it as training
  data and the comparison must be on held-out clips; the shipped fall models are re-measured on S3-4 with the same code.
- **Primary metric = model-level alarms** (the pipeline's own firing rule on the model output, without the pipeline
  around it): both models measured with the same code on the same files the same week; one full-pipeline harness run
  takes ~6 h, so it is run for what ships and reported next to the 2026-11-17 numbers.
- **Fall model with hard negatives NOT shipped (2026-12-09 22:35, by the pre-registered rule):** fall alarms on the
  normal sets dropped (27.84 -> 3.00/h UCF, 96.59 -> 0/h Street Scene, 2.22 -> 0/h MEVA) but recall collapsed
  (GMDCSA-24 74 -> 0 of 76; CAUCAFall CV 48 -> 43 of 50 with 44/50 daily activities flagged). It learned the camera,
  not the fall. Alternative considered and NOT done: retrain in this batch with a capped weight or other negatives;
  that would be a second try judged on numbers already seen. Kept: the shipped `video_fall_videomae_hmdb`.
- **VideoMAE-large 4-class model ships for fight and climb, not for fall (2026-12-10, pre-registered per-class rule):**
  fight 7/8 test videos (shipped 8/8) with pooled false fight alarms 15.11 -> 2.65/h; climb 28/30 HMDB test climbs,
  0/150 look-alikes, 0 false alarms in 14.7 h (the skeleton rule found 0/30); fall 31/35 vs 34/35 (needs >= 33), so
  fall stays the 2026-11-11 model even though the new one gave 0 fall alarms on the normal sets. Alternatives: ship it
  for fall too (rejected: the rule says no, and recall matters more for falls); keep the old fight model (rejected:
  the new one passes and cuts false fight alarms ~6x). Routing kept as it was (fight -> review list; climbing rule
  experimental -> review list) because the evidence is model-level on non-CCTV test clips.


### 2026-12-14: Incoming archives are checked member by member; what the new datasets can and cannot be used for

- **Every zip member's CRC-32 is checked while it is unpacked; a cut-short zip keeps only its whole members.** Four of
  the six XD-Violence archives arrived truncated although the browser reported them finished. The old watcher would
  have treated a zip without its central directory as "not a zip" and copied it as one big file, and would have
  crashed on a CRC error half-way through a good one. Alternatives: refuse incomplete archives (loses 98 whole videos
  that cost nothing to keep), or `unzip -t` first and unpack second (reads every archive twice more on the spinning
  disk the detector trains from; the CRC check during unpacking is the same test).
- **The dataset marker (`incoming_<name>.done`) is only written for a complete archive**, so a queue job waiting for a
  dataset never starts on half of it.
- **CamNuvem normal videos are not new evidence.** 48 of its 49 normal test videos match UCF-Crime's normal TEST videos
  (same name, duration and frame size; re-encoded, so the bytes differ). False-alarm rates measured on them would repeat
  the 2026-11-17 UCF numbers, so a CamNuvem rule should measure robbery recall on its 49 anomaly test videos and take
  false alarms from elsewhere. No rule is written yet.
- **BDD100K is not usable for the clock router yet**: the two files that arrived are images; the time-of-day labels and
  the GPS + time info files did not come. The router decision runs on the pre-registered fallback (MEVA day side).
- **XD-Violence: no re-download requested.** Lowest-value source (film and game footage; fights already 5/5 on
  UCF-Crime); only its test set has frame-level labels, and 49 of 800 test videos arrived.

### 2026-12-14: Day detector after 30 epochs ships; the pipeline runs wait for the night chain

- **The 30-epoch day fine-tune ships** (pre-registered rule, VAL only: COCO 4-class 0.5670 vs stock 0.5519, limit
  0.5469; person 0.6371 vs 0.4652, needs 0.4852). It replaces the stock yolo26x in the accuracy profiles. TEST, run
  once afterwards, agrees (MOT17 person +0.070, not in the training data; COCO val2017 +0.034). Alternative: keep the
  stock model until tracking / counting / events are re-measured; rejected because the rule decides on detection and
  those re-runs are registered as follow-ups, not as a second gate.
- **The task 2 pipeline runs wait for `night_clock_decision` as well** (2026-12-14 12:40). They were set to start after
  the day detector's follow-ups, which assumed the GPU would then be free; the detector queue went straight on to the
  LLVIP night training, the owner's priority. Night training (batch 2, ~6 GB) + a full accuracy pipeline + the owner's
  Ollama (~7 GB) do not fit in 16 GB. `run_queue.py` now accepts a list in `after:`.

### 2026-12-14: Night detector ships behind a per-camera clock; every camera stays on the day model by default

- **The LLVIP night model ships** by its pre-registered rule (run once, `decision_clock.json`): LLVIP TEST person
  mAP50-95 0.4948 (day model) -> 0.5602 (needed +0.05); MOT17 day unchanged (its cameras are always_day); router day
  side on MEVA 182 / 183 clips (needed 99.5 %). The day model it is compared with is the one shipped this morning
  (task 3), not stock yolo26x: the rule says "the day model", and the router chooses between the models in use.
- **Wired as a second detector, chosen per camera per frame by `configs/night.yaml`**, loaded only when some camera
  can be night. Default: every camera always_day, so an install that has not set a location or schedule behaves
  exactly as before, and offline evaluations (file replays with no real capture time) are untouched. Alternatives:
  make sun mode the default (needs a location the installer does not know); a schedule default such as 18:30-06:00
  (wrong for indoor cameras, the failure that sank the brightness router on 2026-11-17, and wrong for replayed files,
  which carry the time they are replayed at, not the time they were filmed).
- **The night side of the router is unproven** (BDD100K arrived without the time-of-day and GPS files; asked for in
  data_requests.md). Clock routing itself is arithmetic (the sun's position), so the risk is in the configuration: a
  wrong time zone or location, not the model. `homeguard doctor` should show each camera's mode (to do).
- **Not run as part of the decision, measured afterwards for information:** the night model's own day performance,
  i.e. what a misconfigured camera loses: MOT17 person 0.481 -> 0.429, COCO 4-class 0.567 -> 0.454
  (`training/night_misroute_cost.py`, 2026-12-14 23:23). Confirms always_day as the default.
- The weights are trained on LLVIP (non-commercial) and CrowdHuman (non-commercial): never distributed, like the day
  model.

### 2026-12-14: Task 2 pipeline runs: fight review list kept, climbing stays experimental, fall unchanged

- Through the whole pipeline (same sets and scoring as 2026-11-17, every alert checked by eye): fight reviews on UCF
  normal CCTV 19.3 -> 2.2 an hour with all 5 test fights still flagged; climbing 0/30 -> 14/30 HMDB test climbs with
  no climbing alert on 7 h of normal video; robbery 3/5 -> 2/5. No routing change: fight stays review-only (policy
  2026-11-06) and climbing stays experimental / review list. Reason: the climbing evidence is sport footage, and the
  pipeline result still depends on the camera standing still. Alternative: promote climbing to an instant alert;
  rejected until it has a result on real CCTV climbs (data_requests.md).
- The video fall model stays the main false-alert source on cameras looking down (5.8 / h UCF normal, 38.5 / h Street
  Scene). Task 1's retrained model failed its rule, so there is no candidate to swap in. Next step, not started: a
  camera-angle gate or negatives from cameras that also contain falls.

### 2026-12-19: Fall is a review item except on cameras marked eye-level (owner's decision)

- **Choice:** the fall rule is `review: true` with `instant_views: [eye_level]`. A fall goes to the dashboard's
  review list on every camera, and to the phone only on a camera the owner marked `view: eye_level` in zones.yaml.
  The view is never guessed: only the owner knows how a camera hangs.
- **Why:** falls are not among the four priorities (CLAUDE.md), and the video fall model is the largest source of
  false phone alerts on cameras that look down: Street Scene 33 alerts in 1.04 h (31.7 / h, 2026-11-17), then 40
  (38.5 / h, 2026-12-14); UCF-Crime normal shop / office CCTV 5.8 / h. The model was trained on eye-level falls. The
  obvious fix, retraining with hard negatives from those cameras, was tried (task 1) and failed its rule: it learned
  the cameras and found 0 of 76 real falls.
- **Alternatives:** retrain again (rejected by the owner: no candidate fix, and falls are not a priority); a
  camera-angle detector that guesses the view (a new model to validate, and a wrong guess silently changes alerts);
  turn falls off (a real fall on an eye-level indoor camera is still worth a phone alert, and every fall stays on
  the review list).
- **Cost:** on an unmarked camera, a real fall waits on the dashboard instead of waking someone. The installer must mark
  eye-level cameras; `homeguard doctor` lists where fall alerts go per camera.
- Pre-registered before the change (`batch_2026_12.yaml`, `fall_review_default`), measured in `docs/metrics.md`.

### 2026-12-19: No CamNuvem robbery rule for now (owner's decision)

- **Choice:** CamNuvem stays on disk, evaluation-only, with no rule and no measurement.
- **Why:**
  - Its 49 robbery test videos (0.97 h) are its only new evidence. 48 of its 49 "normal" test videos are UCF-Crime's
    normal test videos re-encoded, already used for the UCF false-alarm numbers (2026-12-14 check above).
  - The fight model already lists robberies that involve a struggle (UCF-Crime Robbery 2 / 5, 2026-12-14).
  - A robbery rule written to fit one dataset would need its own pre-registered split (a dev part to write it on and
    an untouched test part) to mean anything. 49 videos split in two leave about 25 per part, too few to show more
    than "it fires sometimes".
- **Alternative:** a rule on the 437 training robbery videos, tested on the 49 test ones. Possible later, if robbery
  becomes a priority. Not now: the four priorities come first.

### 2026-12-19: The fight model's robbery cost is kept, not tuned back (owner's decision)

- The large video model cut false fight reviews on UCF-Crime normal CCTV from 19.3 to 2.2 an hour, and the same change
  stopped flagging one robbery (Robbery137): robberies flagged 3 / 5 -> 2 / 5. Recorded in metrics.md as a trade. No
  threshold is tuned to win it back: the UCF test videos decided it, so any tuning on them would report on data it was
  tuned on.

### 2026-12-19: UCF-Crime archives deleted, small files kept

- The 7 UCF-Crime zips (95 GB) in `datasets/ucf_crime/downloads/` were deleted on the owner's instruction, after
  each zip's file count and total uncompressed bytes matched its extracted folder exactly. Kept (148 KB): the official
  split lists (`Anomaly_Train.txt`, `Anomaly_Test.txt`), the temporal annotation and every `.sha256` record, because
  `training/video_score.py`, `video_finetune.py` and `train_actions_large.py` read them from that folder. Re-extracting
  needs a fresh download, which the recorded checksums can verify.

### 2026-12-19: The clock router's night side passes on BDD100K; nothing changes

- Rule (c) on BDD100K val as pre-registered: 97.88 % (needed 97 %); daytime 99.30 %, night 95.98 %. The night model
  was already shipped behind the clock (2026-12-14, on the fallback's day-side check), so the result confirms that
  decision and changes no setting: every camera stays always_day by default.
- Not done because of it: the -6 degree line is not moved and brightness confirmation is not switched on, although
  most misses are twilight. Either would be tuned on this test set; a change there needs its own split.

### 2026-12-19: Roboflow climbing photos: a crop classifier, compared with the rule's hands-up cue; roboflow outside the venv

- **What is built:** a single-frame classifier on person crops (yolo26s-cls), not a detector. The pipeline already
  finds people (pose model); what it lacks is a verdict per person, and a crop classifier is the smallest thing that
  gives one and can be scored on exactly the same boxes as the rule it competes with.
- **What it is compared with:** `hands_above_head`, the only single-frame part of the shipped climb rule. A still
  photo cannot test the rule's real test (hips and feet rising over a second), so the comparison is posture against
  posture, and a winner may only replace the hands-up part: never fire alone; climbing stays review-only.
- **Held out:** the whole Climbing Fence set (another uploader, press photos, people crossing fences: the nearest
  thing to intrusion here) plus the only CCTV-angle frames (2 videos). Alternatives: holding out 攀登识别 (rejected:
  mostly the same photos as climbing-detection, so not out-of-domain) or climbing-detection (rejected: it is the
  bulk of the positives).
- **Negatives:** COCO person crops (web photos like the positives). Not CCTV crops: with web-photo positives and
  CCTV negatives the model could learn "photo vs CCTV", the way December's fall model learned the cameras.
- **CCTV false positives decide** (owner): measured on the batch's three normal sets, at 2 frames per second.
- **roboflow is not a project dependency:** `uv add` pulled opencv-python-headless 5.1 over the project's
  opencv-python 5.0 (the `imshow` scripts lose their window) and downgraded typer; it was undone and the downloader
  runs in a throwaway environment (`uv run --isolated --no-project --with roboflow`). The API key is loaded by the
  script from `.env` and removed from everything it prints.
- **PIDS_intrusion:** not found; asked for in data_requests.md, batch runs without it.

### 2026-12-19: the still-image climbing classifier does NOT ship (fails the CCTV rule)

- **Result against the pre-registered rule:** (a) recall on the held-out Climbing Fence set 0.444 vs 0.085 for
  hands-up, CI of the difference [0.27, 0.45]: passes. (b) on 14.7 h of normal CCTV, hands-up OR classifier fires
  10.53 episodes/h against 3.67/h for hands-up alone, limit 1.25 x = 4.59/h: **fails** (the classifier alone, 7.41/h,
  fails too). (c) was therefore not run. Numbers: metrics.md, "Still-image climbing posture cue".
- **Why it fails, by eye:** 60 of its 109 CCTV firings were looked at: none is a climb (people walking, standing at
  counters, bodies cut off by the frame edge), and it flags 19 of 67 people merely standing at a fence. Trained on
  eye-level stock photos against COCO people, it learned what a climbing photo looks like, not the act.
- **Not tried, on purpose:** adding CCTV negatives and training again. The rule says no setting changes after the
  CCTV sets were scored, and those three sets are the only CCTV false-alarm measure the project has; training on
  them would leave nothing honest to measure with. A second attempt would need new CCTV negatives (other cameras)
  and a new pre-registration.
- **Kept regardless:** the 67 standing-near-fence people are look-alikes in the recall suite (climbing 0/67).
  Climbing stays review-only; the shipped rule and video model are unchanged.

### 2026-12-19: Kaggle thief photos: lock / break-in posture cues NOT shipped; Trespasser used only for empty fences

- **Built:** one 3-class crop classifier (lock, break-in, other), the same recipe as the climbing classifier, so the
  two batches are comparable. Compared with the crouch rule's single-frame leg test for lock; break-in has no
  single-frame part in any shipped rule, so its rule is absolute (recall >= 0.25, CCTV <= 0.5 episodes/h).
- **Held out by whole scene** (owner: whole scenes or sources): the frames come from about a dozen clips, and any
  frame-level split would put near-identical frames on both sides. Scenes were found by eye from DINOv2 clusters
  before the split; test = 5 scenes chosen so both cues have positives in train and test and the test is CCTV only.
- **Result:** held-out recall 0/86 (lock) and 0/121 (break-in); on 14.7 h of normal CCTV about 27 firing episodes/h
  for each; 0 real events in 120 firings checked by eye. Both fail rules (a) and (b); (c) not run. A dozen clips are
  too few: the classifier learned the clips.
- **Licence:** CC BY-SA 4.0 (Kaggle) over CC BY 4.0 (the Roboflow README), the stricter one followed; frames are cut
  from YouTube videos the uploader does not own (licences.md). Nothing trained on it is distributed.
- **Crouch routing, flagged not changed:** the owner wrote "crouch stays review-only", but `crouching_at_door` is
  severity high (instant) in configs/rules.yaml. Not changed in this batch (it was not the task, and no cue shipped);
  left for the owner.
- **Trespasser Detection:** not trained on (owner); 82 upright person-free fence / wall photos became recall-suite
  look-alikes (0/82). Why the rest was rejected: evidence_map.md.


### 2026-12-19: README demo on MEVA, recorded from the real pipeline; live view draws the pipeline's tracks

- **Choice:** a scripted demo (`scripts/demo_capture.py`) that runs the full pipeline (`homeguard run`, accuracy_cuda,
  bot in `--bot-dry-run`) on two public MEVA clips replayed as RTSP cameras and records the dashboard with a headless
  Chrome (Playwright driving the system browser). Camera G638 (school front: porch zone, counting line at the doors) holds
  a real bicycle being ridden away at 197.5 s (one of the 4 bike_moved alerts judged real in the MEVA budget); G436
  (footpath and road) gives the driveway events for the digest. Output outside the repo (`~/hg-data/demo/`).
- **Footage chosen by licence, not by look:** MEVA is CC BY 4.0 with consenting actors, so its frames may be shown with
  credit (the credit is burnt into every frame). Excluded: MOT17 (CC BY-NC-SA), Market-1501 (research terms), UCF-Crime and
  CamNuvem (no licence to redistribute), HMDB-51 (CC BY 4.0, but films and YouTube clips of people who never agreed to a
  security demo), Kaggle thief frames (YouTube provenance). Synthetic recall-suite clips were the fallback, not needed.
- **The live view now draws the pipeline's tracks** (`api/live.py`, `/stream/<cam>?overlay=true`, on in the Live tab):
  boxes and ids drawn on the frame the tracks were computed on, not on the camera's newest frame, so a box never trails
  its person (the cost: the picture is at most one processed frame behind). The camera loop only stores a reference;
  drawing happens in the dashboard thread. The dry-run transport also writes `logs/bot_dry_run.jsonl` (no chat id) so
  a dry run can be checked or shown afterwards.
- **One change to the rules for the demo:** the clips were filmed in daylight but the rules read the wall clock; recorded
  at 23:12 the stock night window (22:00-06:00) would have made every person on the driveway a night intruder. The
  demo uses a copy of `configs/eval/meva_rules.yaml` with only the night window moved off the run time (written into
  the copy and kept in the run folder). Nothing else is staged: what fires is what the pipeline did live.
- **Alternatives:** screen-record a desktop session (needs a display on a shared PC); draw a mock-up (not the real
  system); stage incidents (not possible, owner).
- **Revisit if:** owner footage of a real home (with consent) or a staged incident becomes available.

### 2026-12-20: README demo media go into the repo; still 4 at the digest moment

- **The owner chose the media** (the GIF at the top, stills 1 and 4, a link to the MP4). They are copied into
  `docs/images/demo/` (11 MB together; the MP4 7.9 MB) so the README shows them from a clone and on GitHub. `*.mp4` stays
  git-ignored (it guards against committing camera footage); one `!docs/images/demo/homeguard_demo.mp4` line lets
  exactly this file in. Alternatives: a GitHub release asset or an upload through GitHub's web editor (keeps binaries
  out of the history, but needs a manual step and is not in a clone); Git LFS (another tool for contributors, for one
  file). Cost accepted: 11 MB in the history for good.
- **Still 4 is the first Counts-tab frame after the digest**, not a fixed 3 s after it. At +3 s a bicycle had already
  crossed again, so the table said OUT 2 next to a message saying OUT 1, which reads as a counting bug. Re-composed
  from the same captured frames; no new run. Alternative: crop the table out (loses the point of the still).
- **The GIF caption says the bike rule is experimental in the shipped rules.** The demo uses
  `configs/eval/meva_rules.yaml`, where `bike_moved` is an instant alert; the shipped `configs/rules.yaml` marks it
  `experimental: true`, so an install would put the same event on the review list. Stated next to the GIF rather than
  re-recording with the shipped rules, because the demo's point is the alert path (snapshot, clip) end to end.

### 2026-12-20: How the headline is worded after the fall demotion, and night called verified

- **Headline:** "quiet on the phone on three kinds of real CCTV" (Street Scene 0, UCF-Crime normal 0.83, MEVA 0 clearly
  false phone alerts an hour), always with the two qualifiers next to it: it came from a severity-policy change after
  the fall retrain failed (not a better model), and it has a cost (3 real knock-downs to the review list; false falls
  still fill the review list on cameras that look down). The 2026-11-17 and 2026-12-14 figures stay in every document,
  marked superseded with their dates, so a reader can see the claim changed and why. Alternative: keep "noisy on
  looking-down cameras" as the headline, since the model still misfires; rejected because the headline is about what
  reaches the owner's phone, and the review-list noise is stated right beside it.
- **Night is "verified on public data"**, not "proven at a home": both halves passed rules written before their runs
  (LLVIP model 2026-12-14, BDD100K router 2026-12-19), but no home camera at night and no infrared video was tested.
  No setting changes: every camera stays always_day by default (decisions 2026-12-14 and 2026-12-19).

### 2026-12-21: The demo MP4 becomes a release asset; history not rewritten yet (owner's decision)

- Amends the first point of 2026-12-20 (left as written). `docs/images/demo/homeguard_demo.mp4` is removed from the
  tree, the `*.mp4` ignore has no exception again, and the README links
  `https://github.com/MA-jawad/homeguard/releases/download/demo-2026-12-19/homeguard_demo.mp4`. The file stays in `~/hg-data/demo/` for the owner to upload
  (`gh release create`, progress.md). Until it is uploaded the link is dead. The repo is private, so the link works
  only for people with access to it, the same as the repo itself.
- The MP4 was already pushed in ba285a3, so it stays in the history (+7.9 MB) until a rewrite. The owner asked not to
  rewrite yet. A rewrite should take it out together with the three older figures (Market-1501 and MOT17 frames), in
  one pass before any public release (licenses.md "What blocks a release", 3b).

### 2026-12-21: crouching_at_door becomes experimental (review list), as the owner wrote

- Resolves the 2026-12-19 flag ("crouch routing, flagged not changed"). The owner described crouching at a lock as
  review-only twice (2026-12-19, and in the README evidence groups of 2026-12-21: "Not validated, routed to review:
  ... crouching at a lock"), while `configs/rules.yaml` still sent it to the phone. It now carries
  `experimental: true`, like climbing, bike_moved and vandalism, which share its evidence status (no real video of the
  event). `tests/test_events.py` checks it. Selftest unchanged (PASS): the rule still fires; only the route changes.
- Alternative: keep it instant and write the README group as "not validated, still instant"; rejected because the
  owner's wording twice says review, and an unvalidated rule on the phone is what the experimental flag exists to stop.

### 2026-12-21: README rewritten from an external review (owner's outline)

- **Order and length** as the owner set them (130 lines, was 247). Internal parts moved, not deleted: shutdowns,
  recovery and the long-job resume table to `docs/development.md`; backup / restore to `docs/operations.md`; the full
  command list, the `uv run --no-sync` CPU trap, first-run timings, zones after `init` and the `git stash` advice to
  `docs/install.md`. The drawn-yard zones picture left the README (still in `docs/images/`, used by concepts/phase6).
- **Two reviewer numbers corrected for the shipped accuracy profile:** "4.6 ms per frame (TensorRT)" is yolo26m at 640
  in the `nvidia_tensorrt` light profile (metrics.md "Runtime profiles"), not the accuracy profile's yolo26x at 960; it
  stays only in the profile table, and the headline uses the accuracy profile's own measured speed (2026-12-19 demo
  run: ~8 processed fps per camera on two cameras, p50 117-123 ms; the only speed measured with today's models).
  "Line counting within 3-8 %" mixed two older detectors (-3 % stock x@960 against 40 crossings, -8 % m@640 against
  an older 38-crossing truth); the shipped fine-tuned detector gives 38 vs 40 (-5 %), 34/40 crossings found.
- **The 4.75 h headline is labelled "the profile as of 2026-11-16":** the clean final test ran with the stock yolo26x
  and the first video models; today's profile (fine-tuned detector, large fight / climb model) has not been run on an
  unseen split (that split is spent). Its December numbers are on seen MEVA (0 false in 7.67 h) and on UCF-Crime /
  Street Scene (0.83 and 0 per hour).
- **Tagline used verbatim** (owner's text) in the README and as the GitHub description; the words that are weaker
  than the numbers behind them were reported to the owner with a proposed wording, not changed silently.
- **Evidence groups:** bike theft is listed under "not validated" with burglary (0/18 real burglaries and thefts),
  since its rule is experimental; crouching at a lock moved to the review list first (entry above) so the group is
  true.

### 2026-12-21: New tagline; how the 4.75 h number is bounded; "found, never counted" wording

- **Tagline** replaced with the owner's (README and GitHub description): fall, fight and night are now said to need an
  NVIDIA GPU, and the CPU claim covers detection, tracking, counting and intrusions only.
- **The 4.75 h headline now names its run** (2026-11-16, commit `4861033`) and says what changed since. Every routing
  change since then sends events to the review list (climbing, bike, vandalism 2026-12-09; fall 2026-12-19; crouch
  2026-12-21), so with that run's models the phone count cannot go up: 0 stays an upper bound under today's routing.
  It is NOT written as an upper bound for today's build as a whole: the detector (fine-tune 2026-12-14) and the fight /
  climb video model changed, and a different detector can change which events happen at all (e.g. a bike or a person
  at night found or not); the night model is new but off by default. The owner's wording was "0 remains an upper bound
  for the current build"; narrowed for that reason and reported.
- **Verified true positives without a denominator** are written as such, never as a rate: bike_moved (4 real ride-offs
  on MEVA test, checked by eye; the ride-offs in that footage were never counted) and camera_moved (6 alerts, all real
  pan-tilt moves; the camera moves far more often than it alerts, one alert per clip, and the moves were never
  counted). "6/6" is removed where it read as recall.

### 2026-12-21: Three dashboard / digest bugs found while preparing the demos, fixed

- **Saving zones dropped the camera's other settings.** `PUT /api/zones/<cam>` rebuilt the camera entry from zones
  and lines only, so redrawing a zone silently removed `view: eye_level` and sent that camera's falls to the review
  list. It now keeps every other key. Test: `test_zone_drawing_keeps_the_camera_view_and_sets_count` (fails without
  the fix, checked).
- **A line drawn in the dashboard never counted.** Counting needs a `count:` list and the page had no way to set one,
  so only hand-edited lines counted. The Zones tab now has "line counts" (default `person`; empty = a rule-only line),
  validated as a list of class names.
- **The digest called every review item a "possible fight".** Since 2026-12 the review list also holds falls on
  cameras not marked eye-level and the experimental rules; the line says so.


### 2026-12-21: "More demos" clips: what each one shows, and the night clip shows no gain

- **Night clip on CAUCAFall infrared, not LLVIP.** LLVIP's own README grants no licence and the recorded terms are
  academic / non-commercial behind an access form: nothing permits putting its frames on public YouTube, so they are
  not published (a side-by-side for the owner's eyes only is named `*_NOT_FOR_PUBLICATION`). CAUCAFall (CC BY 4.0) has
  real night video: subjects 6 and 8 were filmed at 0 lux by an infrared camera. Clips fixed before either model ran
  on them (walk + fall forward of both subjects). Alternative: LLVIP stills, rejected (licence); a home camera at
  night, not available (privacy rule: no home footage on the lab PC).
- **The night clip shows no gain, and says so.** Day model found a person in 390 of 403 frames, night model in 388.
  The infrared frames are bright and clear; the night model's measured gain (LLVIP 0.495 -> 0.560) is for
  visible-light low light. The caption carries the clip's own tally next to the measured figures, so the clip cannot
  be read as showing an improvement. This is consistent with "never tested on infrared" in limitations.md and is a
  demonstration on 4 clips, not a measurement.
- **Routing clip uses the shipped routing.** `scripts/demo_routing.py` runs `configs/eval/meva_rules.yaml` with the
  `experimental:` flags copied from `configs/rules.yaml`, so `bike_moved` goes to the review list as it would in a
  real install. The night window is moved off the run time (the footage is daytime; the run was at 03:00).
- **Review tab text named only fights.** It now lists what the review list holds (fights, falls on cameras not marked
  eye-level, the experimental rules). `/api/events` also returns `edge` (fired / cleared) so the demo counts alerts,
  not "back to normal" rows.

### 2026-12-21: The night clip is not published (owner's decision)

- The CAUCAFall comparison tests bright 0-lux infrared, not the low-light colour pictures the night model was built
  for and measured on, so publishing it would mislead rather than inform. It is out of the README; both files stay in
  `~/hg-data/demo/` for interviews. The finding (388 vs 390 of 403 frames, no gain) is in limitations.md as text.
- The demo's dashboard bugs are written up as a methodology lesson (interview_pack.md section 3,
  `docs/concepts/demos_2026_12.md`): the harness never drove the UI path, so it could not find UI-path bugs. The
  owner's note said the dropped `view: eye_level` "re-enables fall phone alerts"; it is the other way round (without
  it falls go to the review list, so the phone alerts silently stop), and the docs say that.
