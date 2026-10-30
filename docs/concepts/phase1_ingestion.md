# Phase 1: Video ingestion

Code: `src/homeguard/ingest/reader.py`, `src/homeguard/config.py`, `scripts/view_camera.py`, `scripts/lag_demo.py`, `scripts/soak_test.py`, `scripts/record_clip.py`, `scripts/fake_camera.py`, `scripts/latency_stopwatch.py`.
Numbers: `docs/metrics.md` (Ingestion). Choices: `docs/decisions.md`.

## What it does

A camera sends a continuous stream of compressed video over RTSP. Ingestion turns that stream into "the newest decoded picture from camera X, and how old it is" for the rest of the system. It must keep working when Wi-Fi drops, the camera reboots, or the detector is slower than the camera.

1. **Config.** `configs/cameras.yaml` lists cameras (id, URL, expected fps, timeouts, reconnect settings). Passwords are written as `${CAMERA_PASSWORD}` and filled from `.env`, which is not in Git. A missing variable is an error, not an empty string. URLs are shown with the password hidden (`redact_url`).
2. **Opening a stream.** `cv2.VideoCapture(url, cv2.CAP_FFMPEG)` with RTSP over TCP and open/read timeouts. FFmpeg does the network part and the H.264 decoding.
3. **Reader thread.** `CameraReader` starts one background thread per camera. The thread loops `cap.read()` as fast as frames arrive and puts each frame in a single slot (newest frame, monotonic timestamp, frame id) under a lock. Older frames are overwritten.
4. **Consumers.** The main loop calls `read_latest(newer_than=last_id)`. It gets the newest frame, or `None` if there is nothing new. A slow consumer skips frames; it never falls behind.
5. **Health.** `stats()` gives fps over the last 2 s, frame age, reconnect count and the last error. `is_stale()` is true when the newest frame is older than `stale_after_s` (2 s). That is how a frozen-but-connected camera is detected.
6. **Reconnect.** When a read fails, the thread closes the capture, waits, and opens again. The wait grows exponentially (0.5 s, 1 s, 2 s ... up to 30 s) with ±20% jitter. It resets to 0.5 s once frames flow again. `stop()` interrupts the wait at once because it uses `Event.wait` and not `sleep`.
7. **Test tools.** `fake_camera.py` loops a video file as a real RTSP camera (MediaMTX server + ffmpeg publisher, localhost only). `soak_test.py` logs health every 10 s for long runs. `lag_demo.py` shows the lag problem the reader solves.

## Why it is built this way

- **Why a thread at all.** Decoding happens in order. If the detector needs 100 ms and the camera sends a frame every 33 ms, two of every three frames wait in a buffer, and the backlog grows forever. Measured: 40 s behind after 60 s with the naive loop, against 39 ms p95 with the reader.
- **Why one slot, not a queue.** We want the present, not the past. A queue keeps old frames by design. A one-item queue that drops the oldest frame is the same as a slot, just with more code.
- **Why TCP.** Wi-Fi loses packets. Over UDP, a lost packet ruins part of the picture until the next keyframe. TCP resends it.
- **Why timeouts.** Without them, a dead camera can make `read()` block for about 30 s. The thread could not notice the failure, and `stop()` would hang.
- **Why jitter in the backoff.** With five cameras behind one router that reboots, all five would retry at the same moments. Random spread avoids those bursts.
- **Why a frame id.** A fast consumer would otherwise run the detector twice on the same frame and count it twice.
- **Why monotonic time.** `time.time()` can jump (NTP sync, daylight saving time). Frame age must never become negative or jump by an hour.

## Alternatives considered

| Option | Why not (for now) |
|---|---|
| Naive `cap.read()` in the main loop | Lag grows without limit when processing is slower than the camera (measured). |
| `CAP_PROP_BUFFERSIZE=1` | The FFmpeg backend mostly ignores it. |
| `grab()` N times, then `retrieve()` | You have to guess N, and the guess changes with load. |
| `multiprocessing` reader | Frames would need copying between processes (shared memory). OpenCV releases the GIL while it decodes, so a thread is enough at 1–4 cameras. |
| GStreamer / PyAV / NVDEC | Faster at many cameras, but much harder to install on Windows/WSL. Revisit if CPU decode becomes the bottleneck. |
| MJPEG over HTTP | No RTSP practice, much more bandwidth. |

## Failure cases and how they show up

- **Camera unplugged / Wi-Fi gone:** `read()` fails or times out after 5 s. The reader logs it, `connected` becomes false, and it retries with backoff. The frame age keeps growing, so `is_stale()` turns true after 2 s.
- **Camera frozen but connected** (some cheap cameras do this): no read error at all. Only the frame age shows it. This is why staleness is checked separately.
- **Wrong password / wrong URL:** the open fails every time. The backoff reaches 30 s and `failed_attempts` keeps rising. The log shows the redacted URL.
- **Wi-Fi hiccup:** a single late frame. TCP retransmission is the likely cause of the one 760 ms spike in the lag demo.
- **Consumer modifies a shared frame:** frames are not copied, for speed. Drawing on one without `.copy()` would corrupt it for other readers. Every script copies before drawing.
- **Frame ids reset after a reconnect?** No: ids keep increasing across reconnects. Only the PTS-to-frame-id lookup in `lag_demo.py` assumes a single connection.
- **Clock offsets:** phone and PC clocks differ. The lag demo therefore measures lag relative to the freshest frame seen. True glass-to-glass latency needs the stopwatch test (still TODO).
- **Long-run leaks:** the 30-minute soak showed flat memory (149 → 156.7 MB, in steps) and 0 reconnects. Hours-long runs are still to do on the laptop.

## Interview Q&A

1. **Q: Why does a naive OpenCV loop show old video when the model is slow?**
   A: VideoCapture gives frames in order. Frames that arrive while the model is busy wait in FFmpeg and socket buffers, so each read returns an older frame than "now". If processing is slower than the frame rate, the backlog grows without limit. I measured 40 s of lag after one minute at 10 fps processing of a 30 fps stream.

2. **Q: How does your reader fix it?**
   A: A background thread reads frames as fast as they come and overwrites a single slot with the newest one. The consumer always takes the newest frame and skips the rest. Lag stays near one frame interval: p50 22 ms, p95 39 ms in my test.

3. **Q: Isn't threading in Python useless because of the GIL?**
   A: Not for this. `cap.read()` spends its time in C++ (network and H.264 decoding), and OpenCV releases the GIL there, so the reader thread and the main loop really overlap. The thread is also mostly waiting on I/O.

4. **Q: Why not use a queue?**
   A: A queue keeps old frames, which is the opposite of what an alarm system wants. A bounded queue that drops the oldest frame with size 1 is a slot with extra code. For recording, where every frame matters, I would use a separate path that copies the stream to disk.

5. **Q: How do you detect that a camera has frozen?**
   A: Frame age: now minus the time the newest frame arrived, using a monotonic clock. Above 2 s, the camera counts as stale, even if the connection is "up". Some cameras keep the TCP session open but stop sending, so connection status alone isn't enough.

6. **Q: Explain your reconnect strategy.**
   A: Exponential backoff: 0.5 s, then doubling up to a 30 s cap, with ±20% random jitter, reset after frames flow again. Short blips recover in about half a second. A camera that is down for hours is not hammered. Jitter keeps several cameras from retrying in sync, and the cap bounds the recovery time after the camera returns.

7. **Q: TCP or UDP for RTSP, and why?**
   A: TCP. On Wi-Fi, lost UDP packets give corrupted frames until the next keyframe, and a detector could react to those artefacts. TCP retransmits, at the cost of occasional latency spikes. On wired cameras, UDP could be reconsidered.

8. **Q: How did you measure lag without synchronised clocks?**
   A: With the stream's presentation timestamps (PTS). For each frame I compute PC time minus PTS. The offset between the clocks is unknown but constant, so I subtract the smallest value seen in the run. What's left is the delay my loop adds. Absolute glass-to-glass latency needs a physical test: film a clock on the screen and compare.

9. **Q: How do you test reconnects and long runs without a real camera?**
   A: Unit tests use a fake capture object that fails on command (the config and reader tests together are 19). For the real network path, `fake_camera.py` serves a video file as RTSP through MediaMTX, and I can kill it to force a reconnect. `soak_test.py` logs fps, worst frame age, reconnects, RSS and CPU every 10 s. 30 minutes on the phone had 0 reconnects, and the 5-minute replay check worked too.

10. **Q: How are camera passwords handled?**
    A: Never in the YAML or in Git. The config says `${CAMERA_PASSWORD}`, the value comes from a git-ignored `.env`, and loading fails loudly if it is missing. Every log line and on-screen label uses a redacted URL with `***` in place of the password.
