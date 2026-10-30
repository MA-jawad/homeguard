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

- Phone soak: `uv run python scripts/soak_test.py --camera phone --minutes 30 --interval 10`, 2026-10-30 from 17:29:07 to 17:59:08, on the live phone stream. CSV: `~/hg-data/logs/soak_phone_20261030_172907.csv`. The phone also served other clients for short periods during the run: a 10 s stopwatch-window smoke test at about 17:45, plus a manual stopwatch window opened during the run (its screenshot is in `~/hg-data/logs/stopwatch/`).
- Replay check: `uv run python scripts/soak_test.py --camera replay --minutes 5 --interval 10`, 2026-10-30 from 17:56:38 to 18:01:39, with `scripts/fake_camera.py` serving `rtsp://127.0.0.1:8554/cam1`. CSV: `~/hg-data/logs/soak_replay_20261030_175638.csv`.
- Reading: no disconnects or freezes in 30 minutes. Memory grew 7.7 MB in steps (152.8 MB by 17:31, 156.5 MB by 17:39, 156.7 MB from 17:51) and stayed flat in between. That looks like buffers settling, not steady leak growth, but a multi-hour soak on the laptop should confirm it.

## Detection (Phase 2)

## Tracking (Phase 3)

## Face recognition (Phase 4)

## Body ReID (Phase 5)

## Runtime (Phase 9)
