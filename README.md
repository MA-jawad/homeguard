# HomeGuard

![HomeGuard sending a bike alert: a parked bicycle is ridden away, the alert reaches the phone with a snapshot, then the clip](docs/images/demo/homeguard_alert.gif)

_The real pipeline on two replayed public cameras, at real speed: a parked bicycle is ridden away, the dashboard
lists a HIGH `bike_moved` event, and the phone gets the snapshot at once and the clip 5 s later. The bot ran in
dry-run; the phone panel on the right is drawn by the demo script from the messages it would have sent. The demo
uses the evaluation rules (`configs/eval/meva_rules.yaml`), where a bike taken is an instant alert; in the shipped
`configs/rules.yaml` that rule is **experimental** and goes to the review list unless you set `experimental: false`.
Footage: [MEVA dataset](https://mevadata.org), Kitware Inc., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); resized, with HomeGuard's boxes, zones and lines drawn on it._

Open-source, self-hosted AI for home CCTV cameras. It watches your RTSP cameras on your own machine and tells you on
Telegram when something worth knowing happens:

- **people and vehicles** where they should not be: zones, night hours, lines crossed into the property;
- **things that look wrong:** a parked bike or motorbike taken, someone loitering, a camera covered, turned or
  offline, and, on a GPU, a fall, someone climbing, crouching at a lock, hitting a car, or fighting;
- **counts:** people (or cars) in and out per line, with a daily summary;
- **optional, off by default:** recognise family members and approved guests by face at the door.

It runs on the hardware you have: a probe picks a profile for an NVIDIA GPU (TensorRT or CUDA), a CPU (OpenVINO or
ONNX Runtime) or Apple Silicon (untested). Video never leaves your machine; only the alerts you choose go to Telegram.

> **Status:** a final-year project growing into a product. Read **[what it cannot do yet](docs/limitations.md)** before
> installing. For the whole story with every number: **[final report](docs/final_report.md)**.

## What is proven, and what is not

Measured on public footage only (no home has been tested). Details per rule: **[evidence map](docs/evidence_map.md)**.

| | Evidence on real video | Numbers |
|---|---|---|
| **False alarms** | yes, on three kinds of camera | Clean final test, never seen before, whole pipeline run once: **0 phone alerts in 4.75 hours** of campus footage (MEVA, outdoor, mid-height cameras). Clearly false phone alerts an hour with the GPU profile since 2026-12-19: **street seen from a few floors up (Street Scene) 0**, **ordinary shop, office and mall CCTV (UCF-Crime normal, 6 h) 0.83**, **campus (MEVA, 7.67 h) 0**. Superseded (2026-12-14): 38.5, 6.7 and 0 an hour, nearly all falls of people seen from above. The fix is a change of route, not a better model: retraining the fall model failed (it then missed every real fall), so falls now go to the review list unless you mark a camera `view: eye_level`. The cost: 3 real people knocked down in fight videos wait on the review list instead of ringing your phone |
| People, vehicles, zones, lines, loitering | yes | detector COCO mAP50-95 0.527-0.533; line counts within 3-8 % per day on MOT17 |
| Falls | yes | 28 of 76 real falls (light profiles, 0 false on 81 daily-life clips); 74 of 76 with the GPU video model, which also flags 9 of those 81 clips. **Review list by default**; phone alert only from cameras you mark `view: eye_level` (the video model misfires on cameras looking down) |
| A bike taken | yes, a few | 4 real ride-offs found on public footage; a real theft was never filmed. **Experimental: review list only** |
| Camera moved | yes | 6 of 6 real moves of a pan-tilt camera |
| Fighting | partly | 5 of 5 real fights reach the review list (UCF-Crime); with the GPU profile's December model ~2 normal scenes an hour on busy indoor cameras do too (light profiles: many more); **never sent to your phone** |
| Burglary, theft (other than a bike), vandalism | **no** | 0 of 23 real crimes caught by the rules meant for them (UCF-Crime). Vandalism rule: **experimental, review list only** |
| **Climbing** | GPU profile: half, on sport footage | skeleton rule 0 of 100 real climbing videos (HMDB-51); the GPU profile's video model 14 of 30 unseen clips through the whole system, none on a home camera tested. **Experimental: review list only** |
| Crouching at a lock | no | no public real video exists; stick figures only |
| **Night** | yes, both parts, on public data; not at a home | GPU profile: a night detector (people 0.495 -> 0.560 at night on LLVIP) and the clock that switches to it, right on **97.88 %** of 9,182 BDD100K images (day 99.30 %, night 95.98 %; pass mark set beforehand: 97 %). **Off until you set up each camera** (`configs/night.yaml`): it needs the camera's location or a schedule, and a camera wrongly switched to night loses day accuracy. Other profiles: the day model. No night home-CCTV or infrared video tested |
| Covered / offline camera | no | unit tests only |

## Demo

Recorded on 2026-12-19 from the real pipeline (`accuracy_cuda` profile, Telegram bot in dry-run) watching two public
campus clips replayed as RTSP cameras; `scripts/demo_capture.py` makes all of it again from the same clips. It is a
demo, not a measurement: these clips were already used in the evaluations (`docs/metrics.md`, "README demo run").
The rules are the evaluation rules with one change: the recording was made at 23:12 and the clips are daytime, so
their night hours were moved away from the recording time (otherwise every passer-by would be a night intruder).

**Full run, 59 s ([MP4, 7.9 MB, release asset](https://github.com/MA-jawad/homeguard/releases/download/demo-2026-12-19/homeguard_demo.mp4))**: about four minutes of the two cameras,
the quiet stretches 8x faster and the alert and the digest at real speed (a badge in the corner says which).

![The dashboard's Live tab: both cameras with boxes and track numbers, the drawn zones, and the counting lines with their IN / OUT totals](docs/images/demo/live_tracks_and_counting.png)

_Live tab: every person, bicycle and car the pipeline is tracking, with its track number; the porch and driveway
zones; and the two counting lines with today's IN / OUT, which go up as people cross. About 8 frames a second per
camera were processed._

![The Counts tab next to the daily digest message: the per-line totals in the table and in the message are the same](docs/images/demo/daily_digest_and_counts.png)

_The daily digest (here set to fire during the demo; 21:00 by default) next to the Counts tab, captured the moment
it was sent: per-line IN / OUT totals, then the low-priority events of the day, one line per rule. The table keeps
counting after the message (in this run a bicycle crossed the door line 3 s later)._

_Footage in the GIF, the video and both stills: [MEVA dataset](https://mevadata.org), Kitware Inc.,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (actors filmed with consent); resized, with HomeGuard's
boxes, zones, lines and the drawn phone panel added. The credit is also burnt into every frame._

How a zone and a line work, on a drawn yard:

![Example zones and a gate line on a drawn front yard](docs/images/synthetic_zones.png)

_The example zones and gate line of `configs/zones.yaml` on a drawn (synthetic) front yard. A person is "in" a zone
when the bottom centre of their box is inside it; crossing the gate line upwards counts as coming in. The event
replay test runs the full pipeline on public street video (MOT17) with zones like these and compares its events
with the ones the ground-truth tracks produce (`docs/metrics.md`)._

Try it without a camera or a GPU, in about a minute after installing:

```bash
uv run homeguard selftest --recall     # 27 scenarios: falls, climbs, crouches, bike thefts, vandalism and their look-alikes
uv run homeguard doctor --no-cameras   # what hardware you have, which profile it picked, and why
```

To watch the whole system run on a video file instead of a camera, loop it as an RTSP stream with
`scripts/fake_camera.py` (needs the free [MediaMTX](https://github.com/bluenviron/mediamtx) server in
`~/hg-tools/mediamtx/`) and start `uv run homeguard run --cameras replay --bot-dry-run`: alerts go to the log, and the
dashboard at http://127.0.0.1:8090 shows the live view, events and counts.

## Quick start

Requirements: Linux (tested on Ubuntu), Python 3.12, [uv](https://docs.astral.sh/uv/), git, ~8 GB free disk for the
Python packages and models, and an RTSP camera (most IP cameras, or a phone app such as IP Webcam). For an NVIDIA GPU
you need only the driver; CUDA comes with the packages. Windows, macOS and Docker are not tested yet
(`docs/limitations.md`).

```bash
git clone https://github.com/MA-jawad/homeguard.git && cd homeguard
uv sync                                  # NVIDIA GPU or CPU (~6 min and ~7 GB the first time: PyTorch with CUDA)
uv sync --extra cpu --extra openvino     # instead, on a machine WITHOUT an NVIDIA GPU: CPU-only PyTorch (see below)
uv sync --extra openvino                 # optional: faster on Intel/AMD CPUs
uv sync --extra tensorrt                 # optional: fastest on NVIDIA GPUs (proprietary NVIDIA licence)

uv run homeguard doctor --no-cameras     # what hardware you have and which profile it picked, and why
uv run homeguard selftest --recall       # ~15 s: synthetic falls, climbs, crouches, bike thefts and look-alikes through your rules
uv run homeguard models                  # downloads the public models for your profile (~70 MB; resumable, retried)
uv run homeguard init                    # your cameras, door camera, Telegram, opt-in recognition -> configs/ and .env
uv run homeguard doctor                  # now also checks every camera, and lists any rule that cannot fire
uv run homeguard run --bot-dry-run       # try it without Telegram: alerts are written to the log
uv run homeguard run                     # start for real (Ctrl-C stops cleanly)
```

**CPU-only machines:** after `uv sync --extra cpu --extra openvino`, run the commands below with
`uv run --no-sync homeguard ...` (or `source .venv/bin/activate` once, then plain `homeguard ...`). A plain `uv run`
re-syncs to the default packages and silently swaps in the 7 GB CUDA build of PyTorch (found in the platform test,
2026-11-08).

**Docker (Linux):** `touch .env && docker compose -f docker/compose.yaml --profile cpu up -d` (or `--profile nvidia`
with the NVIDIA Container Toolkit). Configs stay in `configs/`, models and recordings in a `hg-data` volume. Not
built on the development PC (no root there); GitHub Actions builds the CPU image and runs doctor + selftest in it
(`.github/workflows/docker.yml`).

**Windows: untested.** The steps we expect to work are in [`docs/windows.md`](docs/windows.md).

**After `init`, draw your zones.** The shipped rules (driveway, gate line, porch, bike spot) were drawn on a test
video. `init` points them at your first camera with those example shapes as placeholders, so they can fire, but the
shapes are wrong for your view until you redraw them in the dashboard (Zones tab). The crouch rule goes to the door
camera if you name one. `homeguard doctor` warns about any rule that watches a camera you do not run or a zone you
have not drawn.

**What to expect the first time** (measured on a fresh clone with an empty uv cache and no `~/hg-data`, lab PC,
2026-11-08, `docs/metrics.md` "Fresh clone"): `uv sync` 341 s (6.9 GB downloaded), `doctor` 4 s, `selftest` 11 s,
`models` 6 s, `run` watching the camera 8 s after start. Without trained action models (they are not distributed),
fight and fall use the rules alone; the log says so at start.

`init` edits `configs/*.yaml`, which are tracked by git, and keeps the old versions as `*.bak_<time>` (git-ignored).
Before a `git pull`, `git stash` your configs and `git stash pop` after, or keep a `homeguard backup`.

While it runs, the **dashboard** is at http://127.0.0.1:8090 (this machine only): live view, events with snapshot and clip, the review list (possible fights wait there instead of waking you), IN/OUT counts per line, known people and guests, zone/line drawing (saved to `configs/zones.yaml`), and `/health`. `--dashboard-port 0` turns it off.

Models are downloaded on first run into `~/hg-data` (or `HG_DATA_DIR`), never into the repository. TensorRT/OpenVINO versions are built on your machine on first use; building a TensorRT engine can take a few minutes.

Draw zones and lines in the dashboard (or `configs/zones.yaml`, normalised 0–1 coordinates), and choose the alerts and their severity in `configs/rules.yaml`.

## Hardware profiles

`homeguard doctor` shows the chosen profile and why. Profiles are tried top to bottom (`configs/profiles.yaml`). Speeds
were measured on one machine (Xeon w5-2565X, RTX 2000 Ada 16 GB), `docs/metrics.md`:

| Profile | When | Models | Measured |
|---|---|---|---|
| `accuracy` / `accuracy_cuda` | NVIDIA GPU, 12 GB+ | YOLO26x at 960, YOLO26x-pose, video fall / fight models if you trained them (not distributed) | one camera at 10 fps processed 2.7x faster than real time with every model on |
| `nvidia_tensorrt` | NVIDIA GPU, 4 GB+, TensorRT | YOLO26m, 640, FP16 | 4.6 ms per frame; 4 cameras ~15 fps each |
| `nvidia_cuda` | NVIDIA GPU, 4 GB+ | YOLO26m, 640, FP16, PyTorch | 5.4 ms per frame; 4 cameras ~10.8 fps each |
| `nvidia_small` | NVIDIA GPU, 1.5 GB+ | YOLO26s, 640 | not benchmarked separately |
| `cpu_openvino` | CPU, 4+ cores, OpenVINO | YOLO26s | 14.6 ms per frame on 4 cores; two 1080p cameras ~5.7 fps each |
| `cpu_onnx` | anything else | YOLO26n, ONNX Runtime | 10 ms per frame (36 threads) |
| `apple_mps` | Apple Silicon | YOLO26s, MPS | untested (no Mac available) |

**The CPU profiles run detection only:** zones, lines, loitering, bikes and camera tampering work; the pose-based
alerts (fall, climbing, crouching, fighting, vandalism) need an NVIDIA GPU (or, untested, Apple Silicon).

## Privacy

- Recognition of known people is **opt-in and off by default**. When on, face/body embeddings are stored **encrypted** (key in `.env`), guests expire, and an unknown person's samples are deleted after 2 days unless you approve them. See the consent note in `docs/decisions.md`.
- Snapshots and clips are deleted after 14 days (or above 20 GB), configurable in `configs/storage.yaml`.
- Point cameras at your own property; avoid recording neighbours and the street.

## Licences

HomeGuard is AGPL-3.0-or-later (it uses Ultralytics YOLO, AGPL-3.0). Several datasets and backbones used during
development are for non-commercial research only, which is why the models trained on them are not distributed. Read
[`docs/licenses.md`](docs/licenses.md) before any commercial use.

## Documentation

- [Final report](docs/final_report.md): the project end to end, every headline number with its data and date
- [Evidence map](docs/evidence_map.md): per alert rule, what is proven on real video and what is not
- [Limitations](docs/limitations.md): what it cannot do, in plain words
- [Metrics](docs/metrics.md), [decisions](docs/decisions.md), [licences](docs/licenses.md), [roadmap](docs/ROADMAP.md)

## What reaches your phone

| Severity | Examples | Telegram |
|---|---|---|
| HIGH | someone at the gate at night, crouching at a door, a fall on a camera marked `view: eye_level`, camera covered | Instant alert |
| LOW | a person in the driveway by day, loitering | Daily digest only (one line per rule) |
| REVIEW | possible fight (the model is weak); the **experimental** rules: climbing, a parked bike taken, vandalism (no real-video evidence that they catch the real thing) | Dashboard only; the digest says how many wait |

Every event is stored and shown on the dashboard, whatever its route. The table lives in `src/homeguard/events/policy.py`, and each rule's severity in `configs/rules.yaml`. A rule marked `experimental: true` there always goes to the review list; set it to `false` to get phone alerts from it. The "allow as guest" buttons come with instant alerts only.

## Shutdowns and long jobs

A hard kill or power cut should cost a few seconds of work, not your data. `homeguard run` recovers by itself at the next start:

- **Database:** SQLite's write-ahead log repairs it when it is opened. Committed events, line counts and queued alerts survive.
- **Alerts:** the outbox delivers what was left, oldest first. Delivery is at-least-once, so one alert may arrive twice after a kill. Alerts older than 24 h are marked failed instead of sent.
- **Clips, snapshots, configs and engines** are written to a `.part` file and renamed when complete, so a half-written file never looks finished. Leftovers are deleted at start-up.
- **Clips being recorded:** while an event records, its frames also go to a spool on disk. The next start rebuilds the clip, which ends at the kill. Rebuilding adds a few seconds to that start.
- **What a kill does lose:** events still waiting in the in-memory writer queue (2 of 449 in the test) and rule timers (a cooldown restarts, so a repeat alert is possible).

**Long jobs should be restartable.** The lab PC can go down at any time, so write new long jobs to resume, and commit finished work before starting the next long run. Today:

| Job | After an interruption |
|---|---|
| Dataset downloads (`training/download_*.py`, `prepare_night_mix.py`) | Re-run: finished files are skipped, partial ones are resumed or fetched again |
| TensorRT / ONNX exports | Re-run: an unfinished export is not reused |
| `training/finetune_*.py` (older night experiments) | **Starts over.** Ultralytics saves `last.pt` every epoch, so `YOLO("last.pt").train(resume=True)` can continue by hand |
| `scripts/eval_long_footage.py --name <run>` | Re-run: finished clips are kept and skipped |
| `scripts/eval_events.py` | **Starts over** from the first clip (results are written at the end) |
| `training/train_detector.py` and the queues (`training/start_background.py`) | Re-run: resumes from the last finished epoch |
| `scripts/bench_*.py` | Start over; each result file is written when its run ends |

## What to back up

```bash
uv run homeguard backup                       # -> ~/hg-data/backups/homeguard_<stamp>.tar (local only, never uploaded)
uv run homeguard restore <file>.tar --verify-only
uv run homeguard restore <file>.tar           # on a new machine; --force replaces existing files
```

| Back up | Why | In `homeguard backup` |
|---|---|---|
| database (`~/hg-data/db/homeguard.sqlite`) | events, people, guests, encrypted face/body vectors | yes (consistent snapshot, safe while running) |
| `configs/*.yaml` | your cameras, drawn zones and lines, rules | yes |
| `~/hg-data/private/` | the enrolled face gallery | yes |
| `~/hg-data/weights/actions/` | models trained on this machine | yes |
| **`.env`** | bot token and **HG_EMBEDDING_KEY** | **no, on purpose**: keep the key in a password manager. Without it the backed-up vectors cannot be read; with it, anyone holding the archive could read them |
| public models, TensorRT/ONNX/OpenVINO exports, clips | downloaded again / rebuilt per machine / large | no |

Every archive starts with `MANIFEST.json`: each file's path, size and SHA-256. Restore checks all of them before writing
anything, refuses paths outside its folders, and keeps any replaced file as `<name>.before-restore`.

## Development

```bash
uv sync --extra tensorrt --extra openvino   # (--extra cpu instead of tensorrt on a machine without NVIDIA)
uv run pytest            # CPU-only tests also run on GitHub Actions
```

Layout: `src/homeguard/` (runtime, ingest, vision, events, storage, bot, pipeline, cli), `configs/`, `scripts/` (benchmarks and evaluations), `training/` (dataset preparation), `docs/` (decisions, metrics, concepts per phase).
