# Installing HomeGuard

The README has the three short paths. This page has the details, the traps and what to expect.

## Requirements

Linux (tested on Ubuntu), Python 3.12, [uv](https://docs.astral.sh/uv/), git, ~8 GB free disk for the Python packages
and models, and an RTSP camera (most IP cameras, or a phone app such as IP Webcam). For an NVIDIA GPU you need only
the driver; CUDA comes with the packages. Windows, macOS and Docker are not tested on a real machine yet
(`docs/limitations.md`); the Windows steps we expect to work are in [`windows.md`](windows.md).

## All the commands, in order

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

## The CPU-only trap: `uv run --no-sync`

After `uv sync --extra cpu --extra openvino`, run every command as `uv run --no-sync homeguard ...` (or
`source .venv/bin/activate` once, then plain `homeguard ...`). A plain `uv run` re-syncs to the default packages and
silently swaps in the 7 GB CUDA build of PyTorch (found in the platform test, 2026-11-08).

## Docker (Linux)

`touch .env && docker compose -f docker/compose.yaml --profile cpu up -d` (or `--profile nvidia` with the NVIDIA
Container Toolkit). Configs stay in `configs/`, models and recordings in a `hg-data` volume. Not built on the
development PC (no root there); GitHub Actions builds the CPU image and runs doctor + selftest in it
(`.github/workflows/docker.yml`).

## After `init`: draw your zones

The shipped rules (driveway, gate line, porch, bike spot) were drawn on a test video. `init` points them at your first
camera with those example shapes as placeholders, so they can fire, but the shapes are wrong for your view until you
redraw them in the dashboard (Zones tab, http://127.0.0.1:8090) or in `configs/zones.yaml` (normalised 0-1
coordinates). The crouch rule goes to the door camera if you name one. Choose the alerts and their severity in
`configs/rules.yaml`. `homeguard doctor` warns about any rule that watches a camera you do not run or a zone you have
not drawn.

## What to expect the first time

Measured on a fresh clone with an empty uv cache and no `~/hg-data`, lab PC, 2026-11-08 (`docs/metrics.md` "Fresh
clone"): `uv sync` 341 s (6.9 GB downloaded), `doctor` 4 s, `selftest` 11 s, `models` 6 s, `run` watching the camera
8 s after start. TensorRT builds its engines for your GPU on the first start (about 8 minutes; later starts take 5 s).
Without trained action models (they are not distributed), fight and fall use the rules alone; the log says so at
start.

Models are downloaded on first run into `~/hg-data` (or `HG_DATA_DIR`), never into the repository. TensorRT and
OpenVINO versions are built on your machine on first use.

## Updating: keep your configs

`init` and the dashboard edit `configs/*.yaml`, which are tracked by git, and keep the old versions as
`*.bak_<time>` (git-ignored). Before a `git pull`, `git stash` your configs and `git stash pop` after, or keep a
`homeguard backup` ([`operations.md`](operations.md)).
