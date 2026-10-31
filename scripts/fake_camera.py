"""Pretend to be an RTSP camera by looping a video file: rtsp://localhost:8554/cam1.

Two programs work together:
  - MediaMTX is a small RTSP server. It does not read files; it relays streams that are
    "published" to it, to any number of clients.
  - ffmpeg reads the video in real time (-re), loops it forever, and publishes it to MediaMTX
    without re-encoding (-c copy), so it costs almost no CPU.
This lets us test the whole pipeline (reconnects included: just stop this script) without a
phone or real camera, and with public footage only.

    uv run python scripts/fake_camera.py                          # loops ~/hg-data/videos/coco_loop.mp4
    uv run python scripts/fake_camera.py --video some.mp4 --path cam2
    uv run python scripts/fake_camera.py --streams mot02=~/hg-data/videos/MOT17-02.mp4 mot04=...   # several cameras
MediaMTX binary: ~/hg-tools/mediamtx/mediamtx (override with HG_TOOLS_DIR). Ctrl-C stops both.
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging

log = logging.getLogger("fake_camera")

# Only RTSP over TCP on localhost: the lab PC is shared, so the stream must not be reachable
# from the network, and the HLS/WebRTC/RTMP/SRT/MoQ servers MediaMTX starts by default are not needed.
MEDIAMTX_CONFIG = """\
logLevel: warn
rtsp: true
rtspTransports: [tcp]
rtspAddress: 127.0.0.1:{port}
rtmp: false
hls: false
webrtc: false
srt: false
moq: false
paths:
  all_others:
"""


def mediamtx_exe() -> Path:
    tools = Path(os.environ.get("HG_TOOLS_DIR", Path.home() / "hg-tools")).expanduser()
    name = "mediamtx.exe" if os.name == "nt" else "mediamtx"
    return tools / "mediamtx" / name


def wait_for_port(port: int, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.1)
    return False


def start_publisher(video: Path, url: str) -> subprocess.Popen:
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
        "-re",                  # read at the video's own frame rate, like a live camera
        "-stream_loop", "-1",   # loop forever
        "-i", str(video),
        "-c", "copy",           # no re-encode: the file is already H.264
        "-f", "rtsp", "-rtsp_transport", "tcp", url,
    ]
    return subprocess.Popen(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, default=data_dir() / "videos" / "coco_loop.mp4")
    parser.add_argument("--path", default="cam1", help="stream name in the URL")
    parser.add_argument("--port", type=int, default=8554)
    parser.add_argument("--streams", nargs="+", metavar="PATH=VIDEO",
                        help="serve several cameras at once from one MediaMTX (replaces --video/--path)")
    args = parser.parse_args()
    setup_logging()

    streams = {args.path: args.video}
    if args.streams:
        streams = {}
        for item in args.streams:
            path, _, video = item.partition("=")
            streams[path] = Path(video).expanduser()
    for video in streams.values():
        if not video.is_file():
            raise SystemExit(f"video not found: {video} (run scripts/make_coco_video.py / make_mot17_videos.py)")
    exe = mediamtx_exe()
    if not exe.is_file():
        raise SystemExit(f"MediaMTX not found at {exe}; see docs/decisions.md for the download steps")

    cfg = data_dir() / "tmp" / "mediamtx_fake_camera.yml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(MEDIAMTX_CONFIG.format(port=args.port), encoding="utf-8")

    # cwd in hg-data: MediaMTX may write files (e.g. TLS certs) next to where it runs, never in the repo.
    server = subprocess.Popen([str(exe), str(cfg)], cwd=cfg.parent)
    publishers: dict[str, subprocess.Popen | None] = {path: None for path in streams}
    try:
        if not wait_for_port(args.port, timeout_s=5):
            raise SystemExit(f"MediaMTX did not open port {args.port}")
        for path, video in streams.items():
            log.info("serving %s as rtsp://127.0.0.1:%d/%s", video.name, args.port, path)
        log.info("Ctrl-C to stop")
        while True:
            if server.poll() is not None:
                raise SystemExit(f"MediaMTX exited with code {server.returncode}")
            # If an ffmpeg dies (e.g. the server restarted), start it again after a short pause.
            for path, proc in publishers.items():
                if proc is None or proc.poll() is not None:
                    if proc is not None:
                        log.warning("publisher %s exited with code %s; restarting", path, proc.returncode)
                        time.sleep(1)
                    publishers[path] = start_publisher(streams[path], f"rtsp://127.0.0.1:{args.port}/{path}")
            time.sleep(0.5)
    except KeyboardInterrupt:
        log.info("stopping")
    finally:
        for proc in [*publishers.values(), server]:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    main()
