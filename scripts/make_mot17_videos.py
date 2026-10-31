"""Turn MOT17 static-camera sequences (public) into looping H.264 videos for fake RTSP cameras.

    uv run python scripts/make_mot17_videos.py               # MOT17-02, 04, 09 -> ~/hg-data/videos/

Same encoding as make_coco_video.py: 1 s GOP and no B-frames, like most IP cameras, at the
sequence's own frame rate and size (1920x1080, 30 fps), so the multi-camera test sees real
pedestrians at real camera resolution.
"""

from __future__ import annotations

import argparse
import configparser
import subprocess

import imageio_ffmpeg

from homeguard.config import data_dir

SEQUENCES = ("MOT17-02", "MOT17-04", "MOT17-09")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequences", nargs="+", default=list(SEQUENCES))
    args = parser.parse_args()
    out_dir = data_dir() / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    for seq in args.sequences:
        seq_dir = data_dir() / "datasets" / "MOT17" / "train" / seq
        info = configparser.ConfigParser()
        info.read(seq_dir / "seqinfo.ini")
        fps = info["Sequence"]["frameRate"]
        out = out_dir / f"{seq}.mp4"
        subprocess.run([
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-framerate", fps, "-i", str(seq_dir / "img1" / "%06d.jpg"),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-g", fps, "-bf", "0", str(out),
        ], check=True)
        print(f"{seq}: {out} ({out.stat().st_size / 1e6:.1f} MB, {fps} fps)")


if __name__ == "__main__":
    main()
