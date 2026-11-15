"""Replay clips through the run-time video action models with and without the camera-motion veto.

    uv run --no-sync python scripts/camera_motion_replay.py --out replay.json clip1.avi clip2.avi ...

It uses the same code path as the live pipeline (homeguard.pipeline.guarded_actions with VideoActionDetector and
CameraMotion) on every 3rd frame (10 fps for 30 fps video). One made-up person is always "in view", so this counts
MODEL firings (like training/video_finetune.py test), not alerts: the live pipeline also needs a real person in
view and the rule's 2 s debounce. A firing episode = the model's observation appearing after at least 1 s without.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2

from homeguard.config import data_dir
from homeguard.pipeline import guarded_actions
from homeguard.vision.camera_motion import CameraMotion
from homeguard.vision.video_actions import VideoActionDetector

KINDS = ("fall", "fight", "climb", "crouch", "run", "fast_limb")
PERSON = [SimpleNamespace(track_id=1, box=(0, 0, 10, 40))]


class NoSkeletons:
    """Stands in for ActionMonitor: this replay looks at the video models only."""

    def reset_camera(self, camera: str) -> None:
        pass

    def update(self, camera: str, t: float, people: list) -> list:
        return []


def replay(clip: Path, video: VideoActionDetector, veto: bool) -> dict:
    video.reset("cam")
    motion = CameraMotion() if veto else None
    cap = cv2.VideoCapture(str(clip))
    rate = cap.get(cv2.CAP_PROP_FPS) or 30.0
    episodes: dict[str, list[float]] = {k: [] for k in video.kinds()}
    last_seen = {k: -10.0 for k in video.kinds()}
    veto_s, moving_s, i = 0.0, 0.0, 0
    while cap.grab():
        if i % 3 == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            t = i / rate
            for a in guarded_actions(motion, NoSkeletons(), video, KINDS, "cam", t, frame, PERSON, PERSON):
                if t - last_seen[a.kind] > 1.0:
                    episodes[a.kind].append(round(t, 1))
                last_seen[a.kind] = t
            if motion is not None:
                st = motion.cams["cam"]
                veto_s += 3 / rate if t - st.last_moving <= motion.cfg.hold_s else 0.0
                moving_s += 3 / rate if st.last_moving == t else 0.0
        i += 1
    return {"episodes": episodes, "veto_s": round(veto_s, 1), "moving_s": round(moving_s, 1), "clip_s": round(i / rate, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="*", type=Path)
    ap.add_argument("--list", type=Path, help="a text file with one clip path per line")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    clips = list(args.clips) + ([Path(ln) for ln in args.list.read_text().splitlines() if ln.strip()] if args.list else [])
    actions = data_dir() / "weights" / "actions"
    video = VideoActionDetector.from_weights({"fight": actions / "video_fight_videomae_hmdb.pt",
                                              "fall": actions / "video_fall_videomae_hmdb.pt"})
    out = {}
    for clip in clips:
        out[str(clip)] = {"veto_off": replay(clip, video, veto=False), "veto_on": replay(clip, video, veto=True)}
        print(clip.name, json.dumps(out[str(clip)]), flush=True)
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
