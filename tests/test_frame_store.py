"""The task 2 frame store: a video is decoded once to JPEG frames on disk, and a window reads only its own frames."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))


def make_video(path: Path, seconds: float = 4.0, fps: int = 25) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 240))
    for k in range(int(seconds * fps)):
        frame = np.full((240, 320, 3), (k * 2) % 256, np.uint8)  # brightness encodes the frame number
        w.write(frame)
    w.release()


def test_store_then_window_reads_the_right_frames(tmp_path, monkeypatch):
    import train_actions_large as tal

    monkeypatch.setattr(tal, "STORE", tmp_path / "store")
    tal.STORE.mkdir()
    video = tmp_path / "clip.avi"
    make_video(video)
    tal.store_video(("clip", str(video)))
    assert tal.store_file("clip").exists() and tal.bytes_file("clip").exists()
    assert not list(tal.STORE.glob("*.part*")), "no half-written files left"
    store = tal.FrameStore("clip")
    assert len(store) == 32                       # 4 s at 8 fps
    win = store.window(3.0)
    assert win.shape == (tal.T, tal.STORE_SIZE, tal.STORE_SIZE, 3)
    assert win[0].mean() < win[-1].mean()         # frames come out in time order
    assert store.window(0.5) is None              # shorter than 16 frames before t = 0.5 s


def test_first_layout_is_converted_without_decoding_again(tmp_path, monkeypatch):
    import train_actions_large as tal

    monkeypatch.setattr(tal, "STORE", tmp_path / "store")
    tal.STORE.mkdir()
    blobs = [cv2.imencode(".jpg", np.full((8, 8, 3), v, np.uint8))[1].tobytes() for v in (10, 200)]
    offsets = np.cumsum([0] + [len(b) for b in blobs])
    np.savez(tal.old_store_file("old"), t=np.array([0.0, 0.125]), offsets=offsets,
             data=np.frombuffer(b"".join(blobs), np.uint8), key="old")
    tal.store_video(("old", "/nonexistent/video.mp4"))  # must not try to open the video
    assert not tal.old_store_file("old").exists()
    store = tal.FrameStore("old")
    assert store.frame(0).mean() < 50 < store.frame(1).mean()


def test_frames_of_gives_the_same_frames_while_dropping_its_page_cache(tmp_path, monkeypatch):
    import video_actions as va

    video = tmp_path / "clip.avi"
    make_video(video, seconds=14.0)  # 350 frames: crosses the every-300-frames drop
    cap, plain = cv2.VideoCapture(str(video)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        plain.append(f)
    dropped = []
    monkeypatch.setattr(va, "drop_cache", lambda p, real=va.drop_cache: (dropped.append(p), real(p)))
    got = [f for _, f in va.frames_of(video)]
    assert len(got) == len(plain) and all(np.array_equal(a, b) for a, b in zip(got, plain))
    assert len(dropped) == 2, "once mid-way, once at the end"
    va.drop_cache(tmp_path / "missing.avi")  # a vanished file is not an error
