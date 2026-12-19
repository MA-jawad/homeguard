"""Still photos become frozen clips for the recall suite's look-alike part (homeguard.recall_stills)."""

import cv2
import numpy as np


def test_a_still_photo_becomes_a_frozen_clip_cropped_around_the_person(tmp_path, monkeypatch):
    monkeypatch.setenv("HG_DATA_DIR", str(tmp_path))
    from homeguard import recall_stills

    photo = tmp_path / "datasets" / "roboflow_climb" / "set" / "a.jpg"
    photo.parent.mkdir(parents=True)
    img = np.zeros((480, 800, 3), np.uint8)
    img[100:300, 400:500] = 255  # the "person"
    cv2.imwrite(str(photo), img)

    clip = recall_stills.frozen_clip("climbing_fence_standing", 0, {"file": "set/a.jpg", "box": [400, 100, 500, 300]})

    cap = cv2.VideoCapture(str(clip))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    assert len(frames) == recall_stills.SECONDS * recall_stills.FPS
    # half a body of context each side: 200 wide x 400 tall around the 100 x 200 box, long side scaled to 640
    assert frames[0].shape[:2] == (640, 320)
    assert np.abs(frames[0].astype(int) - frames[-1].astype(int)).mean() < 1.0  # nothing moves
    assert recall_stills.frozen_clip("climbing_fence_standing", 0, {"file": "set/a.jpg"}) == clip  # cached


def test_a_still_without_a_box_is_used_whole(tmp_path, monkeypatch):
    monkeypatch.setenv("HG_DATA_DIR", str(tmp_path))
    from homeguard import recall_stills

    photo = tmp_path / "datasets" / "roboflow_climb" / "b.jpg"
    photo.parent.mkdir(parents=True)
    cv2.imwrite(str(photo), np.full((300, 400, 3), 90, np.uint8))
    clip = recall_stills.frozen_clip("trespasser_empty", 1, {"file": "b.jpg"})
    ok, f = cv2.VideoCapture(str(clip)).read()
    assert ok and f.shape[:2] == (480, 640)
