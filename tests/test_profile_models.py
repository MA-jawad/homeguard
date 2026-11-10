"""Profile model overrides: a locally trained detector is used only when its file exists, and the log says which."""

from homeguard.runtime.profiles import Profile, resolve_models


def profile() -> Profile:
    return Profile(name="accuracy", description="t", requires={},
                   detector={"model": "yolo26x.pt", "imgsz": 960},
                   models={"detector_local": "accuracy_day.pt", "pose_model": "yolo26x-pose.pt",
                           "reid_weights": "osnet_ain_market.pth"})


def test_local_detector_used_when_present(tmp_path):
    (tmp_path / "accuracy_day.pt").write_bytes(b"x")
    (tmp_path / "osnet").mkdir()
    (tmp_path / "osnet" / "osnet_ain_market.pth").write_bytes(b"x")
    det, models, notes = resolve_models(profile(), tmp_path)
    assert det["model"] == "accuracy_day.pt" and det["imgsz"] == 960
    assert models == {"pose_model": "yolo26x-pose.pt", "reid_weights": "osnet_ain_market.pth"}
    assert "locally trained" in notes[0]


def test_falls_back_to_public_models(tmp_path):
    det, models, notes = resolve_models(profile(), tmp_path)
    assert det["model"] == "yolo26x.pt"
    assert "reid_weights" not in models  # the public MSMT17 weights are used instead
    assert any("not found" in n for n in notes) and len(notes) == 2
