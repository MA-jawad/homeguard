"""Demo clip: the day detector and the night detector side by side on the same night footage.

    uv run --no-sync python scripts/demo_night.py                  # CAUCAFall 0-lux infrared clips (CC BY 4.0)
    uv run --no-sync python scripts/demo_night.py --source llvip   # LLVIP night frames: NOT for publication

Left: accuracy_day.pt, right: accuracy_night.pt (the LLVIP night model the clock router switches to), each run
on every frame at the same settings (960 px, FP16, confidence 0.35), detector only (no tracking or rules), with
its own boxes and the number of people it found in that frame.

Sources:
  caucafall (default): CAUCAFall (Universidad del Cauca, Eraso et al. 2022, CC BY 4.0), subjects 6 and 8, the
    two recorded at 0 lux, so the camera is in infrared (black and white). The clips were fixed BEFORE either
    model was run on them: activities "Walk" and "Fall forward" of both subjects. Redistributable with credit.
  llvip: LLVIP visible-light night frames (Jia et al. 2021): academic / non-commercial use only, access through a
    form, nothing in the terms grants redistribution. The output is named *_NOT_FOR_PUBLICATION and is for the
    owner's own viewing; it must not be uploaded or committed.

The figures in the caption are the measured ones (docs/metrics.md); what the clip shows is a demonstration on a
handful of clips, not a measurement.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_capture as dc  # noqa: E402

from homeguard.config import data_dir  # noqa: E402
from homeguard.vision.detect import Detector, load_detector_config  # noqa: E402

SIZE, TOP_H, CAP_H, FOOTER_H = (1920, 1080), 96, 230, 40
PANEL_W = 940
CAUCA = data_dir() / "datasets" / "caucafall" / "raw" / "Dataset CAUCAFall" / "CAUCAFall"
CAUCA_CLIPS = [("Subject.6", "Walk"), ("Subject.6", "Fall forward"), ("Subject.8", "Walk"), ("Subject.8", "Fall forward")]
CAPTION = [
    "Measured: people mAP50-95 0.495 (day model) -> 0.560 (night model) on the LLVIP night test set (pre-registered, run once).",
    "The clock that switches a camera to it was right for 97.88 % of 9,182 BDD100K images (day 99.30 %, night 95.98 %).",
    "Opt-in per camera (configs/night.yaml), off by default. Never measured on a home camera or on infrared:",
    "this clip is a demonstration on a few infrared clips, not a measurement.",
]
CREDITS = {
    "caucafall": "Footage: CAUCAFall, Universidad del Cauca (Eraso et al., 2022), CC BY 4.0; subjects 6 and 8, recorded "
                 "at 0 lux (infrared).  Boxes: HomeGuard's detectors.",
    "llvip": "LLVIP (Jia et al., ICCV 2021 workshops), academic / non-commercial use only.  NOT FOR PUBLICATION.",
}


def sources(kind: str, limit_frames: int) -> list[tuple[str, list[np.ndarray], float]]:
    """(label, frames, fps) per clip."""
    out = []
    if kind == "caucafall":
        for subject, activity in CAUCA_CLIPS:
            video = next((CAUCA / subject / activity).glob("*.avi"))
            cap = cv2.VideoCapture(str(video))
            fps, frames = cap.get(cv2.CAP_PROP_FPS) or 20.0, []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(f)
            cap.release()
            out.append((f"{subject.replace('.', ' ')}, {activity.lower()}, 0 lux", frames, fps))
    else:  # LLVIP visible test frames are numbered stills from a few night scenes: play them in order
        folder = data_dir() / "datasets" / "llvip" / "LLVIP" / "visible" / "test"
        files = sorted(folder.glob("*.jpg"))[:limit_frames]
        out.append(("LLVIP visible test frames, in file order", [cv2.imread(str(f)) for f in files], 4.0))
    return out


def detections(det: Detector, frame: np.ndarray) -> list[tuple[str, tuple[int, int, int, int], float]]:
    d = det.detect(frame)
    names = d.data.get("class_name", ["?"] * len(d))
    return [(str(n), tuple(int(v) for v in box), float(c)) for n, box, c in zip(names, d.xyxy, d.confidence)]


def panel(frame: np.ndarray, boxes: list, title: str) -> Image.Image:
    h, w = frame.shape[:2]
    scale = PANEL_W / w
    img = Image.fromarray(cv2.cvtColor(cv2.resize(frame, (PANEL_W, int(h * scale))), cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    people = 0
    for name, (x1, y1, x2, y2), conf in boxes:
        colour = (60, 220, 90) if name == "person" else (80, 170, 255)
        people += name == "person"
        d.rectangle([x1 * scale, y1 * scale, x2 * scale, y2 * scale], outline=colour, width=4)
        d.text((x1 * scale + 4, max(0, y1 * scale - 24)), f"{name} {conf:.2f}", fill=colour, font=dc.font(18, bold=True))
    d.rectangle([0, 0, PANEL_W, 40], fill=(0, 0, 0))
    d.text((12, 8), title, fill=(255, 255, 255), font=dc.font(20, bold=True))
    label = f"people found: {people}"
    d.text((PANEL_W - 12 - d.textlength(label, font=dc.font(20, bold=True)), 8), label,
           fill=(60, 220, 90) if people else (230, 120, 100), font=dc.font(20, bold=True))
    return img


def frame_image(left: Image.Image, right: Image.Image, clip_label: str, credit: str, observed: str) -> Image.Image:
    out = Image.new("RGB", SIZE, (12, 16, 22))
    d = ImageDraw.Draw(out)
    d.text((26, 18), "Night model, opt-in per camera: day detector vs night detector on the same frames",
           fill=(255, 255, 255), font=dc.font(30, bold=True))
    d.text((26, 60), clip_label, fill=(170, 180, 190), font=dc.font(20))
    y = TOP_H
    out.paste(left, (13, y))
    out.paste(right, (SIZE[0] - 13 - PANEL_W, y))
    cy = SIZE[1] - FOOTER_H - CAP_H + 30
    for k, line in enumerate(reversed(observed.split("\n"))):
        d.text((26, cy - 46 - 34 * k), line, fill=(140, 220, 160), font=dc.font(23, bold=True))
    for k, line in enumerate(CAPTION):
        d.text((26, cy + 34 * k), line, fill=(230, 232, 236) if k < 2 else (255, 205, 120), font=dc.font(23))
    d.rectangle([0, SIZE[1] - FOOTER_H, SIZE[0], SIZE[1]], fill=(0, 0, 0))
    d.text((14, SIZE[1] - FOOTER_H + 10), credit, fill=(205, 205, 205), font=dc.font(17))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["caucafall", "llvip"], default="caucafall")
    parser.add_argument("--llvip-frames", type=int, default=160)
    args = parser.parse_args()
    base = load_detector_config(imgsz=960, half=True, conf=0.35, device="cuda:0")
    day = Detector(replace(base, model="accuracy_day.pt"))
    night = Detector(replace(base, model="accuracy_night.pt"))
    run = data_dir() / "demo" / f"night_{args.source}"
    frames_dir = run / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.jpg"):
        old.unlink()
    # Pass 1: both models on every shown frame. Pass 2 draws, with the whole clip's tally in the caption, so the
    # clip says plainly what it shows (on infrared the two models may well find the same people).
    shown, tally, fps_out = [], {"frames": 0, "day_person_frames": 0, "night_person_frames": 0}, 10
    for label, frames, fps in sources(args.source, args.llvip_frames):
        step = max(1, round(fps / fps_out))  # show the clip at real speed at 10 fps
        for f in frames[::step]:
            bd, bn = detections(day, f), detections(night, f)
            tally["frames"] += 1
            tally["day_person_frames"] += any(n == "person" for n, _, _ in bd)
            tally["night_person_frames"] += any(n == "person" for n, _, _ in bn)
            shown.append((label, f, bd, bn))
        tally[label] = len(frames[::step])
    observed = (f"In this clip: day model found a person in {tally['day_person_frames']} of {tally['frames']} frames, "
                f"night model in {tally['night_person_frames']}.")
    if args.source == "caucafall":
        observed += "\nThese infrared frames are bright and clear; the measured gain below is for visible-light low light."
    paths = []
    for label, f, bd, bn in shown:
        img = frame_image(panel(f, bd, "Day model (accuracy_day.pt)"), panel(f, bn, "Night model (accuracy_night.pt)"),
                          label, CREDITS[args.source], observed)
        p = frames_dir / f"{len(paths):05d}.jpg"
        img.save(p, quality=90)
        paths.append(p)
    name = "homeguard_night.mp4" if args.source == "caucafall" else "homeguard_night_llvip_NOT_FOR_PUBLICATION.mp4"
    mp4 = data_dir() / "demo" / name
    dc.encode(paths, mp4, fps_out, SIZE[0])
    result = {"mp4": str(mp4), "mp4_mb": round(mp4.stat().st_size / 1e6, 2), "mp4_seconds": round(len(paths) / fps_out, 1),
              "tally_not_a_measurement": tally}
    (run / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
