"""Documentation figures drawn from SYNTHETIC people and scenes, so the repository holds no dataset frames.

    uv run --no-sync python scripts/make_synthetic_figures.py

Why: the old figures showed Market-1501 pedestrians (research-use terms, real faces) and MOT17 frames (CC BY-NC-SA).
They cannot go into a public repository (docs/licenses.md). These replacements show the same mechanisms:
- docs/images/synthetic_zones.png: the example zones and gate line of configs/zones.yaml on a drawn front yard;
- docs/images/synthetic_reid_ranked.png: OSNet's top-10 matches for 5 drawn people (green = same person,
  red = someone else), computed by the real ReID model (configs/reid.yaml) on the drawn crops;
- docs/images/synthetic_identity_demo.png: one simulated day of IdentityResolver (door camera names 4 people, then
  they and 4 strangers appear on other cameras), run with configs/identity.yaml, exactly as
  scripts/demo_reid_identity.py does on Market-1501.
The drawn people are simple: a coloured shirt, trousers, skin, hair and maybe a bag. That is on purpose: OSNet
mostly matches clothes, so people in the same shirt are its typical mistake, and the figures show that. The numbers
in docs/metrics.md still come from the real datasets; these pictures carry no numbers.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from homeguard.config import CONFIG_DIR, REPO_ROOT, data_dir, load_yaml

sys.path.insert(0, str(Path(__file__).parent))

OUT = REPO_ROOT / "docs" / "images"
CROPS = data_dir() / "tmp" / "synthetic_people"
SEED = 0
# BGR colours. Several shirts are shared by two people on purpose (the look-alikes ReID confuses).
SHIRTS = [(40, 40, 200), (200, 60, 40), (40, 180, 230), (60, 160, 60), (230, 230, 230), (30, 30, 30),
          (150, 60, 150), (0, 120, 240), (180, 180, 60), (90, 90, 90)]
TROUSERS = [(40, 30, 20), (120, 80, 40), (60, 60, 60), (200, 200, 200), (30, 60, 110), (20, 20, 20)]
SKINS = [(150, 180, 225), (110, 145, 190), (70, 100, 140), (45, 70, 100)]
HAIRS = [(20, 20, 20), (30, 60, 100), (150, 180, 200), (60, 60, 60)]


@dataclass(frozen=True)
class Look:
    shirt: tuple
    trousers: tuple
    skin: tuple
    hair: tuple
    stripes: bool
    bag: tuple | None


def make_people(n: int, rng: np.random.Generator) -> list[Look]:
    people = []
    for i in range(n):
        bag = tuple(int(c) for c in rng.integers(20, 220, 3)) if rng.random() < 0.35 else None
        people.append(Look(SHIRTS[i % len(SHIRTS)], TROUSERS[int(rng.integers(len(TROUSERS)))],
                           SKINS[int(rng.integers(len(SKINS)))], HAIRS[int(rng.integers(len(HAIRS)))],
                           bool(rng.random() < 0.25), bag))
    return people


def person_crop(look: Look, camera: int, rng: np.random.Generator) -> np.ndarray:
    """A 256x128 crop of one drawn person, as a camera would cut it: background, light and pose vary per view."""
    bg_base = np.array([[120, 125, 130], [95, 110, 100], [150, 140, 125]][camera % 3], np.float32)
    img = np.clip(bg_base + rng.normal(0, 12, (256, 128, 3)), 0, 255).astype(np.uint8)
    cx = 64 + int(rng.integers(-8, 9))
    top = 18 + int(rng.integers(-6, 7))
    stride = int(rng.integers(0, 14))  # legs apart while walking
    cv2.ellipse(img, (cx, top + 18), (13, 16), 0, 0, 360, look.skin, -1)                      # head
    cv2.ellipse(img, (cx, top + 10), (14, 10), 0, 180, 360, look.hair, -1)                    # hair
    torso = np.array([[cx - 22, top + 36], [cx + 22, top + 36], [cx + 19, top + 120], [cx - 19, top + 120]])
    cv2.fillPoly(img, [torso], look.shirt)
    if look.stripes:
        for y in range(top + 44, top + 118, 12):
            cv2.line(img, (cx - 21, y), (cx + 21, y), tuple(255 - c for c in look.shirt), 3)
    for side in (-1, 1):                                                                        # arms
        cv2.line(img, (cx + side * 22, top + 40), (cx + side * (27 + int(rng.integers(0, 6))), top + 112), look.shirt, 9)
        cv2.circle(img, (cx + side * 28, top + 116), 5, look.skin, -1)
    for side in (-1, 1):                                                                        # legs and shoes
        foot = (cx + side * (9 + stride), 240)
        cv2.line(img, (cx + side * 9, top + 120), foot, look.trousers, 15)
        cv2.ellipse(img, (foot[0] + side * 3, foot[1] + 4), (10, 5), 0, 0, 360, (25, 25, 25), -1)
    if look.bag:
        cv2.rectangle(img, (cx + 18, top + 60), (cx + 32, top + 100), look.bag, -1)
    gain = rng.uniform(0.75, 1.25)                                                              # camera light
    img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        img = img[:, ::-1].copy()                                                               # walking the other way
    return cv2.GaussianBlur(img, (3, 3), 0)


def zones_figure(out: Path) -> None:
    """A drawn front yard with the example zones and gate line of configs/zones.yaml (camera 'replay')."""
    w, h = 1280, 720
    rng = np.random.default_rng(SEED)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (200, 190, 170)                                                    # house wall
    cv2.rectangle(img, (0, int(0.55 * h)), (w, h), (120, 120, 120), -1)         # driveway / yard ground
    cv2.rectangle(img, (int(0.62 * w), int(0.32 * h)), (int(0.93 * w), int(0.55 * h)), (150, 150, 160), -1)  # porch
    cv2.rectangle(img, (int(0.72 * w), int(0.05 * h)), (int(0.84 * w), int(0.32 * h)), (60, 90, 140), -1)    # door
    cv2.rectangle(img, (int(0.15 * w), int(0.08 * h)), (int(0.40 * w), int(0.28 * h)), (170, 140, 110), -1)  # window
    for x in range(0, w, 40):                                                   # fence along the gate line
        if not 0.2 * w < x < 0.8 * w:
            cv2.rectangle(img, (x, int(0.74 * h)), (x + 12, int(0.86 * h)), (60, 110, 160), -1)
    cv2.circle(img, (int(0.12 * w), int(0.52 * h)), 38, (30, 30, 30), 5)       # parked bicycle
    cv2.circle(img, (int(0.25 * w), int(0.52 * h)), 38, (30, 30, 30), 5)
    cv2.line(img, (int(0.12 * w), int(0.52 * h)), (int(0.19 * w), int(0.42 * h)), (40, 40, 200), 6)
    cv2.line(img, (int(0.19 * w), int(0.42 * h)), (int(0.25 * w), int(0.52 * h)), (40, 40, 200), 6)
    people = make_people(3, rng)
    for look, (x, y, s) in zip(people, [(0.45, 0.95, 1.6), (0.78, 0.55, 1.0), (0.30, 0.66, 1.15)]):
        crop = person_crop(look, 0, rng)
        mask = np.abs(crop.astype(int) - crop[2:12, 2:12].reshape(-1, 3).mean(0)).sum(2) > 60  # drop the crop background
        crop = cv2.resize(crop, None, fx=s, fy=s)
        mask = cv2.resize(mask.astype(np.uint8), (crop.shape[1], crop.shape[0])) > 0
        x0, y0 = int(x * w - crop.shape[1] / 2), int(y * h - crop.shape[0])
        region = img[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]]
        region[mask[:region.shape[0], :region.shape[1]]] = crop[:region.shape[0], :region.shape[1]][mask[:region.shape[0], :region.shape[1]]]
    geo = load_yaml(CONFIG_DIR / "zones.yaml")["cameras"]["replay"]
    for name, poly in geo["zones"].items():                                     # same drawing as the old MOT17 figure
        pts = np.array([(x * w, y * h) for x, y in poly], np.int32)
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], (40, 170, 240))
        img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)
        cv2.polylines(img, [pts], True, (40, 170, 240), 3)
        cv2.putText(img, f"zone: {name}", tuple(pts[0] + [8, 30]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 110, 200), 2)
    for name, ln in geo["lines"].items():
        a, b = (int(ln["a"][0] * w), int(ln["a"][1] * h)), (int(ln["b"][0] * w), int(ln["b"][1] * h))
        cv2.line(img, a, b, (60, 60, 230), 4)
        cv2.putText(img, f"line: {name} (up = in)", (b[0] + 10, b[1] + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 60, 230), 2)
    cv2.putText(img, "synthetic scene: example zones of configs/zones.yaml", (16, h - 16), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)
    cv2.imwrite(str(out), img)


def people_set(n_people: int = 40, per_camera: int = 4) -> tuple[list[Path], np.ndarray, np.ndarray]:
    """Write the drawn crops to the data folder (not the repo): (paths, person ids, camera ids)."""
    rng = np.random.default_rng(SEED)
    looks = make_people(n_people, rng)
    CROPS.mkdir(parents=True, exist_ok=True)
    paths, pids, cams = [], [], []
    for pid, look in enumerate(looks, start=1):
        for cam in (1, 2, 3):
            for k in range(per_camera):
                p = CROPS / f"{pid:03d}_c{cam}_{k}.png"
                cv2.imwrite(str(p), person_crop(look, cam, rng))
                paths.append(p)
                pids.append(pid)
                cams.append(cam)
    return paths, np.array(pids), np.array(cams)


def main() -> None:
    from homeguard.logging_setup import setup_logging
    from homeguard.vision.identity import load_identity_config
    from homeguard.vision.reid import ReidEncoder, load_reid_config

    from demo_reid_identity import demo_figure
    from eval_reid_market import ranked_figure

    setup_logging()
    OUT.mkdir(parents=True, exist_ok=True)
    zones_figure(OUT / "synthetic_zones.png")

    paths, pids, cams = people_set()
    enc = ReidEncoder(load_reid_config())
    emb = np.concatenate([enc.embed([cv2.imread(str(p)) for p in paths[i:i + 64]]) for i in range(0, len(paths), 64)])
    q = (cams == 1) & np.isin(np.arange(len(paths)) % 4, [0])   # one crop per person from camera 1
    g = cams != 1                                               # everything seen on cameras 2 and 3
    qi, gi = np.nonzero(q)[0], np.nonzero(g)[0]
    ranked_figure([paths[i] for i in qi], [paths[i] for i in gi], emb[qi], emb[gi], pids[qi], pids[gi], cams[qi],
                  cams[gi], OUT / "synthetic_reid_ranked.png")

    # One simulated day, in the format of scripts/demo_reid_identity.py: door = camera 1.
    rng = np.random.default_rng(SEED + 1)
    chosen = rng.choice(np.unique(pids), 8, replace=False)
    idx = lambda pid, cam: np.nonzero((pids == pid) & (cams == cam))[0]  # noqa: E731
    trial = {"door": 1,
             "family": [(int(p), idx(p, 1), int(c), idx(p, c)) for p, c in zip(chosen[:4], rng.choice([2, 3], 4))],
             "strangers": [(int(p), int(c), idx(p, c)) for p, c in zip(chosen[4:], rng.choice([2, 3], 4))]}
    demo_figure(trial, paths, emb, load_identity_config(), OUT / "synthetic_identity_demo.png")
    print("written:", *sorted(OUT.glob("synthetic_*.png")))


if __name__ == "__main__":
    main()
