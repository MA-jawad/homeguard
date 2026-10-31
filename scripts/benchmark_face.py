"""Speed and GPU memory of the face pipeline on public LFW images (run under vram_watch.py).

    uv run python scripts/vram_watch.py -- uv run python scripts/benchmark_face.py --seconds 60
    uv run python scripts/vram_watch.py -- uv run python scripts/benchmark_face.py --seconds 60 --with-detector

--with-detector also loads YOLO (detector.yaml) in the same process and runs it on every image,
like the door camera will: person detection + face detection + embedding. That shows whether
both fit the 5 GB runtime budget together.
--with-reid also loads OSNet (reid.yaml) and embeds 4 public Market-1501 person crops per image,
so all three models of the identity pipeline run in one process.

    uv run python scripts/vram_watch.py -- uv run python scripts/benchmark_face.py --seconds 60 --with-detector --with-reid
"""

from __future__ import annotations

import argparse
import itertools
import time

import cv2
import numpy as np

from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
from homeguard.vision.face import FaceAnalyzer, load_face_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pack", help="override face.yaml, e.g. buffalo_s")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--with-detector", action="store_true")
    parser.add_argument("--with-reid", action="store_true")
    args = parser.parse_args()
    setup_logging()

    # A fixed set of 500 public LFW images, read once, so disk speed does not count.
    paths = sorted((data_dir() / "datasets" / "lfw" / "lfw").glob("*/*.jpg"))[::26][:500]
    images = [cv2.imread(str(p)) for p in paths]
    analyzer = FaceAnalyzer(load_face_config(pack=args.pack))
    detector = None
    if args.with_detector:
        from homeguard.vision.detect import Detector, load_detector_config
        detector = Detector(load_detector_config())
        detector.warmup(images[0])
    reid, person_crops = None, []
    if args.with_reid:
        from homeguard.vision.reid import ReidEncoder, load_reid_config
        reid = ReidEncoder(load_reid_config())
        market = data_dir() / "datasets" / "market1501" / "Market-1501-v15.09.15" / "query"
        person_crops = [cv2.imread(str(p)) for p in sorted(market.glob("*.jpg"))[:400]]
        reid.embed(person_crops[:4])
    for img in images[:10]:  # warm-up: first CUDA calls allocate memory and pick kernels
        analyzer.analyze(img)

    det_ms, emb_ms, yolo_ms, reid_ms, faces_n = [], [], [], [], 0
    start = time.monotonic()
    for img in itertools.cycle(images):
        if time.monotonic() - start > args.seconds:
            break
        if detector is not None:
            _, t = detector.detect_timed(img)
            yolo_ms.append(t.total)
        faces, t = analyzer.analyze(img)
        det_ms.append(t.detect_ms)
        if reid is not None:
            k = (len(det_ms) * 4) % len(person_crops)
            t0 = time.perf_counter()
            reid.embed(person_crops[k:k + 4])  # .cpu() inside embed waits for the GPU
            reid_ms.append((time.perf_counter() - t0) * 1000)
        if any(f.embedding is not None for f in faces):
            emb_ms.append(t.embed_ms)
            faces_n += sum(f.embedding is not None for f in faces)

    def p(xs: list[float], q: int) -> float:
        return float(np.percentile(xs, q)) if xs else float("nan")

    print(f"pack {analyzer.cfg.pack} providers {analyzer.providers}; {len(det_ms)} images in {args.seconds:.0f} s, "
          f"{faces_n} faces embedded")
    print(f"face detect ms p50 {p(det_ms, 50):.1f} p95 {p(det_ms, 95):.1f}; "
          f"embed ms p50 {p(emb_ms, 50):.1f} p95 {p(emb_ms, 95):.1f}")
    if reid is not None:
        print(f"reid {reid.cfg.model} ms per 4 crops p50 {p(reid_ms, 50):.1f} p95 {p(reid_ms, 95):.1f}")
    if detector is not None:
        print(f"yolo {detector.cfg.model} ms p50 {p(yolo_ms, 50):.1f} p95 {p(yolo_ms, 95):.1f}")


if __name__ == "__main__":
    main()
