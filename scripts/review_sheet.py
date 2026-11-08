"""Contact sheets for checking alerts by eye: one row per fired event, 3 frames around it (t-1.5 s, t, t+1.5 s).

    uv run python scripts/review_sheet.py ~/hg-data/logs/eval_long_footage_<stamp>.json --rule fight

Writes ~/hg-data/tmp/review_sheets/<rule>_NN.jpg (8 events per sheet, numbered) and an index.json to fill in the
verdicts. People are boxed in green by a fresh detector pass, so a crowded scene is easier to read.
Public footage only (MEVA); the sheets stay in the data folder, never in the repo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from homeguard.config import data_dir

ROW = 8
W, H = 480, 270


def frame_at(path: Path, t: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0) * 1000)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else np.zeros((1080, 1920, 3), np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result", type=Path)
    parser.add_argument("--rule", default="fight")
    parser.add_argument("--folder", type=Path, default=data_dir() / "datasets" / "meva")
    args = parser.parse_args()
    from homeguard.vision.detect import Detector, load_detector_config
    detector = Detector(load_detector_config())
    fired = [f for f in json.loads(args.result.expanduser().read_text())["fired"] if f["rule_id"] == args.rule]
    out = data_dir() / "tmp" / "review_sheets"
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for start in range(0, len(fired), ROW):
        rows = []
        for n, f in enumerate(fired[start:start + ROW], start=start):
            tiles = []
            for dt in (-1.5, 0.0, 1.5):
                img = frame_at(args.folder / f["clip"], f["t"] + dt)
                dets = detector.detect(img)
                for (x1, y1, x2, y2), cls in zip(dets.xyxy, dets.class_id):
                    if cls == 0:
                        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
                tiles.append(cv2.resize(img, (W, H)))
            row = np.hstack(tiles)
            cv2.putText(row, f"#{n} {f['clip'][:30]} G{f['clip'].split('.G')[1][:3]} t={f['t']:.1f}", (8, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            rows.append(row)
            index.append({"n": n, **f, "verdict": None})
        cv2.imwrite(str(out / f"{args.rule}_{start // ROW:02d}.jpg"), np.vstack(rows))
    (out / f"{args.rule}_index.json").write_text(json.dumps(index, indent=1))
    print(len(fired), "events ->", out)


if __name__ == "__main__":
    main()
