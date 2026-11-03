"""Label your own staged recordings: start, end and event type per clip, into a CSV.

    uv run python scripts/label_events.py ~/hg-data/staged/            # every video in the folder
    uv run python scripts/label_events.py ~/hg-data/staged/ --csv ~/hg-data/staged/labels.csv
    uv run python scripts/label_events.py --add clip01.mp4 climb 3.2 7.8 --light night   # no screen needed

Window keys:
  space  pause / play          a / d   back / forward 1 s (while paused: 1 frame)
  s      mark START here       e       mark END here, then press the event type key:
  1 climb  2 crouch  3 run  4 fall  5 fight  6 bike_theft  7 vandalism  0 normal (look-alike, no event)
  n      next clip             q       quit (everything marked so far is saved)
The light condition (day/night) is guessed from the file name (contains "night") and can be changed
with the --light option. Footage of people stays on the home machine (docs/recording_guide.md).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

TYPES = {ord("1"): "climb", ord("2"): "crouch", ord("3"): "run", ord("4"): "fall", ord("5"): "fight",
         ord("6"): "bike_theft", ord("7"): "vandalism", ord("0"): "normal"}
FIELDS = ["clip", "event_type", "start_s", "end_s", "light", "notes"]
VIDEO = {".mp4", ".mkv", ".avi", ".mov"}


def append(csv_path: Path, row: dict) -> None:
    new = not csv_path.exists()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def light_of(path: Path, override: str | None) -> str:
    return override or ("night" if "night" in path.name.lower() else "day")


def label_clip(path: Path, csv_path: Path, light: str | None) -> bool:
    """Returns False if the user pressed q."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start, paused, idx = None, False, 0
    frame = None
    while True:
        if not paused or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                paused, idx = True, max(n - 1, 0)
                continue
            idx += 0 if paused else 1
        t = idx / fps
        view = frame.copy()
        text = f"{path.name}  {t:6.2f}s / {n / fps:.1f}s  {'PAUSED' if paused else ''}  start={start if start is not None else '-'}"
        cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(view, "s=start e=end then 1-7/0 type  space=pause a/d=seek n=next q=quit", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow("label_events", view)
        key = cv2.waitKey(0 if paused else max(1, int(1000 / fps))) & 0xFF
        if key == ord(" "):
            paused = not paused
        elif key in (ord("a"), ord("d")):
            step = 1 if paused else int(fps)
            idx = max(0, min(n - 1, idx + (step if key == ord("d") else -step)))
            frame = None
        elif key == ord("s"):
            start = round(t, 2)
        elif key == ord("e") and start is not None:
            end = round(t, 2)
            print("event type? 1 climb 2 crouch 3 run 4 fall 5 fight 6 bike_theft 7 vandalism 0 normal")
            kind = TYPES.get(cv2.waitKey(0) & 0xFF)
            if kind:
                append(csv_path, {"clip": path.name, "event_type": kind, "start_s": start, "end_s": end,
                                  "light": light_of(path, light), "notes": ""})
                print(f"saved {path.name}: {kind} {start}-{end}")
            start = None
        elif key == ord("n"):
            break
        elif key == ord("q"):
            cap.release()
            return False
    cap.release()
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--csv", type=Path, help="default: <folder>/labels.csv")
    parser.add_argument("--light", choices=["day", "night"])
    parser.add_argument("--add", nargs=4, metavar=("CLIP", "TYPE", "START_S", "END_S"),
                        help="append one label without opening a window")
    args = parser.parse_args()
    if args.add:
        clip, kind, start, end = args.add
        if kind not in TYPES.values():
            parser.error(f"type must be one of {sorted(TYPES.values())}")
        csv_path = args.csv or Path(clip).expanduser().resolve().parent / "labels.csv"
        append(csv_path, {"clip": Path(clip).name, "event_type": kind, "start_s": float(start), "end_s": float(end),
                          "light": light_of(Path(clip), args.light), "notes": ""})
        print(f"saved to {csv_path}")
        return
    if args.folder is None:
        parser.error("give a folder of clips, or --add")
    csv_path = args.csv or args.folder / "labels.csv"
    for clip in sorted(p for p in args.folder.iterdir() if p.suffix.lower() in VIDEO):
        if not label_clip(clip, csv_path, args.light):
            break
    cv2.destroyAllWindows()
    print(f"labels: {csv_path}")


if __name__ == "__main__":
    main()
