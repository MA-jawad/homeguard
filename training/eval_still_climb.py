"""Score the still-image climbing-posture classifier (C) against the climb rule's hands-up cue (B), exactly as
pre-registered in configs/eval/still_image_climb.yaml (measurement + decision).

    uv run --no-sync python training/eval_still_climb.py lookalikes        # 1. sheet of non-climbing people, BEFORE scoring
    (eye labels -> configs/eval/still_image_climb_lookalikes.yaml)
    uv run --no-sync python training/eval_still_climb.py heldout           # 2. recall on the held-out photos
    uv run --no-sync python training/eval_still_climb.py cctv --set meva   # 3. false positives on CCTV (resumable)
    uv run --no-sync python training/eval_still_climb.py report            # 4. episodes / h, the decision

Both cues are scored on the SAME people: yolo26x-pose at 960 on the whole image or frame. B = hands_above_head (the
shipped function); C = p(climbing) >= the threshold fixed on val (runs/still_climb/model.json).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from homeguard.config import CONFIG_DIR, data_dir, load_yaml
from homeguard.vision.actions import Person, hands_above_head

sys.path.insert(0, str(Path(__file__).parent))
from still_climb_data import ROOT, SPLIT_FILE, boxes_of, letterbox_crop  # noqa: E402

RUN = data_dir() / "runs" / "still_climb"
LOOKALIKES = CONFIG_DIR / "eval" / "still_image_climb_lookalikes.yaml"
POSE = data_dir() / "weights" / "yolo26x-pose.pt"
MATCH_IOU = 0.3
NEAR_POSITIVE_IOU = 0.1
SAMPLE_FPS = 2.0
MIN_HEIGHT = 48
EPISODE_GAP_S = 10.0


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Scorer:
    """Pose people in a picture, then both cues for each."""

    def __init__(self):
        from ultralytics import YOLO
        self.pose = YOLO(str(POSE))
        model = json.loads((RUN / "model.json").read_text())
        self.clf = YOLO(model["weights"])
        self.t = model["threshold"]
        self.climb_idx = [k for k, v in self.clf.names.items() if v == "climbing"][0]

    def people(self, rgb: np.ndarray) -> list[Person]:
        r = self.pose.predict(np.ascontiguousarray(rgb[:, :, ::-1]), imgsz=960, verbose=False)[0]  # BGR, as Ultralytics wants
        if r.keypoints is None or len(r.boxes) == 0:
            return []
        boxes = r.boxes.xyxy.cpu().numpy()
        kps = r.keypoints.data.cpu().numpy()
        return [Person(0, boxes[j], kps[j]) for j in range(len(boxes))]

    def climb_p(self, img: Image.Image, people: list[Person]) -> list[float]:
        if not people:
            return []
        crops = [np.asarray(letterbox_crop(img, list(p.box)))[:, :, ::-1] for p in people]
        return [float(r.probs.data[self.climb_idx]) for r in self.clf.predict(crops, imgsz=224, verbose=False)]


def heldout_files() -> list[dict]:
    split = json.loads(SPLIT_FILE.read_text())["files"]
    return [f for f in split if f["split"] in ("test_heldout_dataset", "test_cctv_angle")]


# ---- 1. look-alike candidates (people who are not a labelled climber), shown BEFORE any scoring -----------------

def stage_lookalikes() -> None:
    from ultralytics import YOLO
    pose = YOLO(str(POSE))
    cands = []
    for f in heldout_files():
        if f["split"] != "test_heldout_dataset":
            continue
        img = Image.open(ROOT / f["file"]).convert("RGB")
        W, H = img.size
        pos = [[b[0] * W, b[1] * H, b[2] * W, b[3] * H] for k, b in boxes_of(f) if k == "positive"]
        r = pose.predict(np.ascontiguousarray(np.asarray(img)[:, :, ::-1]), imgsz=960, verbose=False)[0]
        for j, box in enumerate(r.boxes.xyxy.cpu().numpy() if len(r.boxes) else []):
            if all(iou(box, p) < NEAR_POSITIVE_IOU for p in pos):
                cands.append({"id": f"{Path(f['file']).stem}#{j}", "file": f["file"], "source": f["source"],
                              "box": [float(v) for v in box]})
    (RUN / "lookalike_candidates.json").write_text(json.dumps(cands, indent=1))
    T, cols = 160, 8
    for s in range(0, len(cands), 48):
        chunk = cands[s:s + 48]
        sheet = Image.new("RGB", (cols * T, ((len(chunk) + cols - 1) // cols) * (T + 12)), "white")
        d = ImageDraw.Draw(sheet)
        for i, c in enumerate(chunk):
            img = Image.open(ROOT / c["file"]).convert("RGB")
            crop = letterbox_crop(img, c["box"]).resize((T, T))
            r_, c_ = divmod(i, cols)
            sheet.paste(crop, (c_ * T, r_ * (T + 12)))
            d.text((c_ * T + 2, r_ * (T + 12) + T), str(s + i), fill="black")
        sheet.save(RUN / f"lookalike_sheet_{s // 48:02d}.jpg", quality=85)
    print(f"{len(cands)} candidates; sheets {RUN}/lookalike_sheet_*.jpg")


# ---- 2. held-out recall -----------------------------------------------------------------------------------------

def stage_heldout() -> None:
    sc = Scorer()
    rows, look = [], []
    labels = load_yaml(LOOKALIKES) if LOOKALIKES.exists() else {}
    cands = json.loads((RUN / "lookalike_candidates.json").read_text())
    standing = {cands[i]["id"] for i in labels.get("standing_near_fence", [])}
    for f in heldout_files():
        img = Image.open(ROOT / f["file"]).convert("RGB")
        W, H = img.size
        people = sc.people(np.asarray(img))
        p_climb = sc.climb_p(img, people)
        used = set()
        gts = [[b[0] * W, b[1] * H, b[2] * W, b[3] * H] for k, b in boxes_of(f) if k == "positive"]
        pairs = sorted(((iou(g, p.box), gi, pi) for gi, g in enumerate(gts) for pi, p in enumerate(people)),
                       reverse=True)
        match = {}
        for v, gi, pi in pairs:
            if v < MATCH_IOU:
                break
            if gi not in match and pi not in used:
                match[gi] = pi
                used.add(pi)
        for gi in range(len(gts)):
            pi = match.get(gi)
            rows.append({"split": f["split"], "file": f["file"], "source": f["source"], "matched": pi is not None,
                         "B": bool(pi is not None and hands_above_head(people[pi])),
                         "C": bool(pi is not None and p_climb[pi] >= sc.t),
                         "p": p_climb[pi] if pi is not None else None})
        for j, p in enumerate(people):
            if f"{Path(f['file']).stem}#{j}" in standing:
                look.append({"file": f["file"], "B": bool(hands_above_head(p)), "C": bool(p_climb[j] >= sc.t),
                             "p": p_climb[j]})
    out = {"threshold": sc.t, "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "rows": rows, "lookalikes": look,
           "summary": {}}
    rng = np.random.default_rng(0)
    for split in ("test_heldout_dataset", "test_cctv_angle"):
        r = [x for x in rows if x["split"] == split]
        if not r:
            continue
        by_src = defaultdict(list)
        for x in r:
            by_src[x["source"]].append(x)
        srcs = list(by_src)
        diffs = []
        for _ in range(2000):
            pick = [x for s in rng.choice(len(srcs), len(srcs)) for x in by_src[srcs[s]]]
            diffs.append(np.mean([x["C"] for x in pick]) - np.mean([x["B"] for x in pick]))
        out["summary"][split] = {
            "positive_boxes": len(r), "source_photos": len(srcs),
            "pose_matched": float(np.mean([x["matched"] for x in r])),
            "recall_B": float(np.mean([x["B"] for x in r])), "recall_C": float(np.mean([x["C"] for x in r])),
            "C_minus_B": float(np.mean([x["C"] for x in r]) - np.mean([x["B"] for x in r])),
            "C_minus_B_95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
    if look:
        out["summary"]["lookalikes"] = {"people": len(look), "flagged_B": int(sum(x["B"] for x in look)),
                                        "flagged_C": int(sum(x["C"] for x in look))}
    (RUN / "heldout.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))


# ---- 3. CCTV false positives -------------------------------------------------------------------------------------

def cctv_items(name: str) -> list[tuple[str, Path]]:
    """(key, path): the batch's three normal sets, the same files as its pipeline-level runs."""
    if name == "meva":
        splits = load_yaml(CONFIG_DIR / "eval" / "meva_splits.yaml")
        folder = data_dir() / "datasets" / "meva"
        return [(Path(c["key"]).name, folder / Path(c["key"]).name)
                for s in ("test_unseen", "test_seen_cameras", "fresh") for c in splits[s]]
    if name == "street_scene":
        root = data_dir() / "datasets" / "street_scene" / "StreetScene" / "Train"
        return [(d.name, d) for d in sorted(root.glob("Train*")) if d.is_dir()]
    if name == "ucf_normal":
        root = data_dir() / "datasets" / "ucf_crime"
        videos = {p.name: p for p in (root / "videos").rglob("*.mp4")}
        lines = (root / "downloads" / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt").read_text().split("\n")
        return [(f[0], videos[f[0]]) for f in (line.split() for line in lines) if len(f) >= 6 and f[1] == "Normal"]
    raise SystemExit(f"unknown set {name}")


def frames_of(path: Path):
    """(t seconds, RGB array) every 1 / SAMPLE_FPS s; plus the duration at the end as (duration, None)."""
    import cv2
    if path.is_dir():  # Street Scene: JPEG frames at 15 fps, time from the frame number
        files = sorted(path.glob("*.jpg"))
        first, nxt = int(files[0].stem), 0.0
        for f in files:
            t = (int(f.stem) - first) / 15.0
            if t + 1e-6 >= nxt:
                yield t, cv2.imread(str(f))[:, :, ::-1]
                nxt += 1 / SAMPLE_FPS
        yield (int(files[-1].stem) - first + 1) / 15.0, None
        return
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i, nxt = 0, 0.0
    while cap.grab():
        t = i / fps
        if t + 1e-6 >= nxt:
            ok, frame = cap.retrieve()
            if ok:
                yield t, frame[:, :, ::-1]
            nxt += 1 / SAMPLE_FPS
        i += 1
    yield i / fps, None


def stage_cctv(name: str) -> None:
    sc = Scorer()
    out_dir = RUN / "cctv" / name
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    items = cctv_items(name)
    for n, (key, path) in enumerate(items):
        done = out_dir / f"{key}.json"
        if done.exists():
            continue
        fire_b, fire_c, people_frames, duration = [], [], 0, 0.0
        for t, rgb in frames_of(path):
            if rgb is None:
                duration = t
                break
            people = [p for p in sc.people(rgb) if p.box[3] - p.box[1] >= MIN_HEIGHT]
            if not people:
                continue
            people_frames += 1
            img = Image.fromarray(np.ascontiguousarray(rgb))
            ps = sc.climb_p(img, people)
            if any(hands_above_head(p) for p in people):
                fire_b.append(round(t, 2))
            hits = [(p, q) for p, q in zip(people, ps) if q >= sc.t]
            if hits:
                fire_c.append(round(t, 2))
                if not fire_c[:-1] or t - fire_c[-2] >= EPISODE_GAP_S:  # first frame of a C episode: keep a picture
                    view = img.copy()
                    d = ImageDraw.Draw(view)
                    for p, q in hits:
                        d.rectangle(list(map(float, p.box)), outline="red", width=3)
                        d.text((float(p.box[0]), float(p.box[1]) - 12), f"{q:.2f}", fill="red")
                    view.thumbnail((960, 960))
                    view.save(out_dir / "frames" / f"{key}_{t:07.1f}.jpg", quality=85)
        done.write_text(json.dumps({"key": key, "seconds": round(duration, 1), "frames_with_people": people_frames,
                                    "B": fire_b, "C": fire_c}))
        print(f"{name} {n + 1}/{len(items)} {key}: {duration / 60:.1f} min, B {len(fire_b)} C {len(fire_c)}",
              flush=True)


# ---- 4. report ----------------------------------------------------------------------------------------------------

def episodes(times: list[float]) -> list[float]:
    """Start times of episodes: firing frames less than EPISODE_GAP_S apart are one episode."""
    out = []
    for t in times:
        if not out or t - last >= EPISODE_GAP_S:
            out.append(t)
        last = t
    return out


def stage_report() -> None:
    labels = load_yaml(LOOKALIKES) if LOOKALIKES.exists() else {}
    real = set(labels.get("cctv_real_climbs", []) or [])
    report = {"sets": {}}
    tot = defaultdict(float)
    for name in ("ucf_normal", "street_scene", "meva"):
        files = sorted((RUN / "cctv" / name).glob("*.json"))
        if not files:
            continue
        rec = [json.loads(f.read_text()) for f in files]
        hours = sum(r["seconds"] for r in rec) / 3600
        e = {"B": 0, "C": 0, "B_or_C": 0}
        for r in rec:
            e["B"] += len(episodes(r["B"]))
            c = [t for t in episodes(r["C"]) if f"{r['key']}_{t:07.1f}" not in real]
            e["C"] += len(c)
            e["B_or_C"] += len(episodes(sorted(set(r["B"]) | set(r["C"]))))
        report["sets"][name] = {"videos": len(rec), "of": len(cctv_items(name)), "hours": round(hours, 2),
                                "episodes": e, "per_hour": {k: round(v / hours, 2) for k, v in e.items()}}
        tot["hours"] += hours
        for k, v in e.items():
            tot[k] += v
    if tot["hours"]:
        report["pooled"] = {"hours": round(tot["hours"], 2),
                            "per_hour": {k: round(tot[k] / tot["hours"], 2) for k in ("B", "C", "B_or_C")}}
    held = json.loads((RUN / "heldout.json").read_text())["summary"] if (RUN / "heldout.json").exists() else {}
    report["heldout"] = held
    h = held.get("test_heldout_dataset")
    if h and "pooled" in report:
        p = report["pooled"]["per_hour"]
        a = h["recall_C"] >= h["recall_B"] + 0.10 and h["C_minus_B_95"][0] > 0
        b = p["B_or_C"] <= 1.25 * p["B"]
        report["decision"] = {"a_recall": a, "b_cctv": b, "c_pipeline": "needed" if a and b else "not run",
                              "ships": "only after c" if a and b else False}
    (RUN / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["lookalikes", "heldout", "cctv", "report"])
    ap.add_argument("--set", choices=["meva", "street_scene", "ucf_normal"])
    args = ap.parse_args()
    if args.stage == "lookalikes":
        stage_lookalikes()
    elif args.stage == "heldout":
        stage_heldout()
    elif args.stage == "cctv":
        stage_cctv(args.set)
    else:
        stage_report()


if __name__ == "__main__":
    main()
