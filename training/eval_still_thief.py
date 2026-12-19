"""Score the still-image lock / break-in classifier (C) against the crouch rule's leg test (B), exactly as
pre-registered in configs/eval/still_image_thief.yaml (measurement + decision).

    uv run --no-sync python training/eval_still_thief.py heldout           # 1. recall on the held-out scenes
    uv run --no-sync python training/eval_still_thief.py cctv --set meva   # 2. false positives on CCTV (resumable)
    uv run --no-sync python training/eval_still_thief.py report            # 3. episodes / h, the decision

Both cues are scored on the SAME people: yolo26x-pose at 960 on the whole image or frame. B (lock only) = the
single-frame leg test of the shipped crouch rule; there is no B for break-in. C = p(cue) >= the threshold fixed on
val (runs/still_thief/model.json). The CCTV sets, sampling and episodes are the climbing batch's
(training/eval_still_climb.py), so the two batches are measured the same way.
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
from homeguard.vision.actions import CrouchLimits, Person, leg_measures

sys.path.insert(0, str(Path(__file__).parent))
from eval_still_climb import (EPISODE_GAP_S, MATCH_IOU, MIN_HEIGHT, POSE, cctv_items, episodes,  # noqa: E402
                              frames_of, iou)
from still_climb_data import letterbox_crop  # noqa: E402
from thief_data import ROOT, SPLIT_FILE, boxes_of  # noqa: E402

RUN = data_dir() / "runs" / "still_thief"
CHECKS = CONFIG_DIR / "eval" / "still_image_thief_checks.yaml"
CUES = ("lock", "breakin")


def leg_test(p: Person, limits: CrouchLimits = CrouchLimits()) -> bool:
    """B for lock: the crouch rule's single-frame part. Legs must be visible here: on one frame, hidden legs say
    nothing (the shipped rule lets hidden ankles pass only because the rest of it already saw the squat happen)."""
    legs = leg_measures(p)
    return legs is not None and legs[0] <= limits.max_hip_over_ankle and legs[2] <= limits.max_knee_angle


class Scorer:
    """Pose people in a picture, then the cues for each."""

    def __init__(self):
        from ultralytics import YOLO
        self.pose = YOLO(str(POSE))
        model = json.loads((RUN / "model.json").read_text())
        self.clf = YOLO(model["weights"])
        self.t = model["thresholds"]
        self.idx = {cue: [k for k, v in self.clf.names.items() if v == cue][0] for cue in CUES}

    def people(self, rgb: np.ndarray) -> list[Person]:
        r = self.pose.predict(np.ascontiguousarray(rgb[:, :, ::-1]), imgsz=960, verbose=False)[0]  # BGR, as Ultralytics wants
        if r.keypoints is None or len(r.boxes) == 0:
            return []
        boxes = r.boxes.xyxy.cpu().numpy()
        kps = r.keypoints.data.cpu().numpy()
        return [Person(0, boxes[j], kps[j]) for j in range(len(boxes))]

    def probs(self, img: Image.Image, people: list[Person]) -> list[dict[str, float]]:
        if not people:
            return []
        crops = [np.asarray(letterbox_crop(img, list(p.box)))[:, :, ::-1] for p in people]
        return [{cue: float(r.probs.data[i]) for cue, i in self.idx.items()}
                for r in self.clf.predict(crops, imgsz=224, verbose=False)]


def match(gts: list[list[float]], people: list[Person]) -> dict[int, int]:
    """Greedy, highest IoU first: ground-truth index -> pose person index, IoU >= MATCH_IOU."""
    pairs = sorted(((iou(g, p.box), gi, pi) for gi, g in enumerate(gts) for pi, p in enumerate(people)), reverse=True)
    out, used = {}, set()
    for v, gi, pi in pairs:
        if v < MATCH_IOU:
            break
        if gi not in out and pi not in used:
            out[gi] = pi
            used.add(pi)
    return out


# ---- 1. held-out scenes ------------------------------------------------------------------------------------------

def bootstrap(rows: list[dict], value, draws: int = 2000) -> list[float]:
    """95 % interval of mean(value(row)) when whole runs are resampled (seed 0)."""
    by_run = defaultdict(list)
    for x in rows:
        by_run[x["run"]].append(x)
    runs = list(by_run)
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(draws):
        pick = [x for r in rng.choice(len(runs), len(runs)) for x in by_run[runs[r]]]
        vals.append(np.mean([value(x) for x in pick]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def stage_heldout() -> None:
    sc = Scorer()
    files = [f for f in json.loads(SPLIT_FILE.read_text())["files"] if f["split"] == "test"]
    rows = []
    for f in files:
        img = Image.open(ROOT / f["file"]).convert("RGB")
        W, H = img.size
        people = sc.people(np.asarray(img))
        ps = sc.probs(img, people)
        gt = [(cls, [b[0] * W, b[1] * H, b[2] * W, b[3] * H]) for cls, b in boxes_of(f["file"])]
        m = match([b for _, b in gt], people)
        for gi, (cls, _) in enumerate(gt):
            pi = m.get(gi)
            rows.append({"file": f["file"], "scene": f["scene"], "run": f["run"], "class": cls,
                         "matched": pi is not None,
                         "B_lock": bool(pi is not None and leg_test(people[pi])),
                         **{f"C_{c}": bool(pi is not None and ps[pi][c] >= sc.t[c]) for c in CUES},
                         **{f"p_{c}": (ps[pi][c] if pi is not None else None) for c in CUES}})
    summary = {}
    for cue in CUES:
        r = [x for x in rows if x["class"] == cue]
        s = {"boxes": len(r), "runs": len({x["run"] for x in r}), "scenes": sorted({x["scene"] for x in r}),
             "pose_matched": float(np.mean([x["matched"] for x in r])),
             "recall_C": float(np.mean([x[f"C_{cue}"] for x in r]))}
        if cue == "lock":
            s["recall_B"] = float(np.mean([x["B_lock"] for x in r]))
            s["C_minus_B"] = s["recall_C"] - s["recall_B"]
            s["C_minus_B_95"] = bootstrap(r, lambda x: x["C_lock"] - x["B_lock"])
        else:
            s["recall_C_95"] = bootstrap(r, lambda x: x["C_breakin"])
        summary[cue] = s
    neg = [x for x in rows if x["class"] == "other" and x["matched"]]
    summary["in_domain_other_people"] = {"people": len(neg), "flagged_B_lock": int(sum(x["B_lock"] for x in neg)),
                                         **{f"flagged_C_{c}": int(sum(x[f"C_{c}"] for x in neg)) for c in CUES}}
    out = {"thresholds": sc.t, "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "summary": summary, "rows": rows}
    (RUN / "heldout.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))


# ---- 2. CCTV false positives -------------------------------------------------------------------------------------

def stage_cctv(name: str) -> None:
    sc = Scorer()
    out_dir = RUN / "cctv" / name
    for cue in CUES:
        (out_dir / f"frames_{cue}").mkdir(parents=True, exist_ok=True)
    items = cctv_items(name)
    for n, (key, path) in enumerate(items):
        done = out_dir / f"{key}.json"
        if done.exists():
            continue
        fire = {"B_lock": [], "C_lock": [], "C_breakin": []}
        people_frames, duration = 0, 0.0
        for t, rgb in frames_of(path):
            if rgb is None:
                duration = t
                break
            people = [p for p in sc.people(rgb) if p.box[3] - p.box[1] >= MIN_HEIGHT]
            if not people:
                continue
            people_frames += 1
            img = Image.fromarray(np.ascontiguousarray(rgb))
            ps = sc.probs(img, people)
            if any(leg_test(p) for p in people):
                fire["B_lock"].append(round(t, 2))
            for cue in CUES:
                hits = [(p, q[cue]) for p, q in zip(people, ps) if q[cue] >= sc.t[cue]]
                if not hits:
                    continue
                times = fire[f"C_{cue}"]
                times.append(round(t, 2))
                if len(times) == 1 or t - times[-2] >= EPISODE_GAP_S:  # first frame of an episode: keep a picture
                    view = img.copy()
                    d = ImageDraw.Draw(view)
                    for p, q in hits:
                        d.rectangle(list(map(float, p.box)), outline="red", width=3)
                        d.text((float(p.box[0]), float(p.box[1]) - 12), f"{q:.2f}", fill="red")
                    view.thumbnail((960, 960))
                    view.save(out_dir / f"frames_{cue}" / f"{key}_{t:07.1f}.jpg", quality=85)
        done.write_text(json.dumps({"key": key, "seconds": round(duration, 1), "frames_with_people": people_frames,
                                    **fire}))
        print(f"{name} {n + 1}/{len(items)} {key}: {duration / 60:.1f} min, "
              + " ".join(f"{k} {len(v)}" for k, v in fire.items()), flush=True)


# ---- 3. report ---------------------------------------------------------------------------------------------------

def stage_report() -> None:
    checks = load_yaml(CHECKS) if CHECKS.exists() else {}
    real = {cue: set(checks.get(f"cctv_real_{cue}", []) or []) for cue in CUES}
    report = {"sets": {}}
    keys = ("B_lock", "C_lock", "B_or_C_lock", "C_breakin")
    tot = defaultdict(float)
    for name in ("ucf_normal", "street_scene", "meva"):
        files = sorted((RUN / "cctv" / name).glob("*.json"))
        if not files:
            continue
        rec = [json.loads(f.read_text()) for f in files]
        hours = sum(r["seconds"] for r in rec) / 3600
        e = dict.fromkeys(keys, 0)
        for r in rec:
            e["B_lock"] += len(episodes(r["B_lock"]))
            for cue in CUES:
                e[f"C_{cue}"] += len([t for t in episodes(r[f"C_{cue}"]) if f"{r['key']}_{t:07.1f}" not in real[cue]])
            e["B_or_C_lock"] += len(episodes(sorted(set(r["B_lock"]) | set(r["C_lock"]))))
        report["sets"][name] = {"videos": len(rec), "of": len(cctv_items(name)), "hours": round(hours, 2),
                                "episodes": e, "per_hour": {k: round(v / hours, 2) for k, v in e.items()}}
        tot["hours"] += hours
        for k, v in e.items():
            tot[k] += v
    if tot["hours"]:
        report["pooled"] = {"hours": round(tot["hours"], 2),
                            "per_hour": {k: round(tot[k] / tot["hours"], 2) for k in keys}}
    held = json.loads((RUN / "heldout.json").read_text())["summary"] if (RUN / "heldout.json").exists() else {}
    report["heldout"] = held
    if held and "pooled" in report:
        p = report["pooled"]["per_hour"]
        lock, brk = held["lock"], held["breakin"]
        decision = {}
        a = lock["recall_C"] >= lock["recall_B"] + 0.10 and lock["C_minus_B_95"][0] > 0
        b = p["B_or_C_lock"] <= max(1.25 * p["B_lock"], p["B_lock"] + 0.25)
        decision["lock"] = {"a_recall": a, "b_cctv": b, "c_pipeline": "needed" if a and b else "not run",
                            "ships": "only after c" if a and b else False}
        a = brk["recall_C"] >= 0.25 and brk["recall_C_95"][0] > 0.10
        b = p["C_breakin"] <= 0.5
        decision["breakin"] = {"a_recall": a, "b_cctv": b, "c_pipeline": "needed" if a and b else "not run",
                               "ships": "only after c" if a and b else False}
        report["decision"] = decision
    (RUN / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "heldout"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["heldout", "cctv", "report"])
    ap.add_argument("--set", choices=["meva", "street_scene", "ucf_normal"])
    args = ap.parse_args()
    if args.stage == "heldout":
        stage_heldout()
    elif args.stage == "cctv":
        stage_cctv(args.set)
    else:
        stage_report()


if __name__ == "__main__":
    main()
