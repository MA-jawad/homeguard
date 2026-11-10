"""Does a name given at the door carry to the other cameras? HomeGuard's identity step on MEVID (protocol fixed in
docs/decisions.md before scoring: "Multi-camera identity handover").

    uv run python scripts/eval_handover_mevid.py embed     # OSNet embeddings of every processed frame (cached)
    uv run python scripts/eval_handover_mevid.py score     # settings H (home-like) and A (crowded)
    uv run python scripts/eval_handover_mevid.py face      # face at the door: check-in photos vs door tracklets
    HG_REID_WEIGHTS=osnet_ain_market.pth uv run python scripts/eval_handover_mevid.py embed   # other OSNet weights

MEVID test split: 1,754 ground-truth tracklets of 54 people in 113 outfits on MEVA cameras. Chip frame rate taken
as MEVA's 30 fps; the live pipeline processes 10 fps, so every 3rd chip is a processed frame. The live adaptive
ReID schedule is replayed exactly: an unsettled track (pending / ambiguous, or a door track named by face) is
embedded every 2nd processed frame, a settled one every 15th; crops under 64 px are never embedded; resolve()
runs every processed frame. Thresholds: configs/identity.yaml, unchanged.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from homeguard.config import data_dir
from homeguard.evaluation import machine_line
from homeguard.vision.identity import IdentityResolver, Status, load_identity_config

ROOT = data_dir() / "datasets" / "mevid"
ANN = ROOT / "ann" / "mevid-v1-annotation-data"
# Other ReID weights (file in <data>/weights/osnet/) get their own embedding cache; unset = the public MSMT17 weights.
REID_WEIGHTS = os.environ.get("HG_REID_WEIGHTS") or None
CACHE = data_dir() / "cache" / (f"mevid_test_embeddings_{Path(REID_WEIGHTS).stem}.pkl" if REID_WEIGHTS
                                else "mevid_test_embeddings.pkl")
CHIP_FPS, PROC_FPS = 30.0, 10.0
STEP = int(CHIP_FPS / PROC_FPS)          # every 3rd chip is a processed frame
FAST, SLOW, MIN_PX = 2, 15, 64           # pipeline.yaml reid_new_every_n, reid_every_n, min_reid_height_px
SEED = 0


def tracklets() -> list[dict]:
    names = (ANN / "test_name.txt").read_text().split()
    info = np.loadtxt(ANN / "track_test_info.txt").astype(int)
    out = []
    for k, (start, end, pid, outfit, cam) in enumerate(info):
        out.append({"k": k, "pid": int(pid), "outfit": int(outfit), "cam": int(cam), "chips": names[start:end + 1]})
    return out


def chip_path(name: str) -> Path:
    return ROOT / "bbox_test" / name[:4] / name


def embed() -> None:
    """Embedding of every processed frame's crop (None if under 64 px), plus the median crop height per tracklet."""
    import cv2

    from homeguard.vision.reid import ReidEncoder, load_reid_config
    enc = ReidEncoder(load_reid_config(weights=REID_WEIGHTS))
    result = {}
    for i, t in enumerate(tracklets()):
        crops, idx, heights = [], [], []
        for j, name in enumerate(t["chips"][::STEP]):
            img = cv2.imread(str(chip_path(name)))
            if img is None:
                continue
            heights.append(img.shape[0])
            if img.shape[0] >= MIN_PX:
                crops.append(img)
                idx.append(j)
        emb = enc.embed(crops) if crops else np.zeros((0, 512), np.float32)
        frames: list = [None] * len(t["chips"][::STEP])
        for j, e in zip(idx, emb):
            frames[j] = e.astype(np.float16)
        result[t["k"]] = {"frames": frames, "median_h": float(np.median(heights)) if heights else 0.0}
        if i % 100 == 0:
            print(f"{i} tracklets embedded", flush=True)
    CACHE.write_bytes(pickle.dumps(result))
    print("->", CACHE)


def replay_track(res: IdentityResolver, cam: str, tid: int, frames: list, t0: datetime, door_name: str | None = None):
    """Feed one track through the resolver as the live pipeline would. Returns per processed frame (t, identity)."""
    last_embed, out = None, []
    for f, e in enumerate(frames):
        now = t0 + timedelta(seconds=f / PROC_FPS)
        if door_name is not None and f < 2:
            res.observe_face(cam, tid, door_name, 0.6, now)  # the face step succeeded at the door (given)
        state = res.tracks.get((cam, tid))
        status = state.identity.status if state is not None else Status.PENDING
        fast = status in (Status.PENDING, Status.AMBIGUOUS) or (door_name is not None and status == Status.KNOWN)
        due = last_embed is None or f - last_embed >= (FAST if fast else SLOW)
        if e is not None and due:
            res.observe_body(cam, tid, e.astype(np.float32), now)
            last_embed = f
        if door_name is None:
            out.append((f / PROC_FPS, res.resolve(cam, tid, now)))
    return out


def outcome(trace, truth: int | None) -> dict:
    """First name given (correct / wrong / none), seconds to it, and whether a wrong name appeared at any moment."""
    first = next(((t, i) for t, i in trace if i.status == Status.PROBABLE), None)
    ever_wrong = any(i.status == Status.PROBABLE and i.name != str(truth) for _, i in trace)
    if first is None:
        return {"result": "none", "seconds": None, "ever_wrong": ever_wrong, "length_s": len(trace) / PROC_FPS}
    return {"result": "correct" if first[1].name == str(truth) else "wrong", "seconds": first[0],
            "ever_wrong": ever_wrong, "length_s": len(trace) / PROC_FPS}


def run_day(gallery_outfits: list[tuple[int, int]], door: dict, by_outfit: dict, strangers: list[dict], emb: dict):
    """One day: name the door tracks, then replay every other-camera track of those outfits and the strangers."""
    res = IdentityResolver(load_identity_config())
    t0 = datetime(2026, 11, 9, 9, 0)
    for n, key in enumerate(gallery_outfits):
        d = door[key]
        replay_track(res, f"door{d['cam']}", 10_000 + n, emb[d["k"]]["frames"], t0, door_name=str(key[0]))
        res.end_track(f"door{d['cam']}", 10_000 + n)
    rows = []
    later = t0 + timedelta(hours=1)  # queries come later in the day, never simultaneous with the door visit
    for key in gallery_outfits:
        for t in by_outfit[key]:
            if t["k"] == door[key]["k"] or t["cam"] == door[key]["cam"]:
                continue
            rows.append({"kind": "family", **outcome(replay_track(res, f"cam{t['cam']}", t["k"], emb[t["k"]]["frames"], later), t["pid"])})
            res.end_track(f"cam{t['cam']}", t["k"])
    for t in strangers:
        o = outcome(replay_track(res, f"cam{t['cam']}", t["k"], emb[t["k"]]["frames"], later), None)
        o["result"] = "wrong" if o["result"] != "none" else "none"  # any name on a stranger is wrong
        rows.append({"kind": "stranger", **o})
        res.end_track(f"cam{t['cam']}", t["k"])
    return rows


def summarise(rows: list[dict]) -> dict:
    out = {}
    for kind in ("family", "stranger"):
        r = [x for x in rows if x["kind"] == kind]
        if not r:
            continue
        secs = sorted(x["seconds"] for x in r if x["result"] == "correct")
        out[kind] = {"tracks": len(r),
                     "correct_name": round(sum(x["result"] == "correct" for x in r) / len(r), 3),
                     "wrong_name_first": round(sum(x["result"] == "wrong" for x in r) / len(r), 3),
                     "wrong_name_any_moment": round(sum(x["ever_wrong"] for x in r) / len(r), 3),
                     "no_name": round(sum(x["result"] == "none" for x in r) / len(r), 3),
                     "seconds_to_correct_median": secs[len(secs) // 2] if secs else None,
                     "seconds_to_correct_p90": secs[int(len(secs) * 0.9)] if secs else None,
                     "track_length_s_median": float(np.median([x["length_s"] for x in r]))}
    return out


def score() -> None:
    emb = pickle.loads(CACHE.read_bytes())
    tr = [t for t in tracklets() if t["k"] in emb]
    by_outfit: dict[tuple[int, int], list[dict]] = {}
    for t in tr:
        by_outfit.setdefault((t["pid"], t["outfit"]), []).append(t)
    # Door track per outfit: the tracklet with the largest median crop height (the closest view).
    door = {key: max(ts, key=lambda t: emb[t["k"]]["median_h"]) for key, ts in by_outfit.items()}
    usable = [key for key, ts in by_outfit.items() if any(t["cam"] != door[key]["cam"] for t in ts)]
    rng = np.random.default_rng(SEED)
    result = {"date": datetime.now().isoformat(timespec="seconds"), "machine": machine_line(),
              "tracklets": len(tr), "outfits": len(by_outfit), "outfits_seen_on_2_cameras": len(usable)}

    # H: households of 4 people (one outfit each), 20 strangers' tracklets per day.
    people = sorted({k[0] for k in usable})
    rows = []
    for _ in range(200):
        members = rng.choice(people, 4, replace=False)
        gallery = []
        for p in members:
            options = sorted(k for k in usable if k[0] == p)
            gallery.append(options[rng.integers(len(options))])
        others = [p for p in people if p not in members]
        stranger_people = set(rng.choice(others, min(20, len(others)), replace=False).tolist())
        pool = [t for t in tr if t["pid"] in stranger_people]
        strangers = [pool[i] for i in rng.choice(len(pool), min(20, len(pool)), replace=False)]
        rows += run_day(gallery, door, by_outfit, strangers, emb)
    result["H_household_of_4"] = summarise(rows)
    print("H", json.dumps(result["H_household_of_4"], indent=1), flush=True)

    # A: everyone's k-th outfit enrolled on pseudo-day k; strangers = tracklets of people absent that day.
    rows = []
    outfits_of = {p: sorted(k for k in usable if k[0] == p) for p in people}
    for day in range(max(len(v) for v in outfits_of.values())):
        gallery = [v[day] for v in outfits_of.values() if len(v) > day]
        absent = {p for p, v in outfits_of.items() if len(v) <= day}
        rows += run_day(gallery, door, by_outfit, [t for t in tr if t["pid"] in absent], emb)
    result["A_everyone_enrolled"] = summarise(rows)
    print("A", json.dumps(result["A_everyone_enrolled"], indent=1))
    out = data_dir() / "logs" / f"handover_mevid_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(result, indent=1))
    print("->", out)


def face() -> None:
    """Face at the door: enrol each test person from their FRONT check-in photos, then run the live face step
    (detector, quality gate, match threshold from configs/face.yaml) on every processed frame of each outfit's door
    track. The track is named when min_face_votes matches agree (as IdentityResolver does). Everything in memory:
    no embedding or photo is written anywhere (lab-PC privacy rule; these are public dataset actors anyway).
    The check-in ID = the bbox person ID (verified: all 54 test people's outfit numbers appear in their check-in names)."""
    import cv2

    from homeguard.vision.face import FaceAnalyzer, load_face_config
    from homeguard.vision.face_gallery import FaceGallery
    cfg = load_face_config()
    analyzer = FaceAnalyzer(cfg)
    emb = pickle.loads(CACHE.read_bytes())
    tr = [t for t in tracklets() if t["k"] in emb]
    people = sorted({t["pid"] for t in tr})
    gallery, enrolled = FaceGallery(), 0
    for pid in people:
        vecs = []
        # Front photos only; names mix "-f.jpg" / "-F.jpg" and sometimes contain spaces (found on the first run,
        # which enrolled nobody because it matched lowercase only).
        fronts = [p for p in (ROOT / "mevid-v1-actor-checkin-photos").iterdir()
                  if p.name.split("-")[0] == f"{pid:03d}" and p.name.replace(" ", "").lower().endswith("-f.jpg")]
        for photo in sorted(fronts):
            faces, _ = analyzer.analyze(cv2.imread(str(photo)))
            vecs += [f.embedding for f in faces if f.embedding is not None][:1]
        if vecs:
            gallery.add(str(pid), np.stack(vecs))
            enrolled += 1
    by_outfit: dict = {}
    for t in tr:
        by_outfit.setdefault((t["pid"], t["outfit"]), []).append(t)
    door = {key: max(ts, key=lambda t: emb[t["k"]]["median_h"]) for key, ts in by_outfit.items()}
    min_votes = load_identity_config().min_face_votes
    rows = []
    for (pid, _), t in door.items():
        detected = good = 0
        votes: dict[str, int] = {}
        for name in t["chips"][::STEP]:
            img = cv2.imread(str(chip_path(name)))
            if img is None:
                continue
            all_faces, _ = analyzer.analyze(img)  # all detected faces; only those passing the gate are embedded
            detected += bool(all_faces)
            for f in [f for f in all_faces if f.quality.ok]:
                good += 1
                m = gallery.match(f.embedding, cfg.match_threshold)
                if m.name is not None:
                    votes[m.name] = votes.get(m.name, 0) + 1
        named = [n for n, v in votes.items() if v >= min_votes]
        rows.append({"frames": len(t["chips"][::STEP]), "frames_with_a_face": detected, "faces_passing_gate": good,
                     "result": "none" if not named else "conflict" if len(named) > 1 else
                     "correct" if named[0] == str(pid) else "wrong", "median_crop_h": emb[t["k"]]["median_h"]})
    n = len(rows)
    out = {"date": datetime.now().isoformat(timespec="seconds"), "people_enrolled": enrolled, "door_tracks": n,
           "named_correctly": round(sum(r["result"] == "correct" for r in rows) / n, 3),
           "named_wrongly": round(sum(r["result"] == "wrong" for r in rows) / n, 3),
           "not_named": round(sum(r["result"] in ("none", "conflict") for r in rows) / n, 3),
           "tracks_with_any_face": round(sum(r["frames_with_a_face"] > 0 for r in rows) / n, 3),
           "tracks_with_a_face_passing_the_gate": round(sum(r["faces_passing_gate"] > 0 for r in rows) / n, 3),
           "median_door_crop_height_px": float(np.median([r["median_crop_h"] for r in rows]))}
    path = data_dir() / "logs" / f"handover_mevid_face_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(out, indent=1))  # aggregate numbers only
    print(json.dumps(out, indent=1), "\n->", path)


if __name__ == "__main__":
    {"embed": embed, "score": score, "face": face}[sys.argv[1]]()
