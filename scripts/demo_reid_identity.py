"""Carry an identity from one camera to another on Market-1501 (PUBLIC data, 6 cameras), and use
the same simulation to choose identity.yaml's body threshold and margin.

    uv run python scripts/demo_reid_identity.py                 # sweep + held-out report + figure

How one simulated "day" works (one trial):
- One Market camera plays the DOOR camera. N people seen on it are today's "family". Their door
  track gets 2 simulated face matches (Market has no usable faces; the face step itself is measured
  in Phase 4), so IdentityResolver names the track and stores its body crops in the day gallery.
- Each family member then appears on ANOTHER camera as a new track (up to 8 crops). The resolver
  should name them (PROBABLE). N strangers (never at the door) also appear and should stay
  UNKNOWN or AMBIGUOUS.
- Outcomes: family named correctly / named wrongly / not named; strangers given a family name.

Fair choice: thresholds are chosen on even person ids, then reported on odd ids (unseen people).
Embeddings of the Market test set are cached in ~/hg-data/reid_eval/ (public data).
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from eval_reid_market import embed_paths, load_split
from homeguard.config import data_dir
from homeguard.logging_setup import setup_logging
from homeguard.vision.identity import IdentityResolver, Status, load_identity_config
from homeguard.vision.reid import ReidEncoder, load_reid_config

log = logging.getLogger("demo_reid_identity")

T0 = datetime(2026, 11, 1, 9, 0)
MAX_CROPS = 8


def load_embeddings(model: str) -> tuple[list[Path], np.ndarray, np.ndarray, np.ndarray]:
    cache = data_dir() / "reid_eval" / f"{model}_market_test.npz"
    q_paths, q_pids, q_cams = load_split("query", drop_junk=False)
    g_paths, g_pids, g_cams = load_split("bounding_box_test", drop_junk=True)
    paths = q_paths + g_paths
    pids, cams = np.concatenate([q_pids, g_pids]), np.concatenate([q_cams, g_cams])
    if cache.exists():
        emb = np.load(cache)["emb"]
    else:
        enc = ReidEncoder(load_reid_config(model=model))
        emb = embed_paths(enc, paths)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, emb=emb)
    keep = pids > 0  # drop the 0000 distractors: they have no identity
    return [p for p, k in zip(paths, keep) if k], emb[keep], pids[keep], cams[keep]


class Tracks:
    """Index: (person, camera) -> crop indices, for people with >= 3 crops on that camera."""

    def __init__(self, pids: np.ndarray, cams: np.ndarray) -> None:
        self.by: dict[tuple[int, int], np.ndarray] = {}
        for pid, cam in set(zip(pids.tolist(), cams.tolist())):
            idx = np.nonzero((pids == pid) & (cams == cam))[0]
            if len(idx) >= 3:
                self.by[(pid, cam)] = idx

    def cameras_of(self, pid: int) -> list[int]:
        return sorted(c for (p, c) in self.by if p == pid)


def make_trials(tracks: Tracks, pid_ok, n_family: int, n_trials: int, seed: int) -> list[dict]:
    """Fixed random days, so every threshold setting is scored on exactly the same situations."""
    rng = np.random.default_rng(seed)
    trials = []
    while len(trials) < n_trials:
        door = int(rng.integers(1, 7))
        family_pool = [p for p in {p for (p, c) in tracks.by if c == door}
                       if pid_ok(p) and len(tracks.cameras_of(p)) >= 2]
        stranger_pool = [p for p in {p for (p, c) in tracks.by if c != door}
                         if pid_ok(p) and door not in tracks.cameras_of(p)]
        if len(family_pool) < n_family or len(stranger_pool) < n_family:
            continue
        family = rng.choice(sorted(family_pool), n_family, replace=False)
        strangers = rng.choice(sorted(stranger_pool), n_family, replace=False)
        trial = {"door": door, "family": [], "strangers": []}
        for pid in family:
            other = int(rng.choice([c for c in tracks.cameras_of(pid) if c != door]))
            trial["family"].append((int(pid), tracks.by[(pid, door)][:MAX_CROPS], other,
                                    rng.permutation(tracks.by[(pid, other)])[:MAX_CROPS]))
        for pid in strangers:
            cam = int(rng.choice(tracks.cameras_of(pid)))
            trial["strangers"].append((int(pid), cam, rng.permutation(tracks.by[(pid, cam)])[:MAX_CROPS]))
        trials.append(trial)
    return trials


def run_trial(trial: dict, emb: np.ndarray, cfg) -> tuple[list[tuple[int, object]], list[tuple[int, object]]]:
    r = IdentityResolver(cfg)
    now, tid = T0, 0
    for pid, door_idx, _, _ in trial["family"]:
        tid += 1
        for i in door_idx:
            r.observe_body(f"cam{trial['door']}", tid, emb[i], now)
        for _ in range(cfg.min_face_votes):  # simulated face matches (see docstring)
            r.observe_face(f"cam{trial['door']}", tid, f"person_{pid}", 0.6, now)
        r.end_track(f"cam{trial['door']}", tid)
        now += timedelta(minutes=1)
    family_out, stranger_out = [], []
    for kind, items in (("family", trial["family"]), ("strangers", trial["strangers"])):
        for item in items:
            pid, cam, idx = (item[0], item[2], item[3]) if kind == "family" else item
            tid += 1
            for i in idx:
                r.observe_body(f"cam{cam}", tid, emb[i], now)
            ident = r.resolve(f"cam{cam}", tid, now)
            r.end_track(f"cam{cam}", tid)
            now += timedelta(minutes=1)  # one at a time: no "two places at once" checks here
            (family_out if kind == "family" else stranger_out).append((pid, ident))
    return family_out, stranger_out


def score(trials: list[dict], emb: np.ndarray, cfg) -> dict:
    fam = {"correct": 0, "wrong": 0, "not_named": 0}
    strangers_named, n_strangers = 0, 0
    for trial in trials:
        fam_out, str_out = run_trial(trial, emb, cfg)
        for pid, ident in fam_out:
            if ident.status == Status.PROBABLE:
                fam["correct" if ident.name == f"person_{pid}" else "wrong"] += 1
            else:
                fam["not_named"] += 1
        strangers_named += sum(ident.status == Status.PROBABLE for _, ident in str_out)
        n_strangers += len(str_out)
    n_fam = sum(fam.values())
    return {"family_correct": fam["correct"] / n_fam, "family_wrong": fam["wrong"] / n_fam,
            "family_not_named": fam["not_named"] / n_fam, "stranger_named": strangers_named / n_strangers,
            "family_tracks": n_fam, "stranger_tracks": n_strangers}


def demo_figure(trial: dict, paths: list[Path], emb: np.ndarray, cfg, out: Path) -> None:
    """One day: each row = door crops (named by 'face') -> the same person later on another camera
    with the resolver's answer; the last rows are strangers."""
    fam_out, str_out = run_trial(trial, emb, cfg)

    def strip(idx, n=4):
        tiles = [cv2.resize(cv2.imread(str(paths[i])), (48, 96)) for i in idx[:n]]
        tiles += [np.full((96, 48, 3), 255, np.uint8)] * (n - len(tiles))
        return np.hstack(tiles)

    def label(text, colour, width):
        bar = np.full((22, width, 3), 255, np.uint8)
        cv2.putText(bar, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
        return bar

    rows, blank = [], np.full((118, 200, 3), 255, np.uint8)
    for (pid, door_idx, cam, idx), (_, ident) in zip(trial["family"], fam_out):
        left = np.vstack([label(f"cam{trial['door']} (door): person_{pid}", (0, 0, 0), 192), strip(door_idx)])
        ok = ident.status == Status.PROBABLE and ident.name == f"person_{pid}"
        text = f"cam{cam}: {ident.name or ident.status.value} {ident.score:.2f}"
        right = np.vstack([label(text, (40, 140, 30) if ok else (30, 30, 200), 192), strip(idx)])
        rows.append(np.hstack([left, np.full((118, 24, 3), 255, np.uint8), right]))
    for (pid, cam, idx), (_, ident) in zip(trial["strangers"], str_out):
        ok = ident.status != Status.PROBABLE
        text = f"cam{cam}: {ident.status.value} {ident.score:.2f}"
        right = np.vstack([label(text, (40, 140, 30) if ok else (30, 30, 200), 192), strip(idx)])
        left = np.vstack([label("stranger (never at door)", (90, 90, 90), 192), np.full((96, 192, 3), 255, np.uint8)])
        rows.append(np.hstack([left, np.full((118, 24, 3), 255, np.uint8), right]))
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack([np.vstack([r, np.full((6, r.shape[1], 3), 255, np.uint8)]) for r in rows]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None, help="override reid.yaml")
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--family", type=int, default=4, help="people confirmed at the door per day")
    parser.add_argument("--max-stranger-named", type=float, default=0.02,
                        help="choose the setting with the most correct names whose stranger-named rate is below this")
    # Default outside the repo: the figure shows Market-1501 people (research-use terms), so it must not be committed.
    parser.add_argument("--figure", type=Path, default=data_dir() / "tmp" / "phase5_identity_demo_market.png")
    args = parser.parse_args()
    setup_logging()

    model = args.model or load_reid_config().model
    paths, emb, pids, cams = load_embeddings(model)
    tracks = Tracks(pids, cams)
    base = load_identity_config()

    calib = make_trials(tracks, lambda p: p % 2 == 0, args.family, args.trials, seed=1)
    sweep = []
    for thr in np.arange(0.60, 0.851, 0.025):
        for margin in (0.0, 0.025, 0.05, 0.1):
            cfg = load_identity_config(body_threshold=round(float(thr), 3), body_margin=margin)
            sweep.append({"threshold": round(float(thr), 3), "margin": margin, **score(calib, emb, cfg)})
    allowed = [s for s in sweep if s["stranger_named"] <= args.max_stranger_named and s["family_wrong"] <= args.max_stranger_named]
    best = max(allowed, key=lambda s: s["family_correct"]) if allowed else None
    log.info("chosen on even ids: %s", best)

    held = make_trials(tracks, lambda p: p % 2 == 1, args.family, args.trials, seed=2)
    chosen_cfg = load_identity_config(body_threshold=best["threshold"], body_margin=best["margin"]) if best else base
    report = {"model": model, "trials": args.trials, "family_per_day": args.family,
              "chosen": best, "config_file": {"threshold": base.body_threshold, "margin": base.body_margin},
              "held_out": score(held, emb, chosen_cfg),
              "held_out_config_file": score(held, emb, base),
              "held_out_family_sizes": {}}
    # Family size and the figure use the settings actually in configs/identity.yaml.
    for n in (2, 4, 8):
        trials_n = make_trials(tracks, lambda p: p % 2 == 1, n, args.trials, seed=3)
        report["held_out_family_sizes"][n] = score(trials_n, emb, base)
    demo_figure(held[0], paths, emb, base, args.figure)

    for s in sweep:
        print(s)
    print(json.dumps(report, indent=1))
    out = data_dir() / "logs" / f"demo_reid_identity_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"sweep": sweep, **report}, indent=1))
    log.info("results -> %s ; figure -> %s", out, args.figure)


if __name__ == "__main__":
    main()
