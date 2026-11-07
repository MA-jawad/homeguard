"""Ablation on the held-out real fall clips: what does the head-drop condition cost? Reported, NOT used to tune.

    uv run python scripts/recall_fall_ablation.py      # after scripts/recall_suite.py real (uses its cache)
"""
import json, numpy as np
import homeguard.vision.actions as A
from homeguard.recall_real import gmdcsa_clips, caucafall_clips, cache_clip, score_clip, pipe_factory
orig = A.fell
def no_drop(track, fps=A.FPS, standing_height=None):
    if len(track) < fps: return False
    r = np.array([(p.box[3]-p.box[1])/max(p.box[2]-p.box[0],1.0) for p in track]); n=int(fps)
    return bool(r[:n].max() > 1.5 and r[-n//2:].max() < 0.9)
for name, fn in (("frozen", orig), ("no head drop", no_drop)):
    A.fell = fn
    res = {}
    for c in gmdcsa_clips() + caucafall_clips():
        if c.rule != "fall": continue
        r = score_clip(c, *cache_clip(c, pipe_factory))
        k = (c.dataset, c.positive); v = res.setdefault(k, [0, 0, 0]); v[0] += 1; v[1] += r["alert"] if c.positive else r["any_alert"]; v[2] += r["state"] if c.positive else (r["state"] or r["any_alert"])
    print(name, {f"{d} {'falls' if p else 'ADL'}": v for (d, p), v in res.items()})
