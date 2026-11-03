"""Re-link briefly lost tracks: give a "new" track the ID of the person it really is.

ByteTrack loses a person who is hidden for longer than its buffer, or whose detection drops for a
few frames, and then starts a NEW id when they reappear. Downstream that looks like a new person:
a zone "entry" fires again, a line crossing is counted twice, identity starts from zero
(docs/metrics.md: most false zone events came from this).

When the tracker reports a new id, we look at tracks lost in the last `max_gap_s` seconds:
- same class;
- the new box is near where the lost track should be NOW (last centre + its recent velocity x the
  time it has been gone), within `max_dist` body heights;
- similar size (height ratio within [size_ratio, 1/size_ratio]);
- optionally, similar appearance: cosine of OSNet body embeddings >= `min_similarity`.
The closest match wins, and each lost track can be claimed only once. The new id is then reported
under the old id from then on (an alias), so everything downstream sees one continuous person.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import supervision as sv


@dataclass
class TrackMemory:
    class_id: int
    last_t: float
    box: np.ndarray
    history: list[tuple[float, np.ndarray]] = field(default_factory=list)  # (t, centre), last few
    embedding: np.ndarray | None = None
    n_embeddings: int = 0

    def velocity(self) -> np.ndarray:
        if len(self.history) < 2:
            return np.zeros(2)
        (t0, c0), (t1, c1) = self.history[0], self.history[-1]
        return (c1 - c0) / max(t1 - t0, 1e-6)


def centre(box) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], float)


class TrackRelinker:
    def __init__(self, max_gap_s: float = 3.0, max_dist: float = 1.0, size_ratio: float = 0.6,
                 min_similarity: float | None = None,
                 embed_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
                 embed_every: int = 10) -> None:
        self.max_gap_s = max_gap_s
        self.max_dist = max_dist
        self.size_ratio = size_ratio
        self.min_similarity = min_similarity       # None = position only
        self.embed_fn = embed_fn if min_similarity is not None else None
        self.embed_every = embed_every
        self.alias: dict[int, int] = {}            # tracker id -> canonical id
        self.tracks: dict[int, TrackMemory] = {}   # canonical id -> memory
        self.frame = 0
        self.relinks = 0

    def update(self, t: float, tracked: sv.Detections, image: np.ndarray | None = None) -> sv.Detections:
        """Rewrite tracked.tracker_id with canonical ids (returns a copy)."""
        self.frame += 1
        if len(tracked) == 0 or tracked.tracker_id is None:
            return tracked
        ids = [int(i) for i in tracked.tracker_id]
        new = [k for k, tid in enumerate(ids) if tid not in self.alias and tid not in self.tracks]
        live = {self.alias.get(tid, tid) for tid in ids}
        embeddings = {}
        if self.embed_fn is not None and image is not None:
            # Embed new tracks (needed to judge them) and every track now and then (keep memories fresh).
            pick = [k for k, tid in enumerate(ids) if k in new or (self.frame + tid) % self.embed_every == 0]
            if pick:
                for k, e in zip(pick, self.embed_fn(image, tracked.xyxy[pick])):
                    embeddings[k] = e
        lost = {cid: m for cid, m in self.tracks.items() if cid not in live and t - m.last_t <= self.max_gap_s}
        claimed = set()
        for k in new:
            best, best_d = None, np.inf
            box, cls = tracked.xyxy[k], int(tracked.class_id[k]) if tracked.class_id is not None else 0
            h = max(box[3] - box[1], 1.0)
            for cid, m in lost.items():
                if cid in claimed or m.class_id != cls:
                    continue
                old_h = max(m.box[3] - m.box[1], 1.0)
                if not (self.size_ratio <= h / old_h <= 1 / self.size_ratio):
                    continue
                predicted = centre(m.box) + m.velocity() * (t - m.last_t)
                d = np.linalg.norm(centre(box) - predicted) / ((h + old_h) / 2)
                if d > self.max_dist:
                    continue
                if self.min_similarity is not None:
                    if k not in embeddings or m.embedding is None:
                        continue
                    if float(embeddings[k] @ (m.embedding / np.linalg.norm(m.embedding))) < self.min_similarity:
                        continue
                if d < best_d:
                    best, best_d = cid, d
            if best is not None:
                self.alias[ids[k]] = best
                claimed.add(best)
                self.relinks += 1
        # One id per person per frame, always. If two tracker ids now map to the same canonical id
        # (the tracker found the original again, or an older alias came back), the original id keeps
        # it, otherwise the alias made first; the other aliases are cancelled.
        owners: dict[int, list[int]] = {}
        for tid in ids:
            owners.setdefault(self.alias.get(tid, tid), []).append(tid)
        alias_order = {tid: n for n, tid in enumerate(self.alias)}  # dicts keep insertion order
        for cid, tids in owners.items():
            if len(tids) > 1:
                keep = cid if cid in tids else min(tids, key=lambda x: alias_order.get(x, -1))
                for tid in tids:
                    if tid != keep:
                        self.alias.pop(tid, None)
        out = tracked[np.arange(len(tracked))]  # a copy we can modify
        canonical = np.array([self.alias.get(tid, tid) for tid in ids], dtype=int)
        out.tracker_id = canonical
        for k, cid in enumerate(canonical):
            m = self.tracks.get(cid)
            box = tracked.xyxy[k]
            cls = int(tracked.class_id[k]) if tracked.class_id is not None else 0
            if m is None:
                m = self.tracks[cid] = TrackMemory(cls, t, box)
            m.last_t, m.box = t, box
            m.history.append((t, centre(box)))
            del m.history[:-10]
            if k in embeddings:  # running mean of the body appearance
                e = embeddings[k]
                m.embedding = e if m.embedding is None else (m.embedding * m.n_embeddings + e) / (m.n_embeddings + 1)
                m.n_embeddings += 1
        for cid in [c for c, m in self.tracks.items() if t - m.last_t > self.max_gap_s * 3]:
            del self.tracks[cid]  # forget long-gone tracks
        return out
