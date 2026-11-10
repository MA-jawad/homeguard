"""Evaluate face verification (SCRFD + ArcFace) on LFW, a PUBLIC dataset of public figures.

    uv run python training/download_lfw.py
    uv run python scripts/eval_face_lfw.py                         # buffalo_l and buffalo_s
    uv run python scripts/eval_face_lfw.py --packs buffalo_l --degrade

What it measures, per model pack:
1. Official LFW protocol (6000 pairs, 10 folds): accuracy with the threshold picked on 9 folds and
   tested on the 10th. This number is comparable with papers.
2. ROC on ALL pairs: every same-person pair (genuine) and every different-person pair (impostor,
   about 87 million) among the 13,233 images. The official protocol has only 3000 impostor pairs,
   which cannot measure FAR 1e-4 (that would be 0.3 false accepts). All pairs can.
   We report TAR (true accept rate) at FAR (false accept rate) 1e-3, 1e-4 and 1e-5.
3. --degrade: how the chosen threshold holds up when one image of each official pair is made
   worse (lower resolution, blur), like a CCTV face compared with a good enrolment photo.

Embeddings of LFW are cached in ~/hg-data/face_eval/<pack>/ (public data; never in the repo).
The ROC plot goes to docs/images/phase4_lfw_roc.png; full results to ~/hg-data/logs/.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from homeguard.config import REPO_ROOT, data_dir
from homeguard.logging_setup import setup_logging
from homeguard.vision.face import Face, FaceAnalyzer, load_face_config

log = logging.getLogger("eval_face_lfw")

LFW_DIR = data_dir() / "datasets" / "lfw"
FAR_TARGETS = (1e-3, 1e-4, 1e-5)
HIST_EDGES = np.linspace(-1.0, 1.0, 4001)  # cosine-score bins, 0.0005 wide
COLORS = {"buffalo_l": "#2a78d6", "buffalo_s": "#eb6834"}  # categorical slots 1 and 2


# ---- data ---------------------------------------------------------------------------

def image_path(name: str, number: int) -> Path:
    return LFW_DIR / "lfw" / name / f"{name}_{number:04d}.jpg"


@dataclass
class Pairs:
    a: list[Path]
    b: list[Path]
    same: np.ndarray  # bool
    fold: np.ndarray  # 0..9


def read_pairs(path: Path) -> Pairs:
    """pairs.txt: header "10 300", then per fold 300 same lines (name i j) and 300 different
    lines (name1 i name2 j)."""
    lines = path.read_text().splitlines()
    n_folds, per_fold = map(int, lines[0].split())
    a, b, same, fold = [], [], [], []
    for k, line in enumerate(lines[1:]):
        parts = line.split()
        if len(parts) == 3:
            a.append(image_path(parts[0], int(parts[1])))
            b.append(image_path(parts[0], int(parts[2])))
            same.append(True)
        else:
            a.append(image_path(parts[0], int(parts[1])))
            b.append(image_path(parts[2], int(parts[3])))
            same.append(False)
        fold.append(k // (2 * per_fold))
    assert len(a) == n_folds * per_fold * 2, "unexpected pairs.txt size"
    return Pairs(a, b, np.array(same), np.array(fold))


def central_face(faces: list[Face], shape: tuple[int, ...]) -> Face | None:
    """LFW photos are centred on the labelled person; other faces in the photo are bystanders."""
    if not faces:
        return None
    centre = np.array([shape[1] / 2, shape[0] / 2])
    return min(faces, key=lambda f: np.linalg.norm((f.box[:2] + f.box[2:]) / 2 - centre))


@dataclass
class Embedded:
    paths: list[Path]
    identity: np.ndarray     # int per image
    emb: np.ndarray          # (N, 512); rows of NaN where no face was found
    face_px: np.ndarray
    det_score: np.ndarray
    sharpness: np.ndarray
    yaw: np.ndarray
    pitch: np.ndarray
    detect_ms: np.ndarray
    embed_ms: np.ndarray

    @property
    def found(self) -> np.ndarray:
        return ~np.isnan(self.emb[:, 0])

    def index(self) -> dict[Path, int]:
        return {p: i for i, p in enumerate(self.paths)}


def analyse_one(analyzer: FaceAnalyzer, image: np.ndarray) -> tuple[Face | None, float, float]:
    t0 = time.perf_counter()
    face = central_face(analyzer.detect(image), image.shape)
    t1 = time.perf_counter()
    if face is not None:
        analyzer.embed([face])
    return face, (t1 - t0) * 1000, (time.perf_counter() - t1) * 1000


def embed_all(analyzer: FaceAnalyzer, cache: Path) -> Embedded:
    """Embed every LFW image once (about 13k). Cached, so later runs take seconds."""
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        log.info("loaded cached embeddings %s", cache)
        return Embedded([Path(p) for p in z["paths"]], *(z[k] for k in (
            "identity", "emb", "face_px", "det_score", "sharpness", "yaw", "pitch", "detect_ms", "embed_ms")))
    paths = sorted((LFW_DIR / "lfw").glob("*/*.jpg"))
    names = sorted({p.parent.name for p in paths})
    name_id = {n: i for i, n in enumerate(names)}
    n = len(paths)
    emb = np.full((n, 512), np.nan, np.float32)
    cols = {k: np.full(n, np.nan) for k in ("face_px", "det_score", "sharpness", "yaw", "pitch", "detect_ms", "embed_ms")}
    analyse_one(analyzer, cv2.imread(str(paths[0])))  # warm-up: first CUDA calls are slow
    for i, p in enumerate(paths):
        face, det_ms, emb_ms = analyse_one(analyzer, cv2.imread(str(p)))
        cols["detect_ms"][i], cols["embed_ms"][i] = det_ms, emb_ms
        if face is not None:
            emb[i] = face.embedding
            q = face.quality
            cols["face_px"][i], cols["det_score"][i], cols["sharpness"][i] = q.face_px, q.det_score, q.sharpness
            cols["yaw"][i], cols["pitch"][i] = q.yaw, q.pitch
        if (i + 1) % 2000 == 0:
            log.info("  embedded %d / %d", i + 1, n)
    identity = np.array([name_id[p.parent.name] for p in paths])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, paths=np.array([str(p) for p in paths]), identity=identity, emb=emb, **cols)
    return Embedded(paths, identity, emb, *(cols[k] for k in (
        "face_px", "det_score", "sharpness", "yaw", "pitch", "detect_ms", "embed_ms")))


# ---- metrics ------------------------------------------------------------------------

def pair_scores(emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
    """Cosine per pair. A pair with a missing face scores -1: counted as "not the same"
    (a conservative choice: a missed face cannot be a correct accept)."""
    s = np.sum(emb_a * emb_b, axis=1)
    return np.where(np.isnan(s), -1.0, s)


def tenfold_accuracy(scores: np.ndarray, same: np.ndarray, fold: np.ndarray) -> tuple[float, float, float]:
    """Standard LFW protocol: best threshold on 9 folds, accuracy on the held-out fold."""
    accs, thrs = [], []
    for k in range(10):
        train, test = fold != k, fold == k
        candidates = np.unique(scores[train])
        acc_train = [np.mean((scores[train] >= t) == same[train]) for t in candidates]
        thr = candidates[int(np.argmax(acc_train))]
        accs.append(np.mean((scores[test] >= thr) == same[test]))
        thrs.append(thr)
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(thrs))


def all_pair_histograms(emb: np.ndarray, identity: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Histograms of genuine and impostor cosine scores over every unordered pair of kept images.

    87M impostor scores do not fit comfortably in memory as a list, but a histogram with
    0.0005-wide bins does, and it is exact enough to read off thresholds."""
    e, ids = emb[keep], identity[keep]
    genuine = np.zeros(len(HIST_EDGES) - 1, np.int64)
    impostor = np.zeros_like(genuine)
    block = 1024
    for start in range(0, len(e), block):
        s = e[start:start + block] @ e.T                       # (block, N)
        rows = np.arange(start, min(start + block, len(e)))[:, None]
        upper = np.arange(len(e))[None, :] > rows               # each pair once, no self-pairs
        same = ids[start:start + block, None] == ids[None, :]
        genuine += np.histogram(s[upper & same], HIST_EDGES)[0]
        impostor += np.histogram(s[upper & ~same], HIST_EDGES)[0]
    return genuine, impostor


@dataclass
class Roc:
    thresholds: np.ndarray  # left bin edges
    far: np.ndarray         # fraction of impostor pairs with score >= threshold
    tar: np.ndarray         # fraction of genuine pairs with score >= threshold
    n_genuine: int
    n_impostor: int

    def at_far(self, target: float) -> tuple[float, float, float]:
        """Lowest threshold whose FAR is still <= target -> (threshold, TAR, actual FAR)."""
        ok = np.nonzero(self.far <= target)[0]
        i = ok[0]
        return float(self.thresholds[i]), float(self.tar[i]), float(self.far[i])

    def at_threshold(self, thr: float) -> tuple[float, float]:
        i = int(np.searchsorted(self.thresholds, thr))
        return float(self.tar[i]), float(self.far[i])


def roc_from_histograms(genuine: np.ndarray, impostor: np.ndarray) -> Roc:
    # "score >= edge" counts = reverse cumulative sum of the bins from that edge upwards.
    g = np.cumsum(genuine[::-1])[::-1] / genuine.sum()
    i = np.cumsum(impostor[::-1])[::-1] / impostor.sum()
    return Roc(HIST_EDGES[:-1], i, g, int(genuine.sum()), int(impostor.sum()))


# ---- degradation (CCTV-like probe vs good enrolment photo) --------------------------

def degrade(image: np.ndarray, kind: str, level: float, face_px: float) -> np.ndarray:
    if kind == "resolution":
        # Shrink so the face is `level` px across, then scale back: detail is lost the way a
        # distant face loses it, but the detector still sees a normal-sized face.
        scale = min(level / face_px, 1.0)
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    if kind == "blur":
        return cv2.GaussianBlur(image, (0, 0), sigmaX=level)
    raise ValueError(kind)


def run_degradation(analyzer: FaceAnalyzer, data: Embedded, pairs: Pairs, threshold: float,
                    gate_cfg) -> list[dict]:
    """Degrade image B of every official pair; image A stays clean (the "enrolment" photo)."""
    idx = data.index()
    ia = np.array([idx[p] for p in pairs.a])
    rows = []
    for kind, levels in (("resolution", [64, 48, 32, 24, 16, 12]), ("blur", [1, 2, 3, 4])):
        for level in levels:
            emb_b = np.full((len(pairs.b), 512), np.nan, np.float32)
            sharp, passed = [], []
            cache: dict[Path, tuple[np.ndarray, float, bool]] = {}
            for k, p in enumerate(pairs.b):
                if p not in cache:
                    j = idx[p]
                    img = degrade(cv2.imread(str(p)), kind, level, data.face_px[j] if data.found[j] else 100.0)
                    face, _, _ = analyse_one(analyzer, img)
                    if face is None:
                        cache[p] = (np.full(512, np.nan, np.float32), np.nan, False)
                    else:
                        q = face.quality
                        # For "resolution" the image is scaled back up, so judge size by `level`.
                        small = kind == "resolution" and level < gate_cfg.min_face_px
                        cache[p] = (face.embedding, q.sharpness, q.ok and not small)
                emb_b[k], s, ok = cache[p]
                sharp.append(s)
                passed.append(ok)
            scores = pair_scores(data.emb[ia], emb_b)
            same = pairs.same
            acc, _, _ = tenfold_accuracy(scores, same, pairs.fold)
            rows.append({
                "kind": kind, "level": level,
                "faces_found": float(np.mean(~np.isnan(emb_b[:, 0]))),
                "median_sharpness": float(np.nanmedian(sharp)),
                "gate_pass": float(np.mean(passed)),
                "tenfold_acc": acc,
                "tar_at_thr": float(np.mean(scores[same] >= threshold)),
                "far_at_thr": float(np.mean(scores[~same] >= threshold)),
                "false_accepts": int(np.sum(scores[~same] >= threshold)),
                "mean_genuine_score": float(np.mean(scores[same])),
            })
            log.info("  %s", rows[-1])
    return rows


# ---- plot ---------------------------------------------------------------------------

def plot_roc(rocs: dict[str, Roc], chosen: dict[str, tuple[float, float, float]], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    for pack, roc in rocs.items():
        keep = roc.far > 0
        thr, tar, far = chosen[pack]
        # The operating point goes in the legend, so labels never collide on the curve.
        ax.plot(roc.far[keep], roc.tar[keep], color=COLORS.get(pack), linewidth=2,
                label=f"{pack}  (thr {thr:.3f}: TAR {tar:.4f} at FAR {far:.1e})")
        ax.plot([far], [tar], "o", color=COLORS.get(pack), markersize=8, markeredgecolor="white", markeredgewidth=2)
    # Nearly every curve point is at TAR > 0.99, so zoom in where the models differ.
    ax.set_ylim(0.98, 1.0005)
    ax.set_xscale("log")
    ax.set_xlim(1e-6, 1)
    ax.set_xlabel("False accept rate (impostor pairs accepted)")
    ax.set_ylabel("True accept rate")
    ax.set_title("ArcFace verification on LFW, all pairs (dots: chosen threshold)", loc="left", fontsize=11)
    ax.grid(True, which="major", color="#e5e5e5", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


# ---- main ---------------------------------------------------------------------------

def gate_mask(data: Embedded, q) -> np.ndarray:
    return (data.found & (data.face_px >= q.min_face_px) & (data.det_score >= q.min_det_score)
            & (data.sharpness >= q.min_sharpness) & (np.abs(data.yaw) <= q.max_yaw) & (np.abs(data.pitch) <= q.max_pitch))


def evaluate_pack(pack: str, pairs: Pairs, degrade_too: bool) -> tuple[dict, Roc]:
    cfg = load_face_config(pack=pack)
    analyzer = FaceAnalyzer(cfg)
    data = embed_all(analyzer, data_dir() / "face_eval" / pack / "lfw_all.npz")
    found = data.found
    res: dict = {"pack": pack, "providers": analyzer.providers, "images": len(data.paths),
                 "no_face": int((~found).sum())}

    # 1. Official protocol.
    idx = data.index()
    ia = np.array([idx[p] for p in pairs.a])
    ib = np.array([idx[p] for p in pairs.b])
    scores = pair_scores(data.emb[ia], data.emb[ib])
    acc, std, thr10 = tenfold_accuracy(scores, pairs.same, pairs.fold)
    res["official"] = {"accuracy": acc, "std": std, "mean_best_threshold": thr10,
                       "pairs_with_missing_face": int(np.sum(scores == -1.0))}

    # 2. All pairs, without and with the quality gate.
    roc = None
    for name, keep in (("all_pairs", found), ("all_pairs_gated", gate_mask(data, cfg.quality))):
        r = roc_from_histograms(*all_pair_histograms(data.emb, data.identity, keep))
        res[name] = {"images": int(keep.sum()), "genuine_pairs": r.n_genuine, "impostor_pairs": r.n_impostor,
                     "at_far": {f"{t:.0e}": dict(zip(("threshold", "tar", "far"), r.at_far(t))) for t in FAR_TARGETS},
                     "at_config_threshold": dict(zip(("tar", "far"), r.at_threshold(cfg.match_threshold)))}
        roc = roc if roc is not None else r

    # Quality statistics on clean LFW (to set the gate's thresholds sensibly).
    pct = [1, 5, 50, 95, 99]
    res["quality_percentiles"] = {k: dict(zip(map(str, pct), np.nanpercentile(getattr(data, k), pct).round(3).tolist()))
                                  for k in ("face_px", "det_score", "sharpness", "yaw", "pitch")}
    gated = gate_mask(data, cfg.quality)
    res["gate_pass_rate"] = float(gated[found].mean())
    res["gate_reject_reasons"] = {
        "small": int((found & (data.face_px < cfg.quality.min_face_px)).sum()),
        "low_score": int((found & (data.det_score < cfg.quality.min_det_score)).sum()),
        "blurry": int((found & (data.sharpness < cfg.quality.min_sharpness)).sum()),
        "turned": int((found & (np.abs(data.yaw) > cfg.quality.max_yaw)).sum()),
        "tilted": int((found & (np.abs(data.pitch) > cfg.quality.max_pitch)).sum()),
    }
    # Genuine official pairs: does a turned head lower the score?
    same = pairs.same
    max_yaw = np.maximum(np.abs(data.yaw[ia]), np.abs(data.yaw[ib]))
    res["genuine_by_yaw"] = []
    for lo, hi in ((0, 0.15), (0.15, 0.3), (0.3, 0.45), (0.45, 0.6), (0.6, 1.01)):
        m = same & (max_yaw >= lo) & (max_yaw < hi)
        if m.sum():
            res["genuine_by_yaw"].append({"yaw": f"{lo}-{hi}", "pairs": int(m.sum()),
                                          "mean_score": float(scores[m].mean()),
                                          "tar_at_thr": float(np.mean(scores[m] >= cfg.match_threshold))})

    res["timing_ms"] = {"detect_p50": float(np.percentile(data.detect_ms[1:], 50)),
                        "detect_p95": float(np.percentile(data.detect_ms[1:], 95)),
                        "embed_p50": float(np.nanpercentile(data.embed_ms[found], 50)),
                        "embed_p95": float(np.nanpercentile(data.embed_ms[found], 95))}
    if degrade_too:
        log.info("degradation runs for %s", pack)
        # Each pack at its OWN FAR 1e-5 point on clean LFW (buffalo_l's is the configured 0.33); one shared threshold
        # would compare a strict pack against a loose one.
        thr = cfg.match_threshold if pack == load_face_config().pack else res["all_pairs"]["at_far"]["1e-05"]["threshold"]
        res["degradation_threshold"] = thr
        res["degradation"] = run_degradation(analyzer, data, pairs, thr, cfg.quality)
    return res, roc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--packs", nargs="+", default=["buffalo_l", "buffalo_s"])
    parser.add_argument("--degrade", action="store_true", help="also run the resolution/blur experiments")
    parser.add_argument("--plot", type=Path, default=REPO_ROOT / "docs" / "images" / "phase4_lfw_roc.png")
    args = parser.parse_args()
    setup_logging()

    pairs = read_pairs(LFW_DIR / "pairs.txt")
    results, rocs, chosen = [], {}, {}
    for pack in args.packs:
        res, roc = evaluate_pack(pack, pairs, args.degrade and pack == args.packs[0])
        results.append(res)
        rocs[pack] = roc
        chosen[pack] = roc.at_far(1e-5)
        print(json.dumps({k: v for k, v in res.items() if k != "degradation"}, indent=1))
        for row in res.get("degradation", []):
            print(row)
    plot_roc(rocs, chosen, args.plot)
    out = data_dir() / "logs" / f"eval_face_lfw_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(results, indent=1))
    log.info("results -> %s ; plot -> %s", out, args.plot)


if __name__ == "__main__":
    main()
