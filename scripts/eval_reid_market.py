"""Evaluate OSNet body ReID on Market-1501's standard query/gallery split (PUBLIC data).

    uv run python training/download_market1501.py && uv run python training/download_reid_models.py
    uv run python scripts/eval_reid_market.py --model osnet_x1_0
    uv run python scripts/vram_watch.py -- uv run python scripts/eval_reid_market.py --model osnet_x0_25

Protocol (the standard one, as in torchreid): 3,368 query crops against 15,913 gallery crops
(bounding_box_test without the 3,819 "junk" boxes, label -1; the 2,793 "distractor" boxes, label 0,
stay in as wrong answers). For each query, gallery crops of the same person from the SAME camera
are ignored: re-identification means finding the person again on ANOTHER camera.

Reports Rank-1/5/10 (is a correct match among the top k?) and mAP (are ALL the correct matches
near the top?), speed per crop, and the cosine scores of same-person vs different-person
cross-camera pairs (used to set the threshold in identity.py). Weights are trained on MSMT17, so
this is a cross-domain test. Results go to ~/hg-data/logs/eval_reid_<model>_<stamp>.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from torchreid.metrics import evaluate_rank

from homeguard.config import REPO_ROOT, data_dir
from homeguard.logging_setup import setup_logging
from homeguard.vision.reid import ReidEncoder, load_reid_config

log = logging.getLogger("eval_reid_market")

MARKET = data_dir() / "datasets" / "market1501" / "Market-1501-v15.09.15"


def parse(path: Path) -> tuple[int, int]:
    """'0001_c1s1_001051_00.jpg' -> (person id 1, camera 1). Junk boxes are '-1_c...'."""
    pid, rest = path.stem.split("_", 1)
    return int(pid), int(rest[1])


def load_split(folder: str, drop_junk: bool) -> tuple[list[Path], np.ndarray, np.ndarray]:
    paths = sorted((MARKET / folder).glob("*.jpg"))
    labels = [parse(p) for p in paths]
    keep = [i for i, (pid, _) in enumerate(labels) if not (drop_junk and pid == -1)]
    return [paths[i] for i in keep], np.array([labels[i][0] for i in keep]), np.array([labels[i][1] for i in keep])


def embed_paths(enc: ReidEncoder, paths: list[Path]) -> np.ndarray:
    out = []
    for start in range(0, len(paths), 512):  # read images in chunks to keep memory low
        out.append(enc.embed([cv2.imread(str(p)) for p in paths[start:start + 512]]))
    return np.concatenate(out)


def time_per_crop(enc: ReidEncoder, crops: list[np.ndarray], batch: int, repeats: int = 30) -> float:
    """Median ms per crop for one call with `batch` crops (GPU synchronised)."""
    sample = (crops * (batch // len(crops) + 1))[:batch]
    for _ in range(5):
        enc.embed(sample)
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        enc.embed(sample)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000 / batch)
    return float(np.median(times))


def score_distributions(qf, gf, q_pids, g_pids, q_cams, g_cams) -> dict:
    """Cosine of every cross-camera query-gallery pair: same person (genuine) vs different (impostor)."""
    sim = qf @ gf.T
    cross = q_cams[:, None] != g_cams[None, :]
    same = q_pids[:, None] == g_pids[None, :]
    genuine, impostor = sim[cross & same], sim[cross & ~same]
    res = {"genuine_pairs": int(genuine.size), "impostor_pairs": int(impostor.size),
           "genuine_mean": float(genuine.mean()), "impostor_mean": float(impostor.mean()),
           "at_far": {}}
    for far in (1e-2, 1e-3, 1e-4):
        thr = float(np.quantile(impostor, 1 - far))
        res["at_far"][f"{far:.0e}"] = {"threshold": thr, "tar": float((genuine > thr).mean())}
    # Best-match view, as identity.py uses it: the top-1 cross-camera score of each query.
    sim_cross = np.where(cross, sim, -np.inf)
    top = sim_cross.argmax(axis=1)
    res["top1_score_correct_median"] = float(np.median(sim_cross[np.arange(len(top)), top][g_pids[top] == q_pids]))
    res["top1_score_wrong_median"] = float(np.median(sim_cross[np.arange(len(top)), top][g_pids[top] != q_pids]))
    return res


def ranked_figure(q_paths, g_paths, qf, gf, q_pids, g_pids, q_cams, g_cams, out: Path, n_query: int = 5) -> None:
    """Query on the left, its top-10 gallery matches (same-camera same-person removed, as in the
    protocol). Green border = same person, red = different person."""
    rng = np.random.default_rng(0)
    rows = []
    for qi in rng.choice(len(q_paths), n_query, replace=False):
        valid = ~((g_pids == q_pids[qi]) & (g_cams == q_cams[qi]))
        order = [g for g in np.argsort(-(gf @ qf[qi])) if valid[g]][:10]
        tiles = [cv2.copyMakeBorder(cv2.resize(cv2.imread(str(q_paths[qi])), (64, 128)), 4, 4, 4, 4,
                                    cv2.BORDER_CONSTANT, value=(80, 80, 80))]
        tiles.append(np.full((136, 16, 3), 255, np.uint8))  # gap between query and results
        for g in order:
            colour = (60, 160, 40) if g_pids[g] == q_pids[qi] else (40, 40, 210)  # BGR green / red
            tiles.append(cv2.copyMakeBorder(cv2.resize(cv2.imread(str(g_paths[g])), (64, 128)), 4, 4, 4, 4,
                                            cv2.BORDER_CONSTANT, value=colour))
        rows.append(np.hstack(tiles))
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack([np.vstack([r, np.full((8, r.shape[1], 3), 255, np.uint8)]) for r in rows]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="override reid.yaml, e.g. osnet_x0_25")
    parser.add_argument("--weights", help="weights file in <data>/weights/osnet/ (default: the public MSMT17 one)")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--flip", action="store_true", help="test-time flip averaging")
    parser.add_argument("--backend", default="torch", choices=["torch", "tensorrt", "onnx", "openvino"])
    parser.add_argument("--device", help="override reid.yaml device (e.g. cpu for onnx/openvino)")
    parser.add_argument("--figure", type=Path, help="save example ranked results here (PNG)")
    args = parser.parse_args()
    setup_logging()

    cfg = load_reid_config(model=args.model, weights=args.weights, half=False if args.fp32 else None, flip=True if args.flip else None,
                           backend=args.backend, device=args.device)
    enc = ReidEncoder(cfg)
    q_paths, q_pids, q_cams = load_split("query", drop_junk=False)
    g_paths, g_pids, g_cams = load_split("bounding_box_test", drop_junk=True)
    log.info("query %d, gallery %d (junk removed)", len(q_paths), len(g_paths))

    t0 = time.perf_counter()
    qf, gf = embed_paths(enc, q_paths), embed_paths(enc, g_paths)
    embed_s = time.perf_counter() - t0
    distmat = 1.0 - qf @ gf.T  # cosine distance
    cmc, m_ap = evaluate_rank(distmat, q_pids, g_pids, q_cams, g_cams, max_rank=50, use_metric_cuhk03=False)

    crops = [cv2.imread(str(p)) for p in q_paths[:32]]
    res = {
        "model": cfg.model, "backend": enc.backend, "precision": "fp16" if enc.half else "fp32", "flip": cfg.flip,
        "query": len(q_paths), "gallery": len(g_paths),
        "rank1": float(cmc[0]), "rank5": float(cmc[4]), "rank10": float(cmc[9]), "mAP": float(m_ap),
        "embed_all_s": embed_s,
        "ms_per_crop_batch1": time_per_crop(enc, crops, 1),
        "ms_per_crop_batch8": time_per_crop(enc, crops, 8),
        "ms_per_crop_batch32": time_per_crop(enc, crops, 32),
        "torch_max_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
        "scores": score_distributions(qf, gf, q_pids, g_pids, q_cams, g_cams),
    }
    if args.figure:
        ranked_figure(q_paths, g_paths, qf, gf, q_pids, g_pids, q_cams, g_cams, args.figure)
    print(json.dumps(res, indent=1))
    out = data_dir() / "logs" / f"eval_reid_{cfg.model}_{enc.backend}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(res, indent=1))
    log.info("results -> %s", out)


if __name__ == "__main__":
    main()
