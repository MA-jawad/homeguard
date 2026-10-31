"""Run HomeGuard live: every configured camera through the full pipeline, in one process.

    uv run python -m homeguard.main                                  # cameras from configs/pipeline.yaml
    uv run python -m homeguard.main --cameras mot02 mot04 mot09 --face-cameras mot09 --seconds 120

One reader thread per camera keeps only the newest frame (Phase 1). The main thread visits the
cameras in turn, takes each one's newest unprocessed frame and runs it through the shared models
(Pipeline). Ctrl-C or SIGTERM stops cleanly: the loop ends, the readers close their streams,
and a summary (fps, latency, events per camera) is logged and optionally saved as JSON.
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import threading
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil

from homeguard.config import data_dir, load_cameras
from homeguard.events.rules import RuleEngine
from homeguard.ingest.reader import CameraReader
from homeguard.logging_setup import setup_logging
from homeguard.pipeline import Pipeline, load_pipeline_config

log = logging.getLogger("homeguard.main")


class Stats:
    """Per-camera counters for the summary."""

    def __init__(self) -> None:
        self.frames = 0
        self.latency_ms: list[float] = []   # frame grab -> pipeline done
        self.total_ms: list[float] = []     # time inside Pipeline.process
        self.event_latency_ms: list[float] = []
        self.events = 0
        self.stage_ms: dict[str, list[float]] = {k: [] for k in ("detect", "track", "face", "reid", "rules")}


def summary(stats: dict[str, Stats], elapsed: float, cpu_percent: float, readers: dict[str, CameraReader]) -> dict:
    def pct(xs, q):
        return round(float(np.percentile(xs, q)), 1) if xs else None

    out = {"seconds": round(elapsed, 1), "process_cpu_percent": round(cpu_percent, 1), "cameras": {}}
    for cam_id, s in stats.items():
        out["cameras"][cam_id] = {
            "processed_fps": round(s.frames / elapsed, 2) if elapsed else 0,
            "camera_fps": round(readers[cam_id].stats().fps, 2),
            "reconnects": readers[cam_id].stats().reconnects,
            "latency_ms_p50": pct(s.latency_ms, 50), "latency_ms_p95": pct(s.latency_ms, 95),
            "pipeline_ms_p50": pct(s.total_ms, 50), "pipeline_ms_p95": pct(s.total_ms, 95),
            "events": s.events, "event_latency_ms_p50": pct(s.event_latency_ms, 50),
            "stage_ms_p50": {k: pct(v, 50) for k, v in s.stage_ms.items()},
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cameras", nargs="+", help="override pipeline.yaml cameras")
    parser.add_argument("--face-cameras", nargs="*", help="override pipeline.yaml face_cameras")
    parser.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = until Ctrl-C)")
    parser.add_argument("--stats-json", type=Path, help="write the run summary here")
    parser.add_argument("--no-snapshots", action="store_true")
    parser.add_argument("--rules", type=Path, help="rules file (default configs/rules.yaml)")
    parser.add_argument("--zones", type=Path, help="zones file (default configs/zones.yaml)")
    args = parser.parse_args(argv)
    setup_logging(log_file=data_dir() / "logs" / "homeguard_main.log")

    cfg = load_pipeline_config(cameras=args.cameras, face_cameras=args.face_cameras,
                               snapshots=False if args.no_snapshots else None)
    all_cams = load_cameras()
    missing = [c for c in cfg.cameras if c not in all_cams]
    if missing:
        raise SystemExit(f"unknown camera ids {missing}; see configs/cameras.yaml")

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    log.info("loading models")
    pipeline = Pipeline(cfg, engine=RuleEngine.from_config(args.rules, args.zones))
    stats = {c: Stats() for c in cfg.cameras}
    with ExitStack() as stack:
        readers = {c: stack.enter_context(CameraReader(all_cams[c])) for c in cfg.cameras}
        for c in cfg.cameras:
            pipeline.camera(c, fps=all_cams[c].expected_fps)
            if not readers[c].wait_first_frame(all_cams[c].open_timeout_s + 5):
                log.warning("%s: no frame yet; continuing (the offline rule will report it)", c)
        # Warm-up on a real frame so the first timed frame is not slowed by CUDA start-up.
        for c in cfg.cameras:
            item = readers[c].read_latest()
            if item is not None:
                pipeline.detector.warmup(item[0])
                break

        process = psutil.Process()
        process.cpu_percent(None)  # start the CPU measurement window
        last_id = {c: -1 for c in cfg.cameras}
        start = time.monotonic()
        log.info("running %s (face on %s)", list(cfg.cameras), list(cfg.face_cameras))
        while not stop.is_set() and (not args.seconds or time.monotonic() - start < args.seconds):
            did_work = False
            for c in cfg.cameras:
                item = readers[c].read_latest(newer_than=last_id[c])
                now = datetime.now()
                if item is None:
                    pipeline.health_only(c, now, readers[c].frame_age())
                    continue
                frame, grab_ts, last_id[c] = item
                records, timing, _ = pipeline.process(c, frame, now, grab_ts, readers[c].frame_age())
                s = stats[c]
                s.frames += 1
                s.total_ms.append(timing.total)
                for k in s.stage_ms:
                    s.stage_ms[k].append(getattr(timing, k))
                s.latency_ms.append((time.monotonic() - grab_ts) * 1000)
                s.events += len(records)
                s.event_latency_ms += [r.latency_ms for r in records if r.latency_ms is not None]
                did_work = True
            if not did_work:
                time.sleep(0.002)  # nothing new from any camera: do not spin the CPU
        elapsed = time.monotonic() - start
        cpu = process.cpu_percent(None)
        result = summary(stats, elapsed, cpu, readers)
    log.info("stopped; summary %s", json.dumps(result))
    if args.stats_json:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
