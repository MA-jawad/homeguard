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
import os
import signal
import threading
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil

from dotenv import load_dotenv

from homeguard.api.live import LiveViews
from homeguard.bot.alerts import AlertBot
from homeguard.bot.outbox import Outbox
from homeguard.bot.transport import FakeTransport, TelegramTransport
from homeguard.config import REPO_ROOT, data_dir, load_cameras
from homeguard.events.policy import INSTANT, route
from homeguard.events.rules import RuleEngine
from homeguard.ingest.reader import CameraReader
from homeguard.logging_setup import setup_logging
from homeguard.hub import EventHub
from homeguard.pipeline import FrameInput, Pipeline, load_pipeline_config
from homeguard.runtime.hardware import probe
from homeguard.runtime.profiles import choose, load_profiles
from homeguard.storage.atomic import clean_partials
from homeguard.storage.clips import ClipRecorder, recover_clips
from homeguard.storage.config import load_storage_config
from homeguard.storage.crypto import EmbeddingCipher, KeyMissing
from homeguard.storage.db import Database
from homeguard.storage.writer import BackgroundWriter

log = logging.getLogger("homeguard.main")


class Stats:
    """Per-camera counters for the summary."""

    def __init__(self) -> None:
        self.frames = 0
        self.latency_ms: list[float] = []   # frame grab -> pipeline done
        self.total_ms: list[float] = []     # time inside Pipeline.process
        self.event_latency_ms: list[float] = []
        self.events = 0
        self.stage_ms: dict[str, list[float]] = {k: [] for k in ("detect", "track", "face", "reid", "pose", "events")}


def summary(stats: dict[str, Stats], elapsed: float, cpu_percent: float, readers: dict[str, CameraReader]) -> dict:
    def pct(xs, q):
        return round(float(np.percentile(xs, q)), 1) if xs else None

    out = {"seconds": round(elapsed, 1), "process_cpu_percent": round(cpu_percent, 1), "profile": None, "cameras": {}}
    for cam_id, s in stats.items():
        out["cameras"][cam_id] = {
            "processed_fps": round(s.frames / elapsed, 2) if elapsed else 0,
            "camera_fps": round(readers[cam_id].stats().fps, 2),
            "reconnects": readers[cam_id].stats().reconnects,
            "latency_ms_p50": pct(s.latency_ms, 50), "latency_ms_p95": pct(s.latency_ms, 95),
            "pipeline_ms_p50": pct(s.total_ms, 50), "pipeline_ms_p95": pct(s.total_ms, 95),
            "events": s.events, "event_latency_ms_p50": pct(s.event_latency_ms, 50),
            "stage_ms_p50": {k: pct(v, 50) for k, v in s.stage_ms.items()},
            "stage_ms_p95": {k: pct(v, 95) for k, v in s.stage_ms.items()},
            # Mean is what adds up to the frame budget: a stage that runs on 1 frame in 5 has a p50 of 0.
            "stage_ms_mean": {k: round(float(np.mean(v)), 2) if v else None for k, v in s.stage_ms.items()},
        }
    return out


def start_dashboard(args, pipeline: Pipeline, readers: dict, hub, live=None):
    """The local dashboard in a background thread (127.0.0.1 only: never reachable from the network)."""
    import uvicorn

    from homeguard.api.app import DashboardState, create_app
    from homeguard.config import CONFIG_DIR
    from homeguard.events.counting import LineCounter, load_count_lines
    from homeguard.events.rules import load_rules

    zones_path = args.zones or CONFIG_DIR / "zones.yaml"

    def reload_zones() -> None:  # new zones/lines from the drawing page take effect at once
        pipeline.engine.geometry = load_rules(args.rules, zones_path)[1]
        pipeline.counter = LineCounter(load_count_lines(zones_path))
        log.info("zones reloaded from %s", zones_path)

    state = DashboardState(readers=readers, db=hub.db if hub else None, writer=hub.writer if hub else None,
                           outbox=getattr(hub.bot, "outbox", None) if hub and hub.bot else None,
                           media_dir=hub.storage.media_dir if hub else None, zones_path=zones_path,
                           on_zones_changed=reload_zones, live=live, count_totals=lambda cam: line_totals(pipeline, cam))
    server = uvicorn.Server(uvicorn.Config(create_app(state), host="127.0.0.1", port=args.dashboard_port,
                                           log_level="warning"))
    threading.Thread(target=server.run, daemon=True, name="dashboard").start()
    log.info("dashboard on http://127.0.0.1:%d", args.dashboard_port)
    return server


def line_totals(pipeline: Pipeline, camera: str) -> dict[str, dict[str, int]]:
    """Today's IN / OUT per counting line of one camera, all classes together (live view labels)."""
    out: dict[str, dict[str, int]] = {}
    for (cam, line, _cls), v in pipeline.counter.day_totals(datetime.now().date()).items():
        if cam == camera:
            t = out.setdefault(line, {"in": 0, "out": 0})
            t["in"] += v["in"]
            t["out"] += v["out"]
    return out


def build_hub(pipeline: Pipeline, bot_dry_run: bool):
    """Database + clip recorder + (optional) Telegram bot around the pipeline."""
    load_dotenv(REPO_ROOT / ".env", override=False)
    storage = load_storage_config()
    try:
        cipher = EmbeddingCipher.from_env()
    except KeyMissing as e:
        log.warning("%s. Events are stored, but no face/body samples (guest approval disabled).", e)
        cipher = None
    db = Database(storage.db_path, cipher)
    # If the last run was killed: drop half-written media and rows pointing at media that never appeared.
    # SQLite repairs itself from its write-ahead log when the file is opened.
    partial = clean_partials(storage.media_dir)
    rebuilt = recover_clips(db, storage.media_dir, storage.clips)  # from the frames spooled before the kill
    cleared = db.clear_missing_media()
    if partial or cleared or rebuilt:
        log.warning("recovered after an unclean stop: %d partial files removed, %d clips rebuilt, %d media paths cleared",
                    partial, len(rebuilt), cleared)
    for cam_id in pipeline.cfg.cameras:
        db.upsert_camera(cam_id, role="door" if cam_id in pipeline.cfg.face_cameras else "")
    clips = ClipRecorder(storage.clips, storage.media_dir)
    writer = BackgroundWriter()
    pipeline.sink.writer = writer  # snapshots + event log off the camera loop too
    hub = EventHub(pipeline, db, clips, storage, writer=writer)
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    transport = None
    if bot_dry_run:
        # Every message also goes to a JSON-lines file, so a dry run can be checked (or shown) afterwards.
        transport = FakeTransport(echo=True, log_path=data_dir() / "logs" / "bot_dry_run.jsonl")
        chat = chat or "0"
    elif token and chat:
        # The transport needs the bot's handlers and the bot needs the transport: late binding.
        transport = TelegramTransport(token, on_callback=lambda c, d: hub.bot.on_callback(c, d),
                                      on_text=lambda c, t: hub.bot.on_text(c, t))
    else:
        log.warning("no TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID: events go to the database only")
    if transport is not None:
        outbox = Outbox(db, transport)
        hub.bot = AlertBot(transport, db, int(chat), on_guest_added=hub.refresh_galleries, outbox=outbox)
        # Retry loop for messages that failed (network down) or were left from the last run.
        hub.outbox_stop = threading.Event()
        threading.Thread(target=outbox.run_forever, args=(hub.outbox_stop,), daemon=True, name="outbox").start()
        left = outbox.pending_count()
        if left:
            log.info("outbox: %d message(s) from earlier still to deliver", left)
    if hub.bot is not None:  # alerts of those events went out before the kill, without their clip
        for event_id, clip in rebuilt:
            if route(db.get_event(event_id).severity) == INSTANT:
                hub.bot.send_clip(event_id, clip)
    n = hub.load_face_gallery(datetime.now())
    log.info("storage: %s; %d people with faces in the gallery; bot: %s", storage.db_path, n,
             type(transport).__name__ if transport else "off")
    return hub, transport


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cameras", nargs="+", help="override pipeline.yaml cameras")
    parser.add_argument("--face-cameras", nargs="*", help="override pipeline.yaml face_cameras")
    parser.add_argument("--recognition", action="store_true", help="enable the opt-in face/body recognition")
    parser.add_argument("--profile", help="hardware profile name (default: pipeline.yaml, usually auto)")
    parser.add_argument("--frame-skip", type=int, help="override the profile's frame skip")
    parser.add_argument("--no-batch", action="store_true", help="detect camera by camera (pipeline.yaml batch_detection)")
    parser.add_argument("--dashboard-port", type=int, default=8090, help="local dashboard port (0 = off); 127.0.0.1 only")
    parser.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = until Ctrl-C)")
    parser.add_argument("--stats-json", type=Path, help="write the run summary here")
    parser.add_argument("--no-snapshots", action="store_true")
    parser.add_argument("--rules", type=Path, help="rules file (default configs/rules.yaml)")
    parser.add_argument("--zones", type=Path, help="zones file (default configs/zones.yaml)")
    parser.add_argument("--no-storage", action="store_true", help="no database, clips or alerts (benchmarks)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override pipeline.yaml settings, e.g. --set actions=true reid_schedule=fixed")
    parser.add_argument("--bot-dry-run", action="store_true",
                        help="log the Telegram messages instead of sending them (no token needed)")
    args = parser.parse_args(argv)
    setup_logging(log_file=data_dir() / "logs" / "homeguard_main.log")

    import yaml
    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        overrides[key] = yaml.safe_load(value)  # "true" -> True, "15" -> 15, "rules" -> "rules"
    cfg = load_pipeline_config(cameras=args.cameras, face_cameras=args.face_cameras,
                               snapshots=False if args.no_snapshots else None,
                               recognition=True if args.recognition else None, **overrides)
    all_cams = load_cameras()
    missing = [c for c in cfg.cameras if c not in all_cams]
    if missing:
        raise SystemExit(f"unknown camera ids {missing}; see configs/cameras.yaml")

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    hw = probe()
    choice = choose(hw, load_profiles(), args.profile or cfg.profile)
    log.info("hardware: %s, %d cores, %.0f GB RAM, GPUs %s", hw.cpu_name, hw.cpu_cores, hw.ram_gb,
             [f"{g.name} {g.vram_gb} GB" for g in hw.gpus] or "none")
    for reason in choice.reasons:
        log.info("profile check: %s", reason)
    profile = choice.profile
    if len(cfg.cameras) > profile.max_cameras:
        log.warning("%d cameras but profile %s is sized for %d: expect a low frame rate per camera",
                    len(cfg.cameras), profile.name, profile.max_cameras)
    skip = args.frame_skip or profile.frame_skip
    batch_detect = cfg.batch_detection and not args.no_batch and len(cfg.cameras) > 1
    log.info("loading models (profile %s, frame skip %d, recognition %s)", profile.name, skip,
             "on" if cfg.recognition else "off")
    actions = profile.pose_ok if cfg.actions == "auto" else bool(cfg.actions)
    log.info("suspicious-activity actions (pose): %s", "on" if actions else "off")
    # Fetch the public models first, with retries: a failed download should be one clear line, not a traceback
    # from deep inside the model loader (fresh-clone test, 2026-11-08).
    from homeguard.models import ModelDownloadError, fetch_for_profile
    from homeguard.runtime.profiles import resolve_models
    from homeguard.vision.detect import load_detector_config
    weights_dir = load_detector_config().weights_dir
    detector_overrides, model_overrides, notes = resolve_models(profile, weights_dir)
    for note in notes:
        log.info("models: %s", note)
    try:
        fetch_for_profile(profile, model_overrides.get("pose_model", cfg.pose_model) if actions else None, weights_dir)
    except ModelDownloadError as e:
        log.error("%s", e)
        return 2
    pipeline = Pipeline(cfg, engine=RuleEngine.from_config(args.rules, args.zones), detector_overrides=detector_overrides,
                        zones_path=args.zones, with_actions=actions, model_overrides=model_overrides)
    hub, transport = (None, None) if args.no_storage else build_hub(pipeline, args.bot_dry_run)
    stats = {c: Stats() for c in cfg.cameras}
    with ExitStack() as stack:
        readers = {c: stack.enter_context(CameraReader(all_cams[c])) for c in cfg.cameras}
        for c in cfg.cameras:
            pipeline.camera(c, fps=all_cams[c].expected_fps / skip)  # the tracker sees 1 in `skip` frames
            if not readers[c].wait_first_frame(all_cams[c].open_timeout_s + 5):
                log.warning("%s: no frame yet; continuing (the offline rule will report it)", c)
        # Warm-up on a real frame so the first timed frame is not slowed by CUDA start-up.
        for c in cfg.cameras:
            item = readers[c].read_latest()
            if item is not None:
                pipeline.detector.warmup(item[0])
                break

        live = LiveViews()  # newest processed frame + tracks per camera, for the dashboard's boxes
        server = start_dashboard(args, pipeline, readers, hub, live) if args.dashboard_port else None
        process = psutil.Process()
        process.cpu_percent(None)  # start the CPU measurement window
        last_id = {c: -1 for c in cfg.cameras}
        start = time.monotonic()
        log.info("running %s (face on %s)", list(cfg.cameras), list(cfg.face_cameras))
        while not stop.is_set() and (not args.seconds or time.monotonic() - start < args.seconds):
            did_work = False
            # 1. Collect the newest unprocessed frame of every camera.
            batch = []  # (camera, frame, grab_ts, now)
            for c in cfg.cameras:
                # Wait until `skip` new frames have arrived, then take the newest (frame skip from the profile).
                item = readers[c].read_latest(newer_than=last_id[c] + skip - 1 if last_id[c] >= 0 else -1)
                now = datetime.now()
                if item is None:
                    records = pipeline.health_only(c, now, readers[c].frame_age())
                    if hub is not None and records:
                        hub.on_records(c, records, now, time.monotonic())
                    continue
                frame, grab_ts, last_id[c] = item
                batch.append((c, frame, grab_ts, now))
            # 2. Detect on all of them at once (or one by one), then run the rest per camera.
            dets: list = [None] * len(batch)
            per_frame_ms = None
            if batch and batch_detect:
                dets, total_ms = pipeline.detect_many([(c, frame, now) for c, frame, _, now in batch])
                per_frame_ms = total_ms / len(batch)
            # 3. Everything after detection: per camera, except ReID and pose, which run once for the
            #    crops of all cameras (Pipeline.process_batch).
            inputs = [FrameInput(c, frame, now, grab_ts, readers[c].frame_age(), det, per_frame_ms)
                      for (c, frame, grab_ts, now), det in zip(batch, dets)]
            def finish(c, frame, grab_ts, now, records, timing, tracked) -> None:
                """Hand one camera's results on (events, clips, counts, live view) and record its stats."""
                if server is not None:
                    live.update(c, frame, tracked)
                if hub is not None:
                    hub.on_frame(c, frame, grab_ts, now)
                    hub.on_records(c, records, now, grab_ts)
                    hub.on_crossings(pipeline.crossings.get(c, []))
                s = stats[c]
                s.frames += 1
                s.total_ms.append(timing.total)
                for k in s.stage_ms:
                    s.stage_ms[k].append(getattr(timing, k))
                s.latency_ms.append((time.monotonic() - grab_ts) * 1000)
                s.events += len(records)
                s.event_latency_ms += [r.latency_ms for r in records if r.latency_ms is not None]

            if inputs and (pipeline.reid is not None or pipeline.pose is not None):
                # ReID / pose of all cameras in one call: every camera's results are ready together.
                for (c, frame, grab_ts, now), (records, timing, tracked) in zip(batch, pipeline.process_batch(inputs)):
                    finish(c, frame, grab_ts, now, records, timing, tracked)
            else:
                # Nothing to batch (no ReID, no pose, e.g. the CPU profiles): each camera's results go out
                # as soon as they are ready, not after the last camera (measured: +10 ms p50 otherwise).
                for (c, frame, grab_ts, now), one in zip(batch, inputs):
                    records, timing, tracked = pipeline.process_batch([one])[0]
                    finish(c, frame, grab_ts, now, records, timing, tracked)
            did_work = did_work or bool(inputs)
            if not did_work:
                time.sleep(0.002)  # nothing new from any camera: do not spin the CPU
            if hub is not None:
                hub.housekeeping(datetime.now())
        elapsed = time.monotonic() - start
        cpu = process.cpu_percent(None)
        result = summary(stats, elapsed, cpu, readers)
        result["profile"] = profile.name
        result["batch_detection"] = batch_detect
    if hub is not None:
        hub.clips.flush()  # finish clips of the last events before exiting
        hub.writer.close()  # write everything still queued
        if getattr(hub, "outbox_stop", None) is not None:
            hub.outbox_stop.set()
        result["writer"] = hub.writer.stats()
        log.info("background writer: %s", hub.writer.stats())
    if transport is not None and hasattr(transport, "stop"):
        transport.stop()
    if server is not None:
        server.should_exit = True
    log.info("stopped; summary %s", json.dumps(result))
    if args.stats_json:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
