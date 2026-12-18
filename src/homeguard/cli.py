"""The `homeguard` command: doctor (check this machine), init (write the configs), run (start).

    uv run homeguard doctor              # hardware, chosen profile and why, backends, ffmpeg, cameras
    uv run homeguard doctor --no-cameras
    uv run homeguard models              # download the public models for this machine's profile
    uv run homeguard init                # questions -> configs/cameras.yaml, configs/pipeline.yaml, .env
    uv run homeguard run [main options]  # same as python -m homeguard.main
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import yaml

from homeguard.config import CONFIG_DIR, REPO_ROOT, data_dir

OK, WARN, FAIL = "ok  ", "WARN", "FAIL"


def line(status: str, what: str, detail: str = "") -> None:
    print(f"[{status}] {what}" + (f": {detail}" if detail else ""))


# ---- doctor ----------------------------------------------------------------------------------

def env_keys(path: Path) -> set[str]:
    """Names of the keys that have a value in .env. Values are never printed or returned."""
    if not path.is_file():
        return set()
    keys = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        name, sep, value = raw.partition("=")
        if sep and not raw.lstrip().startswith("#") and value.strip():
            keys.add(name.strip())
    return keys


def night_routing_lines(cfg: dict | None = None) -> list[str]:
    """configs/night.yaml in words: which cameras can get the night detector, and when."""
    from homeguard.config import CONFIG_DIR, load_yaml
    cfg = cfg if cfg is not None else load_yaml(CONFIG_DIR / "night.yaml")

    def say(c: dict) -> str:
        mode = c.get("mode", "sun")
        if mode == "sun":
            return f"sun below -6 degrees at {c.get('lat')}, {c.get('lon')}"
        if mode == "schedule":
            return f"{c.get('night_start', '18:30')}-{c.get('night_end', '06:00')} {c.get('tz', 'UTC')}"
        return mode

    out = [f"other cameras: {say(cfg.get('default') or {'mode': 'always_day'})}"]
    out += [f"{name}: {say(c or {})}" for name, c in (cfg.get("cameras") or {}).items()]
    return out


def doctor(check_cameras: bool, camera_seconds: float) -> int:
    from homeguard.runtime.hardware import probe
    from homeguard.runtime.profiles import choose, load_profiles

    problems = 0
    print(f"HomeGuard doctor - {datetime.now():%Y-%m-%d %H:%M}\n")
    line(OK if sys.version_info >= (3, 12) else FAIL, "Python", sys.version.split()[0])
    hw = probe()
    line(OK, "Machine", f"{hw.os}, {hw.cpu_name}, {hw.cpu_cores} cores / {hw.cpu_threads} threads, {hw.ram_gb} GB RAM")
    if hw.gpus:
        for g in hw.gpus:
            line(OK, "GPU", f"{g.name} ({g.vendor}{f', {g.vram_gb} GB' if g.vram_gb else ''})")
    else:
        line(WARN, "GPU", "none found (or hidden): the CPU profile will be used, with fewer cameras")
    line(OK if hw.tensorrt else WARN, "TensorRT", "installed" if hw.tensorrt else "not installed (optional: uv sync --extra tensorrt)")
    line(OK if hw.openvino else WARN, "OpenVINO", "installed" if hw.openvino else "not installed (optional: uv sync --extra openvino)")
    line(OK, "ONNX Runtime providers", ", ".join(hw.onnxruntime_providers) or "none")

    choice = choose(hw, load_profiles())
    p = choice.profile
    det = p.detector
    line(OK, "Profile", f"{p.name} - {p.description}")
    print(f"       detector {det.get('model')} @ {det.get('imgsz')} via {det.get('backend')} "
          f"({'INT8' if det.get('int8') else 'FP16' if det.get('half') else 'FP32'}), frame skip {p.frame_skip}, "
          f"up to {p.max_cameras} cameras")
    for reason in choice.reasons:
        print(f"       - {reason}")
    if p.models:
        from homeguard.runtime.profiles import resolve_models
        from homeguard.vision.detect import load_detector_config
        for note in resolve_models(p, load_detector_config().weights_dir)[2]:
            print(f"       - models: {note}")
        others = {k: v for k, v in p.models.items() if k not in ("detector_local", "detector_night")}
        print(f"       - models: {others}")
        if p.models.get("detector_night"):
            for text in night_routing_lines():
                print(f"       - night: {text}")

    try:
        import imageio_ffmpeg
        line(OK, "ffmpeg", imageio_ffmpeg.get_ffmpeg_exe())
    except Exception as e:  # noqa: BLE001 - report anything that stops ffmpeg from loading
        line(FAIL, "ffmpeg", str(e))
        problems += 1

    folder = data_dir()
    folder.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(folder).free / 1024**3
    line(OK if free_gb > 20 else WARN, "Data folder", f"{folder} ({free_gb:.0f} GB free; clips need ~20 GB)")
    weights = folder / "weights" / det.get("model", "")
    line(OK if weights.exists() else WARN, "Model", f"{weights.name} " + ("present" if weights.exists() else
                                                                            "will be downloaded on first run"))

    keys = env_keys(REPO_ROOT / ".env")
    for key, why in (("TELEGRAM_BOT_TOKEN", "alerts"), ("TELEGRAM_CHAT_ID", "alerts"),
                     ("HG_EMBEDDING_KEY", "only needed for the optional recognition")):
        line(OK if key in keys else WARN, f".env {key}", "set" if key in keys else f"missing ({why})")

    problems += check_rules()
    if check_cameras:
        problems += check_all_cameras(camera_seconds)
    print(f"\n{'All good.' if problems == 0 else f'{problems} problem(s) found.'}")
    return 1 if problems else 0


def check_rules() -> int:
    """WARN for every rule that can never fire on the cameras pipeline.yaml runs (a silent alarm is the worst kind)."""
    from homeguard.events.rules import load_rules
    from homeguard.pipeline import load_pipeline_config
    from homeguard.setup_check import review_route_lines, rule_warnings
    try:
        rules, geometry, *_ = load_rules()
        cameras = list(load_pipeline_config().cameras)
    except Exception as e:  # noqa: BLE001 - a broken config is a FAIL, whatever the error
        line(FAIL, "Rules", str(e))
        return 1
    warnings = rule_warnings(rules, geometry, cameras)
    line(WARN if warnings else OK, "Rules", f"{len(rules)} rules on {', '.join(cameras)}"
         + (f"; {len(warnings)} cannot fire as configured:" if warnings else ", all can fire"))
    for w in warnings:
        print(f"       - {w}")
    for text in review_route_lines(rules, geometry, cameras):
        print(f"       - {text}")
    return 0


def check_all_cameras(seconds: float) -> int:
    from homeguard.config import load_cameras
    from homeguard.ingest.reader import CameraReader

    problems = 0
    try:
        cameras = load_cameras()
    except Exception as e:  # noqa: BLE001
        line(FAIL, "cameras.yaml", str(e))
        return 1
    for cam in cameras.values():
        with CameraReader(cam) as reader:
            if not reader.wait_first_frame(cam.open_timeout_s):
                line(FAIL, f"Camera {cam.id}", f"no frame from {cam.safe_url}")
                problems += 1
                continue
            time.sleep(seconds)
            st = reader.stats()
            line(OK, f"Camera {cam.id}", f"{st.width}x{st.height} at {st.fps:.1f} fps ({cam.safe_url})")
    return problems


# ---- init --------------------------------------------------------------------------------------

def split_credentials(url: str, cam_id: str) -> tuple[str, dict[str, str]]:
    """rtsp://user:pass@host/... -> rtsp://${CAM_<ID>_USER}:${CAM_<ID>_PASSWORD}@host/... plus the
    values for .env, so passwords never land in configs/ (which is committed)."""
    parts = urlsplit(url)
    if parts.username is None:
        return url, {}
    prefix = "CAM_" + re.sub(r"[^A-Z0-9]", "_", cam_id.upper())
    host = parts.hostname + (f":{parts.port}" if parts.port else "")
    netloc = f"${{{prefix}_USER}}:${{{prefix}_PASSWORD}}@{host}"
    secrets = {f"{prefix}_USER": parts.username, f"{prefix}_PASSWORD": parts.password or ""}
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment)), secrets


def ask(prompt: str, default: str = "") -> str:
    try:
        answer = input(f"{prompt}{f' [{default}]' if default else ''}: ").strip()
    except EOFError:  # Ctrl-D or input ran out: stop cleanly, nothing has been written yet
        raise SystemExit("\nsetup cancelled; nothing written") from None
    return answer or default


def init(config_dir: Path, env_path: Path) -> int:
    print("HomeGuard setup. Press Enter to accept [defaults]. Existing files are backed up first.\n")
    cameras, secrets = [], {}
    while True:
        cam_id = ask(f"Camera {len(cameras) + 1} id (short name, e.g. gate; empty to finish)")
        if not cam_id:
            break
        url = ask("  RTSP URL (e.g. rtsp://user:pass@192.168.1.50:554/stream1)")
        url, found = split_credentials(url, cam_id)
        secrets.update(found)
        cameras.append({"id": cam_id, "name": ask("  Display name", cam_id), "url": url,
                        "expected_fps": int(ask("  Frames per second the camera sends", "15"))})
    if not cameras:
        print("No cameras entered; nothing written.")
        return 1
    door = ask("Which camera sees faces at the door? (id, or empty for none)")
    recognition = ask("Turn on known-person recognition (faces/body)? Only with everyone's consent. (yes/no)",
                      "no").lower().startswith("y")
    token = ask("Telegram bot token (from @BotFather; empty to skip)")
    chat = ask("Telegram chat id (empty to skip)") if token else ""

    config_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for name in ("cameras.yaml", "pipeline.yaml"):
        path = config_dir / name
        if path.exists():
            shutil.copy2(path, path.with_suffix(f".yaml.bak_{stamp}"))
    cam_doc = {"defaults": {"expected_fps": 15, "stale_after_s": 2.0, "open_timeout_s": 5.0, "read_timeout_s": 5.0,
                            "reconnect": {"initial_delay_s": 0.5, "max_delay_s": 30.0, "multiplier": 2.0,
                                          "jitter": 0.2}},
               "cameras": cameras}
    (config_dir / "cameras.yaml").write_text(
        "# Written by `homeguard init`. Passwords are in .env, not here.\n" + yaml.safe_dump(cam_doc, sort_keys=False))
    pipe_doc = {"cameras": [c["id"] for c in cameras], "profile": "auto", "recognition": recognition,
                "face_cameras": [door] if door and recognition else [], "reid_every_n": 5, "min_reid_height_px": 64,
                "tamper_every_s": 1.0, "forget_track_s": 30, "event_dir": None, "snapshots": True,
                "daily_summary_at": "21:00"}
    (config_dir / "pipeline.yaml").write_text("# Written by `homeguard init`.\n" + yaml.safe_dump(pipe_doc, sort_keys=False))

    if token:
        secrets.update(TELEGRAM_BOT_TOKEN=token, TELEGRAM_CHAT_ID=chat)
    if recognition:
        from cryptography.fernet import Fernet
        secrets.setdefault("HG_EMBEDDING_KEY", Fernet.generate_key().decode())
    if secrets:
        write_env(env_path, secrets)
    # The shipped rules point at the example camera; without this no zone rule would ever fire on yours.
    from homeguard.setup_check import retarget_examples
    moved = retarget_examples(config_dir, [c["id"] for c in cameras], door or None)
    print(f"\nWrote {config_dir / 'cameras.yaml'} and {config_dir / 'pipeline.yaml'}"
          + (f"; {len(secrets)} secret(s) to {env_path}" if secrets else "") + ".")
    if moved:
        print("Example rules now watch your cameras:\n  " + "\n  ".join(moved)
              + "\nThe zone and line SHAPES are placeholders copied from a test video: redraw them in the dashboard.")
    print("Next: `homeguard doctor` (it lists any rule that cannot fire), then `homeguard run` and draw your zones "
          "at http://127.0.0.1:8090.")
    return 0


def write_env(path: Path, values: dict[str, str]) -> None:
    """Add or replace keys in .env, keep everything else, and make the file owner-only."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    kept = [ln for ln in lines if ln.partition("=")[0].strip() not in values]
    path.write_text("\n".join(kept + [f"{k}={v}" for k, v in values.items()]) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)


# ---- selftest ------------------------------------------------------------------------------------

def selftest_recall(variants: int) -> int:
    """Print what fired on synthetic events and look-alikes; exit 1 if a rule looks inert or noisy."""
    from homeguard.recall_scenarios import KNOWN_LIMITS, MIN_RECALL, selftest
    print(f"Playing {variants} synthetic draws of each scenario through configs/rules.yaml (rules only, no models).")
    ok, rows = selftest(variants)
    for r in rows:
        note = KNOWN_LIMITS.get(r["scenario"], "") if r["result"] == "known limit" else ""
        print(f"  {r['result']:11s} {r['rule']:18s} {r['kind']:10s} {r['scenario']:34s} fired {r['fired']}/{r['n']}  {note}")
    print(f"\nEvents must fire in >= {MIN_RECALL:.0%} of draws; look-alikes never. Synthetic evidence only: it proves the "
          "rules and their timing work here, not how well your cameras see people (docs/evidence_map.md).")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def fetch_models() -> int:
    """The detector and pose model for the profile doctor picks, into the data folder."""
    from homeguard.logging_setup import setup_logging
    from homeguard.models import ModelDownloadError, fetch_for_profile
    from homeguard.pipeline import load_pipeline_config
    from homeguard.runtime.hardware import probe
    from homeguard.runtime.profiles import choose, load_profiles
    from homeguard.vision.detect import load_detector_config

    setup_logging()
    cfg = load_pipeline_config()
    profile = choose(probe(), load_profiles(), cfg.profile).profile
    actions = profile.pose_ok if cfg.actions == "auto" else bool(cfg.actions)
    try:
        paths = fetch_for_profile(profile, profile.models.get("pose_model", cfg.pose_model) if actions else None,
                                  load_detector_config().weights_dir)
    except ModelDownloadError as e:
        print(f"FAIL: {e}")
        return 2
    for p in paths:
        print(f"ok: {p} ({p.stat().st_size / 1e6:.0f} MB)")
    return 0


# ---- entry point ---------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="homeguard", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("doctor", help="check this machine and the cameras")
    d.add_argument("--no-cameras", action="store_true")
    d.add_argument("--camera-seconds", type=float, default=3.0)
    sub.add_parser("init", help="write the configs with a few questions")
    sub.add_parser("run", help="start HomeGuard (options as in python -m homeguard.main --help)", add_help=False)
    b = sub.add_parser("backup", help="database, configs, enrolled galleries and trained weights -> one local .tar")
    b.add_argument("--out", type=Path, help="default: <data>/backups/homeguard_<stamp>.tar")
    b.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    r = sub.add_parser("restore", help="check a backup's checksums, then put its files back")
    r.add_argument("archive", type=Path)
    r.add_argument("--force", action="store_true", help="replace existing files (old ones kept as .before-restore)")
    r.add_argument("--verify-only", action="store_true", help="only check the checksums")
    r.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    sub.add_parser("models", help="download the public models this machine's profile needs (resumable, retried)")
    st = sub.add_parser("selftest", help="check on this machine that the alert rules are not inert (synthetic scenes)")
    st.add_argument("--recall", action="store_true", required=True, help="play synthetic events and look-alikes")
    st.add_argument("--variants", type=int, default=10, help="random draws per scenario")
    args, rest = parser.parse_known_args(argv)
    if args.command == "selftest":
        return selftest_recall(args.variants)
    if args.command == "backup":
        from homeguard.backup import backup
        out = backup(args.out, configs=args.config_dir)
        print(f"backup written: {out}\nNot included: .env. Keep HG_EMBEDDING_KEY safe separately, or the "
              "enrolled embeddings in this backup cannot be read.")
        return 0
    if args.command == "restore":
        from homeguard.backup import restore, verify
        try:
            if args.verify_only:
                print(f"ok: {len(verify(args.archive)['files'])} files, all checksums match")
                return 0
            written = restore(args.archive, configs=args.config_dir, force=args.force)
        except (ValueError, FileExistsError) as e:
            print(f"restore refused: {e}")
            return 2
        print(f"restored {len(written)} files. Put your .env back (HG_EMBEDDING_KEY), then: uv run homeguard doctor")
        return 0
    if args.command == "models":
        return fetch_models()
    if args.command == "doctor":
        return doctor(not args.no_cameras, args.camera_seconds)
    if args.command == "init":
        return init(CONFIG_DIR, REPO_ROOT / ".env")
    from homeguard.main import main as run_main
    return run_main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
