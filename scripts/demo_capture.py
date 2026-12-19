"""Scripted README demo: the FULL pipeline on two public clips replayed as RTSP cameras, recorded from
the dashboard, with the Telegram bot in dry-run shown next to it.

    uv run --no-sync --with playwright python scripts/demo_capture.py                 # run, capture, compose
    uv run --no-sync --with playwright python scripts/demo_capture.py --compose RUN_DIR  # compose again only

What happens (about 4.5 minutes):
  1. scripts/fake_camera.py replays two MEVA clips (Kitware, CC BY 4.0: actors who consented, public
     bucket) as rtsp://127.0.0.1:8554/meva_front and /meva_path. MEVA is used because it is the footage
     we hold that may be shown: MOT17 (CC BY-NC-SA), Market-1501, UCF-Crime and CamNuvem (no licence
     to redistribute) are never used here.
  2. `homeguard run` (profile accuracy_cuda, bot in --bot-dry-run, dashboard on 127.0.0.1; the MEVA evaluation
     rules with the night window moved off the run time, since the footage is daytime) with its own
     data folder under the run folder, so the demo's events never mix with the real database. The
     daily summary time is set to 220 s after the cameras start, so the digest arrives during the demo.
  3. A headless Chrome (Playwright driving the system browser: nothing is downloaded) screenshots the
     dashboard ~4 times a second, switching tabs when something happens (an instant alert -> Events
     tab; the summary -> Counts tab). A second page draws the bot's dry-run messages
     (<data>/logs/bot_dry_run.jsonl) as a phone chat: our own layout, not Telegram's.
  4. Compose: MP4 (quiet parts fast-forwarded, alert and summary at real speed), a short GIF of the
     alert, and stills. Everything is written under ~/hg-data/demo/ (never into the repo).

Nothing here is a measurement: the clip and the seconds where things happen are known from the MEVA
evaluation (G638 2018-03-15 14:55: a bicycle taken at 197.5 s), but what fires in THIS run is whatever
the pipeline does live, and the run's own files (events, bot log, stats) are kept next to the video.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

from homeguard.config import REPO_ROOT, data_dir

MEVA = data_dir() / "datasets" / "meva"
CLIPS = {"meva_front": "2018-03-15.14-55-00.15-00-00.school.G638.r13.avi",   # bike taken at 197.5 s
         "meva_path": "2018-03-15.15-45-07.15-50-07.hospital.G436.r13.avi"}  # people on the driveway (digest)
SUMMARY_AFTER_S = 220   # the digest is sent this long after the cameras start
STOP_AFTER_S = 248      # the clips are 300 s long: stop well before they loop (a loop looks like a camera cut)
PORT = 8091             # dashboard port for the demo (8090 is left for a real run)
SIZE = (1600, 720)      # composed frame: dashboard 1180 wide + phone 420 wide
DASH_W, PHONE_W, FOOTER_H = 1180, 420, 34
CREDIT = ("Footage: MEVA dataset, Kitware Inc., CC BY 4.0, replayed as two RTSP cameras.  "
          "Bot in dry-run: the messages it would send, drawn by this demo.")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for folder in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/TTF", "/Library/Fonts"):
        if (Path(folder) / name).is_file():
            return ImageFont.truetype(str(Path(folder) / name), size)
    return ImageFont.load_default()


# ---------------------------------------------------------------- run


def wait_until_second(second: int) -> datetime:
    """Start on a known second of the minute, so the summary time (minutes only) lands exactly
    SUMMARY_AFTER_S after the start."""
    now = datetime.now()
    target = now.replace(second=second, microsecond=0)
    if target <= now + timedelta(seconds=2):
        target += timedelta(minutes=1)
    time.sleep((target - now).total_seconds())
    return target


def get_json(path: str):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=2) as r:
        return json.loads(r.read())


def phone_html(messages: list[dict]) -> str:
    """The bot's dry-run messages as a chat, newest at the bottom. Photos are embedded (data URIs)."""
    def thumb(path: str | None, from_video: bool = False) -> str:
        if not path or not Path(path).is_file():
            return ""
        if from_video:  # a frame from the middle of the clip
            cap = cv2.VideoCapture(path)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
            ok, frame = cap.read()
            seconds = n / (cap.get(cv2.CAP_PROP_FPS) or 10)
            cap.release()
            if not ok:
                return ""
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        else:
            img, seconds = Image.open(path).convert("RGB"), None
        img.thumbnail((360, 190))  # three messages (alert, clip, digest) fit on the phone panel
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=82)
        tag = f'<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}">'
        if from_video:
            tag = f'<div class="vid">{tag}<span>&#9654; clip {seconds:.0f} s</span></div>'
        return tag

    bubbles = []
    for m in messages[-6:]:
        text = html.escape(m["text"]).replace("\n", "<br>")
        buttons = "".join(f'<div class="btns">{"".join(f"<span>{html.escape(b)}</span>" for b in row)}</div>'
                          for row in (m.get("buttons") or []))
        media = thumb(m.get("photo")) + thumb(m.get("video"), from_video=True)
        bubbles.append(f'<div class="msg">{media}<div class="t">{text}</div>{buttons}'
                       f'<div class="time">{m["time"][11:16]}</div></div>')
    body = "".join(bubbles) or '<p class="empty">No messages yet.<br>Instant alerts arrive here;<br>' \
                                'low-priority events wait for the evening digest.</p>'
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
body {{ margin:0; background:#0e1621; font-family: DejaVu Sans, sans-serif; color:#e9eef3; height:100vh;
       display:flex; flex-direction:column; }}
header {{ background:#17212b; padding:14px 16px; font-weight:bold; font-size:16px; }}
header small {{ display:block; font-weight:normal; color:#8b9aa8; font-size:12px; margin-top:3px; }}
main {{ flex:1; display:flex; flex-direction:column; justify-content:flex-end; padding:10px; gap:10px; overflow:hidden; }}
.msg {{ background:#182533; border-radius:12px; padding:8px; font-size:13px; line-height:1.35; max-width:370px; }}
.msg img {{ width:100%; border-radius:8px; display:block; margin-bottom:6px; }}
.vid {{ position:relative; }} .vid span {{ position:absolute; left:8px; bottom:14px; background:#000a;
       padding:2px 8px; border-radius:10px; font-size:12px; }}
.btns {{ display:flex; gap:6px; margin-top:6px; }} .btns span {{ flex:1; text-align:center; background:#2b5278;
       border-radius:6px; padding:5px; font-size:12px; }}
.time {{ text-align:right; color:#8b9aa8; font-size:11px; }}
.empty {{ color:#8b9aa8; text-align:center; margin:auto; font-size:13px; line-height:1.6; }}
</style></head><body><header>HomeGuard bot<small>dry-run: what would reach the phone</small></header>
<main>{body}</main></body></html>"""


def capture(run: Path, t0: datetime, pipeline: subprocess.Popen) -> None:
    from playwright.sync_api import sync_playwright

    frames_dir = run / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    bot_log = run / "data" / "logs" / "bot_dry_run.jsonl"
    index, seen_high, timeline = [], set(), []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("HG_CHROME", "/usr/bin/google-chrome"),
                                     args=["--disable-gpu"])
        dash = browser.new_page(viewport={"width": DASH_W, "height": SIZE[1] - FOOTER_H})
        phone = browser.new_page(viewport={"width": PHONE_W, "height": SIZE[1] - FOOTER_H})
        while pipeline.poll() is None:  # dashboard up?
            try:
                get_json("/health")
                break
            except OSError:
                time.sleep(0.5)
        dash.goto(f"http://127.0.0.1:{PORT}/")
        phone.set_content(phone_html([]))
        phone_png, n_msgs, tab, tab_until = phone.screenshot(), 0, "live", None
        last_poll = 0.0
        while pipeline.poll() is None and (datetime.now() - t0).total_seconds() < STOP_AFTER_S + 1:
            tick = time.monotonic()
            # What happened? New instant alerts and new bot messages decide the tab.
            if tick - last_poll > 1.0:
                last_poll = tick
                try:
                    events = get_json("/api/events?limit=50")
                except OSError:
                    events = []
                for ev in events:
                    if ev.get("severity") == "high" and ev["id"] not in seen_high:
                        seen_high.add(ev["id"])
                        timeline.append({"t": (datetime.now() - t0).total_seconds(), "what": "high", "rule": ev.get("rule")})
                        tab, tab_until = "events", tick + 7
                        dash.evaluate("show('events')")
                msgs = [json.loads(x) for x in bot_log.read_text().splitlines()] if bot_log.is_file() else []
                if len(msgs) != n_msgs:
                    for m in msgs[n_msgs:]:
                        kind = "summary" if m["text"].startswith("HomeGuard summary") else "message"
                        timeline.append({"t": (datetime.now() - t0).total_seconds(), "what": kind})
                        if kind == "summary":
                            tab, tab_until = "counts", None
                            dash.evaluate("show('counts')")
                    n_msgs = len(msgs)
                    phone.set_content(phone_html(msgs))
                    phone_png = phone.screenshot()
                if tab == "events" and tab_until and tick > tab_until:
                    tab, tab_until = "live", None
                    dash.evaluate("show('live')")
                elif tab in ("events", "counts"):  # these tabs do not refresh themselves
                    dash.evaluate(f"show('{tab}')")
            shot = dash.screenshot(type="jpeg", quality=85)
            frame = compose_frame(Image.open(io.BytesIO(shot)), Image.open(io.BytesIO(phone_png)))
            t = (datetime.now() - t0).total_seconds()
            name = f"{len(index):05d}.jpg"
            frame.save(frames_dir / name, quality=88)
            index.append({"file": name, "t": round(t, 2), "tab": tab})
            time.sleep(max(0.0, 0.25 - (time.monotonic() - tick)))
        browser.close()
    (run / "frames.json").write_text(json.dumps(index))
    (run / "timeline.json").write_text(json.dumps(timeline, indent=1))


def compose_frame(dash: Image.Image, phone: Image.Image) -> Image.Image:
    out = Image.new("RGB", SIZE, (14, 22, 33))
    out.paste(dash.convert("RGB"), (0, 0))
    out.paste(phone.convert("RGB"), (DASH_W, 0))
    d = ImageDraw.Draw(out)
    d.line([(DASH_W, 0), (DASH_W, SIZE[1] - FOOTER_H)], fill=(60, 70, 80), width=2)
    d.rectangle([0, SIZE[1] - FOOTER_H, SIZE[0], SIZE[1]], fill=(0, 0, 0))
    d.text((12, SIZE[1] - FOOTER_H + 9), CREDIT, fill=(200, 200, 200), font=font(14))
    return out


def daytime_rules(run: Path, t0: datetime) -> Path:
    """The MEVA evaluation rules (configs/eval/meva_rules.yaml: the shipped rules on every camera), with ONE
    change: the night window is moved away from the demo's run time. The clips were filmed in daylight
    (14:55 and 15:45), but the rules read the wall clock; run at 23:00 they would treat every person on
    the driveway as a night intruder. The copy is kept in the run folder with the change written in it."""
    import yaml

    rules = yaml.safe_load((REPO_ROOT / "configs" / "eval" / "meva_rules.yaml").read_text())
    start, end = t0 + timedelta(hours=2), t0 + timedelta(hours=3)
    rules["night"] = {"start": f"{start:%H:%M}", "end": f"{end:%H:%M}"}
    out = run / "demo_rules.yaml"
    out.write_text(f"# configs/eval/meva_rules.yaml with the night window moved to {start:%H:%M}-{end:%H:%M} "
                   f"(the demo started {t0:%H:%M:%S}; the footage is daytime). Nothing else changed.\n"
                   + yaml.safe_dump(rules, sort_keys=False))
    return out


def run_demo(run: Path) -> None:
    data = run / "data"
    (data / "logs").mkdir(parents=True, exist_ok=True)
    weights = data / "weights"
    if not weights.exists():
        weights.symlink_to(data_dir() / "weights", target_is_directory=True)  # same models, separate database
    env = {**os.environ, "HG_DATA_DIR": str(data)}
    streams = [f"{cam}={MEVA / clip}" for cam, clip in CLIPS.items()]
    t0 = wait_until_second(20)
    summary_at = (t0 + timedelta(seconds=SUMMARY_AFTER_S)).strftime("%H:%M")
    cams = subprocess.Popen([sys.executable, str(REPO_ROOT / "scripts" / "fake_camera.py"), "--streams", *streams],
                            env=env, stdout=open(run / "fake_camera.log", "w"), stderr=subprocess.STDOUT)
    time.sleep(1.0)
    rules = daytime_rules(run, t0)
    cmd = [sys.executable, "-m", "homeguard.main", "--cameras", *CLIPS, "--profile", "accuracy_cuda",
           "--rules", str(rules),
           "--zones", str(REPO_ROOT / "configs" / "demo" / "meva_demo_zones.yaml"),
           "--bot-dry-run", "--dashboard-port", str(PORT), "--stats-json", str(run / "stats.json"),
           "--set", f"daily_summary_at={summary_at!r}"]
    (run / "run.json").write_text(json.dumps({"started": t0.isoformat(), "summary_at": summary_at, "clips": CLIPS,
                                              "command": " ".join(cmd), "stop_after_s": STOP_AFTER_S}, indent=1))
    pipeline = subprocess.Popen(cmd, env=env, cwd=REPO_ROOT, stdout=open(run / "pipeline.log", "w"),
                                stderr=subprocess.STDOUT)
    try:
        capture(run, t0, pipeline)
    finally:
        if pipeline.poll() is None:
            pipeline.send_signal(signal.SIGINT)  # clean stop: clips finished, writer flushed, stats written
            try:
                pipeline.wait(60)
            except subprocess.TimeoutExpired:
                pipeline.kill()
        cams.send_signal(signal.SIGINT)
        try:
            cams.wait(15)
        except subprocess.TimeoutExpired:
            cams.kill()


# ---------------------------------------------------------------- compose


def speed_at(t: float, slow: list[tuple[float, float]], fast: float) -> float:
    return 1.0 if any(a <= t <= b for a, b in slow) else fast


def badge(img: Image.Image, text: str) -> Image.Image:
    img = img.copy()
    d = ImageDraw.Draw(img)
    f = font(20, bold=True)
    w = d.textlength(text, font=f)
    x, y = DASH_W - w - 28, SIZE[1] - FOOTER_H - 44
    d.rounded_rectangle([x - 10, y - 6, x + w + 10, y + 30], radius=8, fill=(0, 0, 0))
    d.text((x, y), text, fill=(255, 255, 255), font=f)
    return img


def encode(frames: list[Path], out: Path, fps: int, width: int, gif: bool = False) -> None:
    """Frames -> MP4 (H.264) or GIF (one palette for the whole clip) with the ffmpeg that imageio ships."""
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p}'\nduration {1 / fps:.4f}\n" for p in frames) + f"file '{frames[-1]}'\n")
    scale = f"scale={width}:-2:flags=lanczos"
    if gif:
        vf = f"fps={fps},{scale},split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
        args = ["-vf", vf, "-loop", "0"]
    else:
        args = ["-vf", f"fps={fps},{scale}", "-c:v", "libx264", "-preset", "slow", "-crf", "22",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    subprocess.run([ff, "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), *args, str(out)],
                   check=True)
    lst.unlink()


def compose(run: Path, fast: float = 8.0, fps: int = 10) -> dict:
    index = json.loads((run / "frames.json").read_text())
    timeline = json.loads((run / "timeline.json").read_text())
    frames_dir = run / "frames"
    highs = [e["t"] for e in timeline if e["what"] == "high"]
    summaries = [e["t"] for e in timeline if e["what"] == "summary"]
    slow = [(t - 10, t + 14) for t in highs] + [(t - 3, t + 9) for t in summaries]
    # Output timeline: walk through the capture at 1x or `fast`x; for each output frame take the nearest capture.
    times = [f["t"] for f in index]
    out_dir = run / "composed"
    out_dir.mkdir(exist_ok=True)
    picked, t, i = [], times[0], 0
    while t <= times[-1]:
        while i + 1 < len(times) and abs(times[i + 1] - t) <= abs(times[i] - t):
            i += 1
        s = speed_at(t, slow, fast)
        picked.append((index[i]["file"], "real time" if s == 1 else f"{fast:g}x faster"))
        t += s / fps
    paths = []
    for k, (name, label) in enumerate(picked):
        p = out_dir / f"{k:05d}.jpg"
        badge(Image.open(frames_dir / name), label).save(p, quality=90)
        paths.append(p)
    final = data_dir() / "demo"
    mp4 = final / "homeguard_demo.mp4"
    encode(paths, mp4, fps, 1600)
    stills = write_stills(run, index, highs, summaries, final / "stills")
    # The GIF: the alert at real speed (from 6 s before to 12 s after), smaller, for the README.
    gif_paths = []
    if highs:
        a, b = highs[0] - 6, highs[0] + 12
        gif_paths = [frames_dir / f["file"] for f in index if a <= f["t"] <= b]
        gif = final / "homeguard_alert.gif"
        encode(gif_paths, gif, 4, 960, gif=True)
    return {"mp4": str(mp4), "mp4_mb": round(mp4.stat().st_size / 1e6, 2), "mp4_seconds": round(len(paths) / fps, 1),
            "gif_frames": len(gif_paths), "highs": highs, "summaries": summaries, "stills": stills}


def write_stills(run: Path, index: list[dict], highs: list[float], summaries: list[float], out: Path) -> list[str]:
    """Stills for the README, from the captured frames: live view (mid-run and just before the alert), the
    alert (Events tab + phone), the digest (Counts tab + phone)."""
    out.mkdir(parents=True, exist_ok=True)
    wanted = {"1_live_tracks_and_counting": 120.0}
    if highs:
        wanted["2_live_before_the_alert"] = highs[0] - 3
        wanted["3_alert_events_and_phone"] = highs[0] + 6
    written = []
    picks = {name: min(index, key=lambda x: abs(x["t"] - t)) for name, t in wanted.items()}
    if summaries:
        # The first Counts-tab frame after the digest: its table then shows the same totals as the message. A few
        # seconds later the live counts may already be higher (in the 2026-12-19 run a bicycle crossed 3 s after
        # the digest), and a still where the table and the message disagree reads as a counting bug.
        after = [x for x in index if x["t"] >= summaries[0] and x["tab"] == "counts"]
        if after:
            picks["4_daily_digest_and_counts"] = after[0]
    for name, f in picks.items():
        target = out / f"{name}.png"
        Image.open(run / "frames" / f["file"]).save(target, optimize=True)
        written.append(f"{target} (t = {f['t']:.1f} s, {f['tab']} tab)")
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compose", type=Path, help="only compose again from this run folder")
    args = parser.parse_args()
    missing = [c for c in CLIPS.values() if not (MEVA / c).is_file()]
    if missing and not args.compose:
        raise SystemExit(f"MEVA clips missing in {MEVA}: {missing}")
    run = args.compose or data_dir() / "demo" / f"run_{datetime.now():%Y%m%d_%H%M%S}"
    if not args.compose:
        run.mkdir(parents=True)
        run_demo(run)
    result = compose(run)
    (run / "compose.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
