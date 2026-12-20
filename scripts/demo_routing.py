"""Demo clip: severity routing. The SAME five minutes of public footage produce a HIGH phone alert, a
REVIEW item and LOW digest entries, recorded from the real pipeline with the three routes side by side.

    uv run --no-sync --with playwright python scripts/demo_routing.py                   # run, capture, compose
    uv run --no-sync --with playwright python scripts/demo_routing.py --compose RUN_DIR   # compose again only

Same machinery as scripts/demo_capture.py (fake RTSP cameras, `homeguard run` with its own data folder, bot
in dry-run, headless Chrome on the dashboard), with two MEVA cameras filmed at the same school at the same
time (2018-03-15 14:55; Kitware, CC BY 4.0):
  - meva_ptz = G339, a pan-tilt camera: it really turns at ~25 s -> "camera moved", HIGH -> the phone at once;
    people on its driveway by day -> LOW -> held for the evening digest.
  - meva_front = G638, the school door: a parked bicycle is ridden away at ~197 s -> bike_moved, which the
    SHIPPED rules mark experimental -> REVIEW -> the dashboard's review list only; loitering at the door -> LOW.
Rules: configs/eval/meva_rules.yaml (the shipped rules on every camera) with the `experimental:` flags copied
from configs/rules.yaml, so the routes are the shipped ones, and the night window moved off the run time
(the footage is daytime). The digest is sent at a set time near the end so it shows in the clip.

What fires is whatever the pipeline does live; the board at the top only reads the dashboard's own event
list (/api/events) and the bot's dry-run log. Nothing here is a measurement.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_capture as dc  # noqa: E402  (shared helpers: fonts, phone panel, encoder)

from homeguard.config import REPO_ROOT, data_dir  # noqa: E402

CLIPS = {"meva_ptz": "2018-03-15.14-55-00.15-00-00.school.G339.r13.avi",    # camera turns at ~25 s
         "meva_front": "2018-03-15.14-55-00.15-00-00.school.G638.r13.avi"}  # bicycle ridden away at ~197 s
SUMMARY_AFTER_S, STOP_AFTER_S, PORT = 222, 246, 8092
HOLD_S = 9  # seconds the last frame (the digest) stays on screen at the end
SIZE = (1920, 1080)
BOARD_H, FOOTER_H = 150, 40
MID_H = SIZE[1] - BOARD_H - FOOTER_H
DASH_W, PHONE_W = 1380, 540
CREDIT = ("Footage: MEVA dataset, Kitware Inc., CC BY 4.0 (school site, 2018-03-15 14:55, cameras G339 and G638), "
          "replayed as RTSP cameras.  Bot in dry-run: the messages it would send, drawn by this demo.")
ROUTES = {  # severity -> (title, where it goes, colour)
    "high": ("HIGH", "instant alert to the phone", (214, 69, 65)),
    "review": ("REVIEW", "dashboard review list only, no phone alert", (222, 150, 40)),
    "low": ("LOW", "held for the evening digest", (70, 140, 210)),
}
dc.PORT = PORT  # dc.get_json reads it


def routing_rules(run: Path, t0: datetime) -> Path:
    """The evaluation rules with the shipped routing flags and the night window moved off the run time."""
    rules = yaml.safe_load((REPO_ROOT / "configs" / "eval" / "meva_rules.yaml").read_text())
    shipped = yaml.safe_load((REPO_ROOT / "configs" / "rules.yaml").read_text())
    experimental = {r["id"] for r in shipped["rules"] if r.get("experimental")}
    for r in rules["rules"]:
        if r["id"] in experimental:
            r["experimental"] = True
    start, end = t0 + timedelta(hours=2), t0 + timedelta(hours=3)
    rules["night"] = {"start": f"{start:%H:%M}", "end": f"{end:%H:%M}"}
    out = run / "demo_rules.yaml"
    out.write_text(f"# configs/eval/meva_rules.yaml with experimental: true on {sorted(experimental)} (as in "
                   f"configs/rules.yaml) and the night window moved to {start:%H:%M}-{end:%H:%M} (demo started "
                   f"{t0:%H:%M:%S}; the footage is daytime). Nothing else changed.\n" + yaml.safe_dump(rules, sort_keys=False))
    return out


def board(state: dict, now: float) -> Image.Image:
    """The three routes side by side: how many events took each route so far, and the latest one."""
    img = Image.new("RGB", (SIZE[0], BOARD_H), (16, 20, 26))
    d = ImageDraw.Draw(img)
    w = SIZE[0] // 3
    for k, (sev, (title, where, colour)) in enumerate(ROUTES.items()):
        x0 = k * w
        lit = now < state["flash"].get(sev, 0)
        d.rectangle([x0 + 8, 8, x0 + w - 8, BOARD_H - 8], fill=colour if lit else (30, 36, 44),
                    outline=colour, width=3)
        ink = (255, 255, 255)
        d.text((x0 + 26, 18), title, fill=ink, font=dc.font(34, bold=True))
        d.text((x0 + 26 + d.textlength(title, font=dc.font(34, bold=True)) + 16, 30), where, fill=ink, font=dc.font(18))
        d.text((x0 + w - 26 - d.textlength(str(state["n"][sev]), font=dc.font(44, bold=True)), 16),
               str(state["n"][sev]), fill=ink, font=dc.font(44, bold=True))
        last = state["last"].get(sev)
        d.text((x0 + 26, 82), last or "nothing yet", fill=ink if last else (150, 160, 170), font=dc.font(19))
    return img


def compose_frame(dash: Image.Image, phone: Image.Image, top: Image.Image) -> Image.Image:
    out = Image.new("RGB", SIZE, (14, 22, 33))
    out.paste(top, (0, 0))
    out.paste(dash.convert("RGB"), (0, BOARD_H))
    out.paste(phone.convert("RGB"), (DASH_W, BOARD_H))
    d = ImageDraw.Draw(out)
    d.line([(DASH_W, BOARD_H), (DASH_W, SIZE[1] - FOOTER_H)], fill=(60, 70, 80), width=2)
    d.rectangle([0, SIZE[1] - FOOTER_H, SIZE[0], SIZE[1]], fill=(0, 0, 0))
    d.text((14, SIZE[1] - FOOTER_H + 10), CREDIT, fill=(205, 205, 205), font=dc.font(17))
    return out


def capture(run: Path, t0: datetime, pipeline: subprocess.Popen) -> None:
    from playwright.sync_api import sync_playwright

    frames_dir = run / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    bot_log = run / "data" / "logs" / "bot_dry_run.jsonl"
    index, timeline, seen = [], [], set()
    state = {"n": {s: 0 for s in ROUTES}, "last": {}, "flash": {}}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("HG_CHROME", "/usr/bin/google-chrome"),
                                     args=["--disable-gpu"])
        dash = browser.new_page(viewport={"width": DASH_W, "height": MID_H})
        phone = browser.new_page(viewport={"width": PHONE_W, "height": MID_H})
        while pipeline.poll() is None:
            try:
                dc.get_json("/health")
                break
            except OSError:
                time.sleep(0.5)
        dash.goto(f"http://127.0.0.1:{PORT}/")
        phone.set_content(dc.phone_html([]))
        phone_png, n_msgs, tab, tab_until, last_poll = phone.screenshot(), 0, "live", None, 0.0
        while pipeline.poll() is None and (datetime.now() - t0).total_seconds() < STOP_AFTER_S + 1:
            tick = time.monotonic()
            t_now = (datetime.now() - t0).total_seconds()
            if tick - last_poll > 1.0:
                last_poll = tick
                try:
                    events = dc.get_json("/api/events?limit=200")
                except OSError:
                    events = []
                for ev in reversed(events):  # oldest first
                    sev = ev.get("severity")
                    if ev["id"] in seen or ev.get("edge") != "fired" or sev not in ROUTES:
                        continue
                    seen.add(ev["id"])
                    state["n"][sev] += 1
                    state["last"][sev] = f"latest: {ev['rule']} on {ev['camera']} at {ev['time'][11:19]}"
                    state["flash"][sev] = tick + 4
                    first_of_kind = state["n"][sev] == 1
                    timeline.append({"t": t_now, "what": sev, "rule": ev["rule"], "camera": ev["camera"],
                                     "first": first_of_kind})
                    if sev == "high" or (sev == "review" and first_of_kind) or (sev == "low" and first_of_kind):
                        tab = {"high": "events", "review": "review", "low": "events"}[sev]
                        tab_until = tick + (8 if sev != "low" else 6)
                        dash.evaluate(f"show('{tab}')")
                msgs = [json.loads(x) for x in bot_log.read_text().splitlines()] if bot_log.is_file() else []
                if len(msgs) != n_msgs:
                    for m in msgs[n_msgs:]:
                        kind = "summary" if m["text"].startswith("HomeGuard summary") else "message"
                        timeline.append({"t": t_now, "what": kind})
                        if kind == "summary":
                            tab, tab_until = "events", None
                            dash.evaluate("show('events')")
                    n_msgs = len(msgs)
                    phone.set_content(dc.phone_html(msgs))
                    phone_png = phone.screenshot()
                if tab_until and tick > tab_until:
                    tab, tab_until = "live", None
                    dash.evaluate("show('live')")
                elif tab in ("events", "review"):  # these tabs do not refresh themselves
                    dash.evaluate(f"show('{tab}')")
            shot = dash.screenshot(type="jpeg", quality=85)
            frame = compose_frame(Image.open(io.BytesIO(shot)), Image.open(io.BytesIO(phone_png)), board(state, tick))
            name = f"{len(index):05d}.jpg"
            frame.save(frames_dir / name, quality=88)
            index.append({"file": name, "t": round((datetime.now() - t0).total_seconds(), 2), "tab": tab})
            time.sleep(max(0.0, 0.25 - (time.monotonic() - tick)))
        browser.close()
    (run / "frames.json").write_text(json.dumps(index))
    (run / "timeline.json").write_text(json.dumps(timeline, indent=1))
    (run / "routes.json").write_text(json.dumps(state["n"], indent=1))


def run_demo(run: Path) -> None:
    data = run / "data"
    (data / "logs").mkdir(parents=True, exist_ok=True)
    weights = data / "weights"
    if not weights.exists():
        weights.symlink_to(data_dir() / "weights", target_is_directory=True)
    env = {**os.environ, "HG_DATA_DIR": str(data)}
    t0 = dc.wait_until_second(20)
    summary_at = (t0 + timedelta(seconds=SUMMARY_AFTER_S)).strftime("%H:%M")
    cams = subprocess.Popen([sys.executable, str(REPO_ROOT / "scripts" / "fake_camera.py"), "--streams",
                             *[f"{c}={dc.MEVA / clip}" for c, clip in CLIPS.items()]],
                            env=env, stdout=open(run / "fake_camera.log", "w"), stderr=subprocess.STDOUT)
    time.sleep(1.0)
    rules = routing_rules(run, t0)
    cmd = [sys.executable, "-m", "homeguard.main", "--cameras", *CLIPS, "--profile", "accuracy_cuda",
           "--rules", str(rules), "--zones", str(REPO_ROOT / "configs" / "demo" / "meva_routing_zones.yaml"),
           "--bot-dry-run", "--dashboard-port", str(PORT), "--stats-json", str(run / "stats.json"),
           "--set", f"daily_summary_at={summary_at!r}"]
    (run / "run.json").write_text(json.dumps({"started": t0.isoformat(), "summary_at": summary_at, "clips": CLIPS,
                                              "command": " ".join(cmd), "stop_after_s": STOP_AFTER_S}, indent=1))
    pipeline = subprocess.Popen(cmd, env=env, cwd=REPO_ROOT, stdout=open(run / "pipeline.log", "w"),
                                stderr=subprocess.STDOUT)
    try:
        capture(run, t0, pipeline)
    finally:
        for proc, wait in ((pipeline, 60), (cams, 15)):
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(wait)
                except subprocess.TimeoutExpired:
                    proc.kill()


def speed_badge(img: Image.Image, text: str) -> Image.Image:
    img = img.copy()
    d = ImageDraw.Draw(img)
    f = dc.font(24, bold=True)
    w = d.textlength(text, font=f)
    x, y = DASH_W - w - 30, SIZE[1] - FOOTER_H - 52
    d.rounded_rectangle([x - 12, y - 8, x + w + 12, y + 34], radius=9, fill=(0, 0, 0))
    d.text((x, y), text, fill=(255, 255, 255), font=f)
    return img


def compose(run: Path, fast: float = 8.0, fps: int = 10) -> dict:
    index = json.loads((run / "frames.json").read_text())
    timeline = json.loads((run / "timeline.json").read_text())
    firsts = {e["what"]: e["t"] for e in reversed(timeline) if e["what"] in ROUTES and e.get("first")}
    highs = [e["t"] for e in timeline if e["what"] == "high"]
    summaries = [e["t"] for e in timeline if e["what"] == "summary"]
    slow = [(t - 8, t + 12) for t in highs] + [(t - 3, t + 6) for s, t in firsts.items() if s == "low"]
    slow += [(t - 6, t + 12) for s, t in firsts.items() if s == "review"] + [(t - 2, t + 13) for t in summaries[:1]]
    times = [f["t"] for f in index]
    out_dir = run / "composed"
    out_dir.mkdir(exist_ok=True)
    # End on the digest: stop just before the next event after it (else the board's counts run past the numbers
    # the digest message shows), then hold that frame, labelled as paused.
    end = times[-1]
    if summaries:
        later = [e["t"] for e in timeline if e["what"] in ROUTES and e["t"] > summaries[0]]
        end = min([summaries[0] + 13] + [x - 0.05 for x in later])
    picked, t, i = [], times[0], 0
    while t <= end:
        while i + 1 < len(times) and times[i + 1] <= end and abs(times[i + 1] - t) <= abs(times[i] - t):
            i += 1
        s = dc.speed_at(t, slow, fast)
        picked.append((index[i]["file"], "real time" if s == 1 else f"{fast:g}x faster"))
        t += s / fps
    if summaries:
        picked += [(picked[-1][0], "paused on the digest")] * (HOLD_S * fps)
    paths = []
    for k, (name, label) in enumerate(picked):
        p = out_dir / f"{k:05d}.jpg"
        speed_badge(Image.open(run / "frames" / name), label).save(p, quality=90)
        paths.append(p)
    mp4 = data_dir() / "demo" / "homeguard_routing.mp4"
    dc.encode(paths, mp4, fps, SIZE[0])
    return {"mp4": str(mp4), "mp4_mb": round(mp4.stat().st_size / 1e6, 2), "mp4_seconds": round(len(paths) / fps, 1),
            "firsts": firsts, "highs": highs, "summaries": summaries,
            "routes": json.loads((run / "routes.json").read_text()) if (run / "routes.json").is_file() else None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compose", type=Path, help="only compose again from this run folder")
    args = parser.parse_args()
    missing = [c for c in CLIPS.values() if not (dc.MEVA / c).is_file()]
    if missing and not args.compose:
        raise SystemExit(f"MEVA clips missing in {dc.MEVA}: {missing}")
    run = args.compose or data_dir() / "demo" / f"routing_{datetime.now():%Y%m%d_%H%M%S}"
    if not args.compose:
        run.mkdir(parents=True)
        run_demo(run)
    result = compose(run)
    (run / "compose.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
