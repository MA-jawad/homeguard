"""Demo clip: drawing a zone and a counting line in the dashboard, and the rules using them at once.

    uv run --no-sync --with playwright python scripts/demo_zones.py                   # run, capture, compose
    uv run --no-sync --with playwright python scripts/demo_zones.py --compose RUN_DIR   # compose again only

The real pipeline watches one public MEVA camera (G638, a school front door, 2018-03-15 14:55; Kitware,
CC BY 4.0) replayed as RTSP, starting with NOTHING drawn for it. A headless Chrome then uses the dashboard
the way a person would: Zones tab -> "New zone", name, four clicks on the picture, "Finish shape" -> "New
line", name, the classes it counts, two clicks -> "Save". The page writes the zones file and the running
pipeline reloads it (no restart); the Live tab then draws the zone and the line with its IN / OUT totals,
and the Events tab lists the zone events. The pointer drawn on the video marks where the script clicked
(a headless browser has no visible cursor). Rules: as scripts/demo_routing.py (the evaluation rules with
the shipped experimental flags, night window moved off the run time). Nothing here is a measurement.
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
from datetime import datetime
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_capture as dc  # noqa: E402
import demo_routing as dr  # noqa: E402

from homeguard.config import REPO_ROOT, data_dir  # noqa: E402

CAMERA, CLIP = "meva_front", "2018-03-15.14-55-00.15-00-00.school.G638.r13.avi"
PORT = 8093
SIZE, PANEL_W, FOOTER_H = (1920, 1080), 400, 40
DASH = (SIZE[0] - PANEL_W, SIZE[1] - FOOTER_H)
CREDIT = ("Footage: MEVA dataset, Kitware Inc., CC BY 4.0 (school site, 2018-03-15 14:55, camera G638), replayed as "
          "an RTSP camera.  Pointer drawn by this demo where the script clicked.")
# Normalised points on the camera picture (chosen from one frame of the clip before the run).
ZONE = [(0.18, 0.44), (0.80, 0.44), (0.86, 0.80), (0.22, 0.80)]
LINE = [(0.20, 0.62), (0.80, 0.62)]
STEPS = ["The camera runs with nothing drawn: people are tracked, but no zone or line exists, so no rule fires",
         "Zones tab: \"New zone\", name it driveway, click its four corners on the picture, \"Finish shape\"",
         "\"New line\", name it door, count person and bicycle, click its two ends",
         "\"Save\": the page writes zones.yaml and the running pipeline reloads it (no restart)",
         "Live: the new zone and line are drawn on the camera, and crossings are counted IN / OUT",
         "Events: \"person in driveway\" events from the new zone (LOW: they wait for the evening digest)"]
STOP_AFTER_S = 118
dc.PORT = PORT


def start_zones(run: Path) -> Path:
    """The zones file the pipeline and the page share: nothing drawn for the camera yet."""
    z = run / "zones.yaml"
    z.write_text("# Zones for the zone-drawing demo: empty at the start; the dashboard writes here.\n"
                 + yaml.safe_dump({"cameras": {CAMERA: {"zones": {}, "lines": {}}}}, sort_keys=False))
    return z


def panel(step: int) -> Image.Image:
    img = Image.new("RGB", (PANEL_W, SIZE[1] - FOOTER_H), (18, 24, 32))
    d = ImageDraw.Draw(img)
    d.text((24, 26), "Setting up a camera", fill=(255, 255, 255), font=dc.font(28, bold=True))
    y = 92
    for k, text in enumerate(STEPS):
        on = k == step
        f = dc.font(19, bold=on)
        words, lines, cur = text.split(), [], ""
        for w in words:  # wrap to the panel width
            if d.textlength((cur + " " + w).strip(), font=f) > PANEL_W - 86:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        lines.append(cur)
        h = 28 * len(lines) + 22
        if on:
            d.rounded_rectangle([12, y - 10, PANEL_W - 12, y + h - 10], radius=10, fill=(38, 74, 120))
        d.text((26, y), f"{k + 1}", fill=(255, 210, 90) if on else (120, 130, 140), font=dc.font(22, bold=True))
        for i, ln in enumerate(lines):
            d.text((58, y + 28 * i), ln, fill=(255, 255, 255) if on else (150, 160, 170), font=f)
        y += h + 12
    return img


def compose_frame(dash: Image.Image, step: int, pointer: tuple[float, float] | None, toast: str | None) -> Image.Image:
    out = Image.new("RGB", SIZE, (14, 22, 33))
    out.paste(panel(step), (0, 0))
    out.paste(dash.convert("RGB"), (PANEL_W, 0))
    d = ImageDraw.Draw(out)
    if pointer:  # where the script clicked: a ring and an arrow
        x, y = PANEL_W + pointer[0], pointer[1]
        d.ellipse([x - 16, y - 16, x + 16, y + 16], outline=(255, 210, 0), width=4)
        d.polygon([(x, y), (x + 4, y + 26), (x + 10, y + 19), (x + 19, y + 31), (x + 23, y + 28), (x + 14, y + 16),
                   (x + 24, y + 13)], fill=(255, 255, 255), outline=(0, 0, 0))
    if toast:  # the page's own message after saving (a browser alert, shown here because headless hides it)
        f = dc.font(22, bold=True)
        w = d.textlength(toast, font=f)
        x0 = PANEL_W + (DASH[0] - w) / 2
        d.rounded_rectangle([x0 - 20, 70, x0 + w + 20, 118], radius=10, fill=(30, 120, 60))
        d.text((x0, 80), toast, fill=(255, 255, 255), font=f)
    d.rectangle([0, SIZE[1] - FOOTER_H, SIZE[0], SIZE[1]], fill=(0, 0, 0))
    d.text((14, SIZE[1] - FOOTER_H + 10), CREDIT, fill=(205, 205, 205), font=dc.font(17))
    return out


def capture(run: Path, t0: datetime, pipeline: subprocess.Popen) -> None:
    from playwright.sync_api import sync_playwright

    frames_dir = run / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    index, timeline = [], []
    ui = {"step": 0, "pointer": None, "pointer_until": 0.0, "toast": None, "toast_until": 0.0}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("HG_CHROME", "/usr/bin/google-chrome"),
                                     args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": DASH[0], "height": DASH[1]})

        def on_dialog(dlg) -> None:
            ui["toast"], ui["toast_until"] = dlg.message, time.monotonic() + 5
            timeline.append({"t": (datetime.now() - t0).total_seconds(), "what": "dialog", "text": dlg.message})
            dlg.accept()

        page.on("dialog", on_dialog)

        def note(what: str) -> None:
            timeline.append({"t": (datetime.now() - t0).total_seconds(), "what": what})

        while pipeline.poll() is None:
            try:
                dc.get_json("/health")
                break
            except OSError:
                time.sleep(0.5)
        page.goto(f"http://127.0.0.1:{PORT}/")
        base = (datetime.now() - t0).total_seconds() - 5.0  # the plan below counts from 5 s before the page is up
        note("page_loaded")

        def click(selector: str) -> None:
            box = page.locator(selector).bounding_box()
            x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            ui["pointer"], ui["pointer_until"] = (x, y), time.monotonic() + 1.6
            page.mouse.click(x, y)

        def click_picture(p: tuple[float, float]) -> None:
            box = page.locator("#zoneCanvas").bounding_box()
            x, y = box["x"] + p[0] * box["width"], box["y"] + p[1] * box["height"]
            ui["pointer"], ui["pointer_until"] = (x, y), time.monotonic() + 1.6
            page.mouse.click(x, y)

        plan = [  # (seconds after start, step shown, action)
            (9.0, 1, lambda: (page.evaluate("show('zones')"), note("zones_tab"))),
            (12.0, 1, lambda: click("#newZone")),
            (13.5, 1, lambda: page.fill("#shapeName", "driveway")),
            *[(15.0 + 1.2 * k, 1, (lambda p=p: click_picture(p))) for k, p in enumerate(ZONE)],
            (20.5, 1, lambda: click("#finishShape")),
            (23.0, 2, lambda: click("#newLine")),
            (24.5, 2, lambda: page.fill("#shapeName", "door")),
            (25.5, 2, lambda: page.fill("#countClasses", "person,bicycle")),
            (27.0, 2, lambda: click_picture(LINE[0])),
            (28.5, 2, lambda: click_picture(LINE[1])),
            (31.0, 3, lambda: (click("#saveZones"), note("saved"))),
            (36.0, 4, lambda: (page.evaluate("show('live')"), note("live"))),
            (96.0, 5, lambda: (page.evaluate("show('events')"), note("events"))),
        ]
        k = 0
        while pipeline.poll() is None and (datetime.now() - t0).total_seconds() - base < STOP_AFTER_S:
            tick = time.monotonic()
            t = (datetime.now() - t0).total_seconds() - base
            while k < len(plan) and t >= plan[k][0]:
                ui["step"] = plan[k][1]
                plan[k][2]()
                k += 1
            if ui["step"] == 5 and int(t * 4) % 4 == 0:
                page.evaluate("show('events')")  # the Events tab does not refresh itself
            shot = page.screenshot(type="jpeg", quality=85)
            now = time.monotonic()
            frame = compose_frame(Image.open(io.BytesIO(shot)), ui["step"],
                                  ui["pointer"] if now < ui["pointer_until"] else None,
                                  ui["toast"] if now < ui["toast_until"] else None)
            name = f"{len(index):05d}.jpg"
            frame.save(frames_dir / name, quality=88)
            index.append({"file": name, "t": round((datetime.now() - t0).total_seconds(), 2), "step": ui["step"]})
            time.sleep(max(0.0, 0.25 - (time.monotonic() - tick)))
        browser.close()
    (run / "frames.json").write_text(json.dumps(index))
    (run / "timeline.json").write_text(json.dumps(timeline, indent=1))


def run_demo(run: Path) -> None:
    data = run / "data"
    (data / "logs").mkdir(parents=True, exist_ok=True)
    weights = data / "weights"
    if not weights.exists():
        weights.symlink_to(data_dir() / "weights", target_is_directory=True)
    env = {**os.environ, "HG_DATA_DIR": str(data)}
    zones = start_zones(run)
    t0 = dc.wait_until_second(20)
    cams = subprocess.Popen([sys.executable, str(REPO_ROOT / "scripts" / "fake_camera.py"), "--streams",
                             f"{CAMERA}={dc.MEVA / CLIP}"],
                            env=env, stdout=open(run / "fake_camera.log", "w"), stderr=subprocess.STDOUT)
    time.sleep(1.0)
    rules = dr.routing_rules(run, t0)
    cmd = [sys.executable, "-m", "homeguard.main", "--cameras", CAMERA, "--profile", "accuracy_cuda",
           "--rules", str(rules), "--zones", str(zones), "--bot-dry-run", "--dashboard-port", str(PORT),
           "--stats-json", str(run / "stats.json")]
    (run / "run.json").write_text(json.dumps({"started": t0.isoformat(), "clip": CLIP, "command": " ".join(cmd),
                                              "stop_after_s": STOP_AFTER_S}, indent=1))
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


def compose(run: Path, fast: float = 8.0, fps: int = 10) -> dict:
    index = json.loads((run / "frames.json").read_text())
    timeline = json.loads((run / "timeline.json").read_text())
    saved = next((e["t"] for e in timeline if e["what"] == "saved"), 31.0)
    events_at = next((e["t"] for e in timeline if e["what"] == "events"), None)
    times = [f["t"] for f in index]
    slow = [(times[0], saved + 9)] + ([(events_at, events_at + 9)] if events_at else [])
    out_dir = run / "composed"
    out_dir.mkdir(exist_ok=True)
    picked, t, i = [], times[0], 0
    while t <= times[-1]:
        while i + 1 < len(times) and abs(times[i + 1] - t) <= abs(times[i] - t):
            i += 1
        s = dc.speed_at(t, slow, fast)
        picked.append((index[i]["file"], "real time" if s == 1 else f"{fast:g}x faster"))
        t += s / fps
    paths = []
    for k, (name, label) in enumerate(picked):
        p = out_dir / f"{k:05d}.jpg"
        img = Image.open(run / "frames" / name)
        d = ImageDraw.Draw(img)
        f = dc.font(24, bold=True)
        w = d.textlength(label, font=f)
        x, y = SIZE[0] - w - 30, SIZE[1] - FOOTER_H - 52
        d.rounded_rectangle([x - 12, y - 8, x + w + 12, y + 34], radius=9, fill=(0, 0, 0))
        d.text((x, y), label, fill=(255, 255, 255), font=f)
        img.save(p, quality=90)
        paths.append(p)
    mp4 = data_dir() / "demo" / "homeguard_zones.mp4"
    dc.encode(paths, mp4, fps, SIZE[0])
    return {"mp4": str(mp4), "mp4_mb": round(mp4.stat().st_size / 1e6, 2), "mp4_seconds": round(len(paths) / fps, 1),
            "saved_at": saved, "events_tab_at": events_at}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compose", type=Path, help="only compose again from this run folder")
    args = parser.parse_args()
    if not args.compose and not (dc.MEVA / CLIP).is_file():
        raise SystemExit(f"MEVA clip missing: {dc.MEVA / CLIP}")
    run = args.compose or data_dir() / "demo" / f"zones_{datetime.now():%Y%m%d_%H%M%S}"
    if not args.compose:
        run.mkdir(parents=True)
        run_demo(run)
    result = compose(run)
    (run / "compose.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
