"""Terminal recording of `homeguard selftest --recall` as a small GIF for the README.

    uv run --no-sync python scripts/demo_selftest_gif.py [--out docs/images/demo/selftest_recall.gif]

It runs the real command in a pseudo-terminal (so it prints line by line, as in a terminal), notes when each
line appears, and draws those lines appearing at the same moments. Nothing is typed or edited by hand: the
text and its timing are the run's own (saved as ~/hg-data/demo/selftest_recall.json). The selftest
plays synthetic stick-figure scenarios through the rules only, so no camera footage is involved.
"""

from __future__ import annotations

import argparse
import json
import os
import pty
import re
import select
import subprocess
import textwrap
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from homeguard.config import REPO_ROOT, data_dir

COMMAND = ["uv", "run", "--no-sync", "homeguard", "selftest", "--recall"]
SHOWN = "$ " + " ".join(COMMAND)  # exactly what ran
COLS, FONT_PX, PAD = 118, 13, 14
BG, FG, DIM = (24, 26, 33), (214, 218, 224), (130, 138, 150)
COLOURS = {"PASS": (98, 200, 120), "FAIL": (235, 90, 90), "known limit": (226, 190, 90), "RESULT": (98, 200, 120)}
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def mono(size: int) -> ImageFont.FreeTypeFont:
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
                 "/Library/Fonts/Menlo.ttc"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def record() -> tuple[list[tuple[float, str]], int]:
    """Run the command in a pty; return (seconds since start, line) for every line, and the exit code."""
    master, slave = pty.openpty()
    t0 = time.monotonic()
    proc = subprocess.Popen(COMMAND, cwd=REPO_ROOT, stdout=slave, stderr=slave, stdin=subprocess.DEVNULL,
                            env={**os.environ, "COLUMNS": str(COLS)})
    os.close(slave)
    lines, buf = [], b""
    while True:
        ready, _, _ = select.select([master], [], [], 0.1)
        if ready:
            try:
                chunk = os.read(master, 4096)
            except OSError:  # the child closed the terminal
                chunk = b""
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                lines.append((time.monotonic() - t0, ANSI.sub("", raw.decode(errors="replace")).rstrip("\r")))
        elif proc.poll() is not None:
            break
    if buf.strip():
        lines.append((time.monotonic() - t0, ANSI.sub("", buf.decode(errors="replace"))))
    os.close(master)
    return lines, proc.wait()


def wrap(line: str) -> list[str]:
    """Wrap at word boundaries, like a terminal with a soft-wrapping viewer; empty lines stay."""
    return textwrap.wrap(line, COLS, subsequent_indent="    ", drop_whitespace=False) or [""]


def render(rows: list[str], height_rows: int, clock: str = "") -> Image.Image:
    f = mono(FONT_PX)
    cw, lh = f.getlength("M"), FONT_PX + 4
    img = Image.new("RGB", (int(PAD * 2 + cw * COLS), PAD * 2 + lh * height_rows), BG)
    d = ImageDraw.Draw(img)
    if clock:  # real elapsed time since the command started (the selftest prints its table at the end)
        d.text((img.width - PAD - cw * len(clock), PAD), clock, fill=DIM, font=f)
    for k, row in enumerate(rows):
        y = PAD + k * lh
        colour = DIM if row.startswith("$") else FG
        d.text((PAD, y), row, fill=colour, font=f)
        for word, c in COLOURS.items():  # colour the verdict words only, like a terminal would
            for m in re.finditer(re.escape(word), row):
                if word == "PASS" and row.startswith("RESULT"):
                    continue
                d.text((PAD + cw * m.start(), y), word, fill=c, font=f)
    return img


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "images" / "demo" / "selftest_recall.gif")
    parser.add_argument("--max-kb", type=int, default=500)
    args = parser.parse_args()
    lines, code = record()
    out_rows = [r for _, line in lines for r in wrap(line)]
    height = len(out_rows) + 2
    # Frames: the prompt alone, then one frame each time the output grows, then a held last frame.
    # A frame whenever the output grows, plus one per elapsed second while nothing new is printed (the selftest
    # computes all scenarios first, then prints the table), each shown for exactly as long as it was on screen.
    end = lines[-1][0] if lines else 0.0
    stamps = sorted({t for t, _ in lines} | {float(k) for k in range(1, int(end) + 1)})
    frames, durations, shown, last_t = [render([SHOWN], height, "elapsed 0 s")], [], [SHOWN], 0.0
    for t in stamps:
        durations.append(max(20, int(round((t - last_t) * 1000))))  # how long the previous frame stayed on screen
        shown = [SHOWN] + [r for lt, line in lines if lt <= t for r in wrap(line)]
        frames.append(render(shown, height, f"elapsed {t:.0f} s" if t < end else f"done in {end:.1f} s"))
        last_t = t
    durations.append(6000)  # hold the result before the GIF loops
    # One small palette for all frames (a terminal has few colours), no dithering: keeps the file small.
    pal = frames[-1].quantize(colors=16, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    q[0].save(args.out, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1)
    kb = args.out.stat().st_size / 1024
    meta = {"command": " ".join(COMMAND), "exit_code": code, "seconds": round(lines[-1][0], 2) if lines else 0,
            "lines": [[round(t, 2), s] for t, s in lines], "gif_kb": round(kb, 1), "frames": len(frames)}
    (data_dir() / "demo").mkdir(parents=True, exist_ok=True)
    (data_dir() / "demo" / "selftest_recall.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "lines"}, indent=1))
    if kb > args.max_kb:
        raise SystemExit(f"GIF is {kb:.0f} KB, over the {args.max_kb} KB limit")
    return 0 if code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
