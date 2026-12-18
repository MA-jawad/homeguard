"""Do the rules actually watch YOUR cameras? Used by `homeguard doctor` and `homeguard init`.

Found by the fresh-clone test (2026-11-08): `init` wrote the user's camera ids (e.g. "front"), but every zone rule
in the shipped configs/rules.yaml pointed at the example camera "replay". The system then started, showed
"All good" and could never raise a driveway, gate, porch, bike or crouch alert. Silent failure is the worst kind
for an alarm, so doctor now lists every rule that cannot fire, and init points the example rules at the new cameras.
"""

from __future__ import annotations

import re
import shutil
from datetime import datetime
from pathlib import Path

import yaml

from homeguard.config import load_yaml
from homeguard.storage import atomic

EXAMPLE_CAMERA = "replay"  # the camera the shipped example zones and rules were drawn on


def rule_warnings(rules, geometry: dict, cameras: list[str]) -> list[str]:
    """One line per rule that can never fire on the cameras HomeGuard runs, and per camera with no zones."""
    out = []
    for r in rules:
        if r.camera != "*" and r.camera not in cameras:
            out.append(f"rule {r.id} watches camera {r.camera!r}, which is not running "
                       f"(cameras: {', '.join(cameras)}): it can never fire")
            continue
        targets = cameras if r.camera == "*" else [r.camera]
        if r.type == "vandalism":  # also fires on a parked vehicle; a missing zone only narrows it
            continue
        for need, kind in ((r.zone, "zones"), (r.line, "lines")):
            if need and not any(need in getattr(geometry.get(c), kind, {}) for c in targets):
                out.append(f"rule {r.id} needs {kind[:-1]} {need!r}, drawn on none of {', '.join(targets)}: "
                           "draw it in the dashboard")
    for c in cameras:
        if c not in geometry or not (geometry[c].zones or geometry[c].lines):
            out.append(f"camera {c} has no zones or lines: only the whole-frame rules (fall, climb, fight, "
                       "tamper) watch it")
    return out


def review_route_lines(rules, geometry: dict, cameras: list[str]) -> list[str]:
    """For rules that alert the phone only on some camera views (fall): where they go on each running camera."""
    out = []
    for r in rules:
        if not (r.review and r.instant_views):
            continue
        targets = cameras if r.camera == "*" else [c for c in cameras if c == r.camera]
        view = {c: getattr(geometry.get(c), "view", "unknown") for c in targets}
        phone = [c for c in targets if view[c] in r.instant_views]
        review = [c for c in targets if view[c] not in r.instant_views]
        text = f"{r.id}: phone alert on {', '.join(phone) or 'no camera'}"
        if review:
            text += (f"; review list only on {', '.join(review)} (set view: {'/'.join(r.instant_views)} "
                     "for a camera in zones.yaml to get phone alerts there)")
        out.append(text)
    return out


def retarget_examples(config_dir: Path, cameras: list[str], door: str | None) -> list[str]:
    """Point the example rules at the user's cameras and give each camera a COPY of the example shapes.

    The shapes are placeholders (drawn on a public test video), so the caller tells the user to redraw them.
    Rules on "replay" move to the first camera; the crouch-at-the-door rule moves to the door camera if there is one.
    Old files are kept as *.bak_<stamp>. Returns what was changed, for the summary."""
    rules_path, zones_path = config_dir / "rules.yaml", config_dir / "zones.yaml"
    if not rules_path.exists() or not zones_path.exists() or EXAMPLE_CAMERA in cameras:
        return []
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    changed = []

    # rules.yaml: edit the text, not a YAML dump, so its many explanatory comments survive.
    text = rules_path.read_text(encoding="utf-8")
    blocks = re.split(r"(?m)^(?=  - id: )", text)
    for i, block in enumerate(blocks):
        m = re.match(r"  - id: (\S+)", block)
        if not m or not re.search(rf"(?m)^    camera: {EXAMPLE_CAMERA}\s*$", block):
            continue
        target = door if (door and door in cameras and m.group(1).startswith("crouching")) else cameras[0]
        blocks[i] = re.sub(rf"(?m)^(    camera: ){EXAMPLE_CAMERA}(\s*)$", rf"\g<1>{target}\g<2>", block)
        changed.append(f"rule {m.group(1)} -> camera {target}")
    if changed:
        shutil.copy2(rules_path, rules_path.with_suffix(f".yaml.bak_{stamp}"))
        atomic.write_text(rules_path, "".join(blocks))

    # zones.yaml: the dashboard rewrites this file as plain YAML anyway, so a dump is fine here.
    data = load_yaml(zones_path)
    cams = data.setdefault("cameras", {}) or {}
    example = cams.get(EXAMPLE_CAMERA)
    added = [c for c in cameras if c not in cams] if example else []
    for c in added:
        cams[c] = yaml.safe_load(yaml.safe_dump(example))  # deep copy
    if added:
        data["cameras"] = cams
        shutil.copy2(zones_path, zones_path.with_suffix(f".yaml.bak_{stamp}"))
        atomic.write_text(zones_path, "# Written by `homeguard init`. The shapes on your cameras are COPIES of the "
                          "example drawn on a test video:\n# redraw them in the dashboard (http://127.0.0.1:8090).\n"
                          + yaml.safe_dump(data, sort_keys=False))
        changed += [f"camera {c}: placeholder zones {sorted(example.get('zones') or {})}" for c in added]
    return changed
