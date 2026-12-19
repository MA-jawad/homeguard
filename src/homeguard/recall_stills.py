"""Still photos as look-alikes for the recall suite: people standing near fences, and empty fences and walls.

Why stills at all: the climbing batch of 2026-12-19 had only web photographs. A single photo cannot show the
climb rule's real test (the body rising over a second), so stills can never give RECALL; but they can show that
a person standing at a fence, or a fence with nobody at it, does not make a rule fire. Each photo is frozen into
a 3 s clip (10 fps) and goes through the same full pipeline as the real videos (detector -> tracker -> pose ->
rules, homeguard.recall_real). The list lives in configs/eval/recall_stills.yaml; images in ~/hg-data/datasets/.
"""

from __future__ import annotations

from pathlib import Path

from homeguard import eval_models
from homeguard.config import CONFIG_DIR, data_dir, load_yaml
from homeguard.recall_real import RealClip, cache_clip, pipe_factory, score_clip

STILLS = CONFIG_DIR / "eval" / "recall_stills.yaml"
SECONDS, FPS, LONG_SIDE, CONTEXT = 3, 10, 640, 0.5
TITLES = {"climbing_fence_standing": "Climbing Fence photos: standing near a fence (still, 3 s frozen)",
          "trespasser_empty": "Trespasser Detection photos: fences / walls, nobody there (still, 3 s frozen)"}
RULES_CHECKED = ("climbing", "fall")


def frozen_clip(group: str, n: int, item: dict) -> Path:
    """Write the photo (cropped around the person, with half a body of context each side) as a still video."""
    import cv2

    out = eval_models.cache_dir("recall") / "stills" / group / f"{n:03d}" / "still.mp4"
    if out.exists():
        return out
    img = cv2.imread(str(data_dir() / "datasets" / "roboflow_climb" / item["file"]))
    if img is None:
        raise FileNotFoundError(item["file"])
    if item.get("box"):
        x1, y1, x2, y2 = item["box"]
        w, h = x2 - x1, y2 - y1
        x1, y1 = max(0, int(x1 - CONTEXT * w)), max(0, int(y1 - CONTEXT * h))
        x2, y2 = min(img.shape[1], int(x2 + CONTEXT * w)), min(img.shape[0], int(y2 + CONTEXT * h))
        img = img[y1:y2, x1:x2]
    scale = LONG_SIDE / max(img.shape[:2])
    img = cv2.resize(img, (round(img.shape[1] * scale) // 2 * 2, round(img.shape[0] * scale) // 2 * 2))
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (img.shape[1], img.shape[0]))
    for _ in range(SECONDS * FPS):
        writer.write(img)
    writer.release()
    return out


def still_lookalikes() -> list[dict]:
    """One row per group and rule: on how many frozen photos the rule fired (should be none)."""
    spec = load_yaml(STILLS) if STILLS.exists() else {}
    rows = []
    for group, items in spec.items():
        if not items:
            continue
        fired = {rule: 0 for rule in RULES_CHECKED}
        for n, item in enumerate(items):
            try:
                path = frozen_clip(group, n, item)
            except FileNotFoundError:
                continue  # dataset not downloaded on this machine
            for rule in RULES_CHECKED:
                clip = RealClip(group, path, rule, False, None, "still")
                fired[rule] += score_clip(clip, *cache_clip(clip, pipe_factory))["any_alert"]
        for rule in RULES_CHECKED:
            rows.append({"rule": rule, "scenario": TITLES.get(group, group), "kind": "look-alike",
                         "evidence": "real (still)", "n": len(items), "alert": fired[rule],
                         "rate": f"alert {fired[rule]}/{len(items)}",
                         "reads_as": f"false alarms on {fired[rule]} of {len(items)} photos", "note": ""})
    return rows
