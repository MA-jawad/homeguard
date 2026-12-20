"""The local dashboard: a small FastAPI app that runs inside `homeguard run` (127.0.0.1 only).

It reads the same objects the pipeline uses (camera readers, database, writer, outbox), so it shows
live state without a second process. Pages are one static HTML file (api/static/index.html) with
plain JavaScript and no CDN, so it works offline.

Security: bound to localhost by main.py; media files are served only from the media folder (no
path tricks); people are listed by name and dates only (no embeddings, no photos of them).
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import cv2
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel

from homeguard.api.live import LiveViews, draw_live
from homeguard.config import CONFIG_DIR, load_yaml
from homeguard.storage import atomic

STATIC = Path(__file__).parent / "static"
STATUSES = {"new", "review", "reviewed", "dismissed", "intruder", "guest"}


@dataclass
class DashboardState:
    readers: dict = field(default_factory=dict)      # camera id -> CameraReader
    db: object | None = None                         # storage.db.Database
    writer: object | None = None                     # storage.writer.BackgroundWriter
    outbox: object | None = None                     # bot.outbox.Outbox
    media_dir: Path | None = None
    zones_path: Path = CONFIG_DIR / "zones.yaml"
    on_zones_changed: Callable[[], None] | None = None  # e.g. reload the rule engine's geometry
    started: float = field(default_factory=time.monotonic)
    live: LiveViews | None = None                    # processed frames + tracks (api/live.py), for ?overlay=1
    count_totals: Callable[[str], dict] | None = None  # camera -> {line: {"in": n, "out": m}} today


class StatusBody(BaseModel):
    status: str


class ZonesBody(BaseModel):
    zones: dict[str, list[list[float]]] = {}
    lines: dict[str, dict] = {}


def _in_unit(p) -> bool:
    return len(p) == 2 and all(0.0 <= float(v) <= 1.0 for v in p)


def validate_geometry(body: ZonesBody) -> None:
    for name, poly in body.zones.items():
        if not name.replace("_", "").isalnum():
            raise HTTPException(400, f"zone name {name!r}: letters, digits and _ only")
        if len(poly) < 3 or not all(_in_unit(p) for p in poly):
            raise HTTPException(400, f"zone {name}: needs 3+ points with x, y in 0..1")
    for name, ln in body.lines.items():
        if not name.replace("_", "").isalnum():
            raise HTTPException(400, f"line name {name!r}: letters, digits and _ only")
        if not (_in_unit(ln.get("a", [])) and _in_unit(ln.get("b", []))) or ln.get("in_side") not in ("left", "right"):
            raise HTTPException(400, f"line {name}: needs a, b in 0..1 and in_side left/right")
        count = ln.get("count")
        if count is not None and (not isinstance(count, list) or not all(isinstance(c, str) and c.isalpha() for c in count)):
            raise HTTPException(400, f"line {name}: count must be a list of class names, e.g. [person, car]")


def create_app(state: DashboardState) -> FastAPI:
    app = FastAPI(title="HomeGuard", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict:
        cams = {}
        for cam_id, reader in state.readers.items():
            st = reader.stats()
            cams[cam_id] = {"connected": st.connected, "fps": round(st.fps, 1),
                            "frame_age_s": None if st.frame_age_s is None else round(st.frame_age_s, 2),
                            "stale": reader.is_stale(), "reconnects": st.reconnects}
        db_ok = True
        if state.db is not None:
            try:
                state.db.list_events(limit=1)
            except Exception:  # noqa: BLE001 - any database failure means "not healthy"
                db_ok = False
        stale = [c for c, v in cams.items() if v["stale"]]
        return {"status": "ok" if db_ok and not stale else "degraded",
                "uptime_s": round(time.monotonic() - state.started),
                "cameras": cams, "stale_cameras": stale, "database": db_ok,
                "writer": state.writer.stats() if state.writer else None,
                "outbox_pending": state.outbox.pending_count() if state.outbox else None}

    @app.get("/api/cameras")
    def cameras() -> list[str]:
        return sorted(state.readers)

    geometry_cache: dict = {}  # zones.yaml read again only when it changes (the stream asks 5 times a second)

    def geometry(cam: str) -> dict:
        try:
            mtime = state.zones_path.stat().st_mtime
        except OSError:
            return {}
        if geometry_cache.get("mtime") != mtime:
            geometry_cache.update(mtime=mtime, cameras=load_yaml(state.zones_path).get("cameras") or {})
        return geometry_cache["cameras"].get(cam) or {}

    def jpeg(cam: str, width: int = 960, overlay: bool = False) -> bytes:
        view = state.live.get(cam) if overlay and state.live is not None else None
        if view is not None:  # what the pipeline saw: boxes, ids, zones, lines and today's counts
            geo = geometry(cam)
            totals = state.count_totals(cam) if state.count_totals is not None else {}
            frame = draw_live(view, geo.get("zones"), geo.get("lines"), totals)
        else:
            reader = state.readers.get(cam)
            item = reader.read_latest() if reader else None
            if item is None:
                raise HTTPException(404, f"no frame from camera {cam!r}")
            frame = item[0]
        if frame.shape[1] > width:
            frame = cv2.resize(frame, (width, int(frame.shape[0] * width / frame.shape[1])))
        return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    @app.get("/snapshot/{cam}")
    def snapshot(cam: str, overlay: bool = False) -> Response:
        return Response(jpeg(cam, overlay=overlay), media_type="image/jpeg")

    @app.get("/stream/{cam}")
    def stream(cam: str, overlay: bool = False) -> StreamingResponse:
        if cam not in state.readers:
            raise HTTPException(404, f"unknown camera {cam!r}")

        def frames():  # MJPEG: a never-ending multipart response, ~5 frames per second
            while True:
                try:
                    data = jpeg(cam, overlay=overlay)
                except HTTPException:
                    time.sleep(0.5)
                    continue
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
                time.sleep(0.2)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    def need_db():
        if state.db is None:
            raise HTTPException(503, "no database (started with --no-storage)")
        return state.db

    @app.get("/api/events")
    def events(status: str | None = None, limit: int = 100) -> list[dict]:
        rows = need_db().list_events(status=status, limit=min(limit, 500))
        return [{"id": r.id, "time": r.time.isoformat(timespec="seconds"), "camera": r.camera_id, "rule": r.rule_id,
                 "severity": r.severity, "edge": r.edge, "message": r.message, "identity": r.identity, "status": r.status,
                 "snapshot": _media_url(state, r.snapshot), "clip": _media_url(state, r.clip)} for r in rows]

    @app.post("/api/events/{event_id}/status")
    def set_status(event_id: str, body: StatusBody) -> dict:
        if body.status not in STATUSES:
            raise HTTPException(400, f"status must be one of {sorted(STATUSES)}")
        try:
            need_db().update_event(event_id, status=body.status)
        except KeyError:
            raise HTTPException(404, "no such event") from None
        return {"id": event_id, "status": body.status}

    @app.get("/api/counts")
    def counts(day: str | None = None) -> list[dict]:
        day = day or date.today().isoformat()
        return [{"camera": r.camera_id, "line": r.line, "class": r.class_name, "direction": r.direction,
                 "count": r.count} for r in need_db().line_totals(day)]

    @app.get("/api/people")
    def people() -> list[dict]:
        return need_db().list_people()

    @app.get("/media/{path:path}")
    def media(path: str) -> FileResponse:
        if state.media_dir is None:
            raise HTTPException(404)
        root = state.media_dir.resolve()
        target = (root / path).resolve()
        if not target.is_relative_to(root) or not target.is_file():  # no "../" escapes
            raise HTTPException(404)
        return FileResponse(target)

    @app.get("/api/zones")
    def get_zones() -> dict:
        return load_yaml(state.zones_path).get("cameras") or {}

    @app.put("/api/zones/{cam}")
    def put_zones(cam: str, body: ZonesBody) -> dict:
        validate_geometry(body)
        data = load_yaml(state.zones_path) if state.zones_path.exists() else {}
        cameras = data.setdefault("cameras", {}) or {}
        old_lines = (cameras.get(cam) or {}).get("lines") or {}
        lines = {}
        for name, ln in body.lines.items():
            entry = {"a": [round(float(v), 4) for v in ln["a"]], "b": [round(float(v), 4) for v in ln["b"]],
                     "in_side": ln["in_side"]}
            # The classes this line counts: what the drawing page sent, else what the line counted before.
            count = ln.get("count", old_lines.get(name, {}).get("count"))
            if count:
                entry["count"] = list(count)
            lines[name] = entry
        # Keep the camera's other settings (e.g. `view: eye_level`, which decides where falls go): the page only
        # edits zones and lines.
        entry = dict(cameras.get(cam) or {})
        entry["zones"] = {n: [[round(float(x), 4), round(float(y), 4)] for x, y in poly] for n, poly in body.zones.items()}
        entry["lines"] = lines
        cameras[cam] = entry
        data["cameras"] = cameras
        if state.zones_path.exists():
            shutil.copy2(state.zones_path, state.zones_path.with_suffix(f".yaml.bak_{datetime.now():%Y%m%d_%H%M%S}"))
        # Atomic: a torn zones.yaml would stop the next start.
        atomic.write_text(state.zones_path, "# Written by the HomeGuard dashboard (zone/line drawing).\n"
                          + yaml.safe_dump(data, sort_keys=False))
        if state.on_zones_changed is not None:
            state.on_zones_changed()
        return {"camera": cam, "zones": len(body.zones), "lines": len(body.lines)}

    return app


def _media_url(state: DashboardState, path: str | None) -> str | None:
    if not path or state.media_dir is None:
        return None
    try:
        return "/media/" + str(Path(path).resolve().relative_to(state.media_dir.resolve()))
    except ValueError:
        return None
