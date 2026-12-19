"""Download public Roboflow Universe datasets (still images) into ~/hg-data/datasets/<folder>/, never into the repo.

Why a separate, isolated environment: the `roboflow` package pins opencv-python-headless and an older typer, which
would overwrite the project's OpenCV (with GUI) in the shared venv. So this script imports nothing from homeguard
and runs in a throwaway environment:

    uv run --isolated --no-project --with roboflow --with python-dotenv --with pyyaml \
        python training/download_roboflow.py --inspect ws/project [ws/project ...]
    uv run --isolated --no-project --with roboflow --with python-dotenv --with pyyaml \
        python training/download_roboflow.py --list training/downloads/roboflow_climb.yaml

The API key: ROBOFLOW_API_KEY from the environment or the repo's .env (loaded here at run time). It is never
printed or logged: every line this script prints, and everything the roboflow package prints, passes through
`redact()` first, because the package's error messages can contain request URLs with `api_key=` in them.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
API = "https://api.roboflow.com"


def data_dir() -> Path:
    return Path(os.environ.get("HG_DATA_DIR", Path.home() / "hg-data"))


def api_key() -> str:
    """Load the key without ever showing it. The .env file is read by python-dotenv, not by anyone looking at it."""
    if "ROBOFLOW_API_KEY" not in os.environ:
        from dotenv import load_dotenv
        load_dotenv(REPO_ROOT / ".env", override=False)
    key = os.environ.get("ROBOFLOW_API_KEY", "")
    if not key:
        raise SystemExit("ROBOFLOW_API_KEY is not set (environment or .env)")
    return key


def redact(text: str) -> str:
    key = os.environ.get("ROBOFLOW_API_KEY", "")
    return text.replace(key, "***") if key else text


def say(*parts) -> None:
    print(redact(" ".join(str(p) for p in parts)), flush=True)


def project_info(ws: str, project: str) -> dict:
    """The public project record (classes, image count, versions, licence when the API gives it)."""
    url = f"{API}/{ws}/{project}?api_key={api_key()}"
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.load(resp)


def inspect(slugs: list[str]) -> None:
    for slug in slugs:
        ws, project = slug.split("/")
        try:
            info = project_info(ws, project)
        except Exception as e:  # noqa: BLE001 - report and go on with the next one
            say(f"{slug}: FAILED {type(e).__name__}: {e}")
            continue
        p = info.get("project", {})
        versions = [{k: v.get(k) for k in ("id", "name", "images", "splits", "created", "exports")}
                    for v in info.get("versions", [])]
        safe = {"slug": slug, "name": p.get("name"), "type": p.get("type"), "license": p.get("license"),
                "images": p.get("images"), "classes": p.get("classes"), "annotation": p.get("annotation"),
                "public": p.get("public"), "versions": versions,
                "other_project_keys": sorted(k for k in p if k not in
                                             ("name", "type", "license", "images", "classes", "annotation",
                                              "public", "versions"))}
        say(json.dumps(safe, ensure_ascii=False, default=str))


def sha256_tree(folder: Path) -> tuple[str, int]:
    """One SHA-256 over every file (sorted relative path + bytes), so a report can quote exactly what was used."""
    h, n = hashlib.sha256(), 0
    for f in sorted(p for p in folder.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(folder)).encode())
        h.update(f.read_bytes())
        n += 1
    return h.hexdigest(), n


def download(ws: str, project: str, version: int, fmt: str, dest: Path) -> dict:
    """Download one version unless its folder already has a record (resumable across reboots)."""
    record = dest / "download_record.json"
    if record.exists():
        say(f"already downloaded: {dest}")
        return json.loads(record.read_text())
    from roboflow import Roboflow
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rf = Roboflow(api_key=api_key())
        rf.workspace(ws).project(project).version(version).download(fmt, location=str(dest), overwrite=True)
    for line in buf.getvalue().splitlines():
        say("  roboflow:", line)
    digest, files = sha256_tree(dest)
    info = {"workspace": ws, "project": project, "version": version, "format": fmt, "files": files,
            "sha256_tree": digest, "downloaded": time.strftime("%Y-%m-%dT%H:%M:%S")}
    record.write_text(json.dumps(info, indent=1))
    return info


def from_list(list_file: Path) -> None:
    import yaml
    spec = yaml.safe_load(list_file.read_text())
    root = data_dir() / "datasets" / spec["folder"]
    for item in spec["datasets"]:
        dest = root / f"{item['workspace']}__{item['project']}" / f"v{item['version']}"
        try:
            info = download(item["workspace"], item["project"], item["version"], spec.get("format", "yolov8"), dest)
            say(f"{item['workspace']}/{item['project']} v{item['version']}: {info['files']} files,"
                f" sha256_tree {info['sha256_tree'][:16]}... -> {dest}")
        except Exception as e:  # noqa: BLE001 - one failed set must not stop the others
            say(f"{item['workspace']}/{item['project']}: FAILED {type(e).__name__}: {e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inspect", nargs="+", metavar="WS/PROJECT")
    ap.add_argument("--list", type=Path, help="yaml: folder, format, datasets[workspace, project, version]")
    args = ap.parse_args()
    try:
        if args.inspect:
            inspect(args.inspect)
        if args.list:
            from_list(args.list)
    except Exception as e:  # noqa: BLE001 - never let a traceback print a URL with the key
        say(f"FAILED {type(e).__name__}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
