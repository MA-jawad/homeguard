"""training/fetch.py: a half-downloaded file is resumed with an HTTP Range, and a wrong checksum is refused."""

from __future__ import annotations

import hashlib
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import fetch  # noqa: E402

PAYLOAD = bytes(range(256)) * 4000  # ~1 MB
requests_seen: list[str | None] = []


class RangeHandler(BaseHTTPRequestHandler):
    def _send(self, body_wanted: bool) -> None:
        rng = self.headers.get("Range")
        requests_seen.append(rng)
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        body = PAYLOAD[start:]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body) if rng else len(PAYLOAD)))
        self.end_headers()
        if body_wanted:
            self.wfile.write(body)

    def do_HEAD(self) -> None:  # noqa: N802
        self._send(False)

    def do_GET(self) -> None:  # noqa: N802
        self._send(True)

    def log_message(self, *args) -> None:
        pass


@pytest.fixture()
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/file.bin"
    srv.shutdown()


def test_resumes_partial_file(tmp_path: Path, server: str) -> None:
    dest = tmp_path / "file.bin"
    (tmp_path / "file.bin.part").write_bytes(PAYLOAD[:300_000])
    requests_seen.clear()
    fetch.download(server, dest, expected_sha256=hashlib.sha256(PAYLOAD).hexdigest())
    assert dest.read_bytes() == PAYLOAD
    assert "bytes=300000-" in requests_seen  # only the missing part was asked for
    assert (tmp_path / "file.bin.sha256").read_text().startswith(hashlib.sha256(PAYLOAD).hexdigest())


def test_wrong_checksum_is_refused(tmp_path: Path, server: str) -> None:
    with pytest.raises(RuntimeError, match="SHA-256"):
        fetch.download(server, tmp_path / "file.bin", expected_sha256="0" * 64)
    assert not (tmp_path / "file.bin").exists()
