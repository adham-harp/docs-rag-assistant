"""The Dockerfile HEALTHCHECK command, run against a stub server (no Docker needed)."""

import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

DOCKERFILE = Path(__file__).resolve().parents[1] / "Dockerfile"


def healthcheck_code() -> str:
    command = re.search(r"^\s*CMD (\[\"python\", \"-c\".*\])$", DOCKERFILE.read_text(), re.M)
    return json.loads(command.group(1))[2]


@pytest.mark.parametrize(
    ("status", "body", "healthy"),
    [
        (200, {"status": "ok"}, True),
        (200, {"status": "degraded"}, False),
        (500, {"status": "ok"}, False),
    ],
)
def test_healthcheck_passes_only_on_status_ok(status, body, healthy):
    class Stub(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        code = healthcheck_code().replace(":8000/", f":{server.server_port}/")
        done = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            timeout=30,
            env=os.environ | {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"},
        )
    finally:
        server.shutdown()
        server.server_close()

    assert (done.returncode == 0) is healthy
