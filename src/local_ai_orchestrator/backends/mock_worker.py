"""The server process behind the ``mock-worker`` backend. Never touches a GPU."""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from local_ai_orchestrator.backends.testdata import write_png


def serve(port: int, fault: str) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._reply(200, {"ready": True})

        def do_POST(self) -> None:
            job = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if fault == "crash":
                print("simulated crash", flush=True)
                os.kill(os.getpid(), signal.SIGKILL)
            while fault == "hang":
                time.sleep(1)
            write_png(Path(job["path"]), job["width"], job["height"], job["seed"])
            self._reply(200, {"done": True})

        def _reply(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    if fault == "exit_at_start":
        sys.exit("simulated failure at start")
    if fault == "ignores_sigterm":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    print(f"listening on 127.0.0.1:{port}", flush=True)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    serve(int(sys.argv[1]), sys.argv[2])
