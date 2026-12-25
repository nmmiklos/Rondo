"""A stand-in for the Strata server with the lifecycle semantics of release 0.1.90.

What it does was read from the source of that release: unload is refused with 409 while
a request is running, and answers when the engine has ended, until when /health says
"loaded". Load waits for its turn and answers when the engine is ready. /health needs no
key. The stand-in runs on a random port and never loads anything. Used memory goes to a
fake sysfs tree.
"""

import contextlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY = "test-key-0123456789"
MODEL = "fake-model-30b"


class FakeStrata:
    def __init__(self, *, sysfs=None, vram_mib=15000, baseline_mib=300, loaded=True):
        self.loaded = loaded
        self.busy = False
        self.failing_loads = 0
        self.stuck_unloads = 0
        self.garbled_answers = 0
        self.load_delay_s = self.unload_delay_s = 0.0
        self.health = {"status": "ok", "model": MODEL, "family": "muse", "service": "strata", "api_key": True}
        self.requests = []
        self._sysfs, self._vram_mib, self._baseline_mib = sysfs, vram_mib, baseline_mib
        self._engine = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                fake.requests.append(("GET", self.path))
                if self.path == "/health":
                    self.reply(200, {"loaded": fake.loaded, **fake.health})
                elif not self.authorized():
                    self.reply(401, {"error": {"message": "invalid api key"}})
                elif self.path == "/status":
                    self.reply(200, {"busy": fake.busy, "queued": 0})
                else:
                    self.reply(404, {"error": {"message": "not found"}})

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                fake.requests.append(("POST", self.path))
                if not self.authorized():
                    self.reply(401, {"error": {"message": "invalid api key"}})
                elif self.headers.get("Content-Type") != "application/json" or json.loads(body) != {}:
                    self.reply(415, {"error": {"message": "expected JSON"}})
                elif self.path == "/unload":
                    self.reply(*fake.unload())
                elif self.path == "/load":
                    self.reply(*fake.load())
                else:
                    self.reply(404, {"error": {"message": "not found"}})

            def authorized(self):
                return self.headers.get("Authorization") == f"Bearer {KEY}"

            def reply(self, status, data):
                raw = json.dumps(data).encode()
                if fake.garbled_answers and self.command == "POST":
                    fake.garbled_answers -= 1
                    raw = raw[: len(raw) // 2]
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                with contextlib.suppress(ConnectionError):
                    self.end_headers()
                    self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._publish()

    def __enter__(self):
        threading.Thread(target=self._server.serve_forever, args=(0.02,), daemon=True).start()
        return self

    def __exit__(self, *_):
        self._server.shutdown()
        self._server.server_close()

    def unload(self):
        if self.busy or not self._engine.acquire(blocking=False):
            return 409, {"status": "busy"}
        try:
            time.sleep(self.unload_delay_s)
            if self.stuck_unloads:
                self.stuck_unloads -= 1
                return 503, {"error": {"message": "the engine is still releasing GPU/RAM"}}
            was_loaded, self.loaded = self.loaded, False
            self._publish()
            return 200, {"status": "unloaded" if was_loaded else "not loaded"}
        finally:
            self._engine.release()

    @contextlib.contextmanager
    def chat(self):
        """Somebody's request that is being answered. It has loaded the model if necessary."""
        with self._engine:
            self.loaded = True
            self._publish()
            yield

    @contextlib.contextmanager
    def loading(self):
        """The same, but it has to load the model first. Nothing says so until that is done."""
        with self._engine:
            yield
            self.loaded = True
            self._publish()

    def load(self):
        with self._engine:
            if self.failing_loads:
                self.failing_loads -= 1
                return 503, {"error": {"message": "engine failed to start: out of memory"}}
            if not self.loaded:
                time.sleep(self.load_delay_s)
                self.loaded = True
                self._publish()
            return 200, {"status": "loaded"}

    def _publish(self):
        if self._sysfs is not None:
            self._sysfs.set_used(self._baseline_mib + (self._vram_mib if self.loaded else 0))

    def posts(self):
        return [path for method, path in self.requests if method == "POST"]
