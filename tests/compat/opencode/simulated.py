"""Small scripted OpenAI-compatible provider. Never forwards a request."""

import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

HOST = "127.0.0.1"
OUTAGES = {"retry2": [2] * 3, "retry15": [15], "noheader": [None] * 3}


def calls_for(case, root):
    case = case.removesuffix("-text")
    if case == "search":
        return [("execute", {"code": 'return await search({namespace:"sim"})'})]
    if case == "default" or case.startswith("code-"):
        job = json.dumps(case.removeprefix("code-"))
        return [("execute", {"code": "return await tools.sim.probe({job:" + job + "})"})]
    if case.startswith("read"):
        directory = root / ("project" if case == "read-in" else "outside")
        return [("read", {"path": str(directory / "pixel.png")})]
    jobs = {
        "pair": ["pair1", "pair2"],
        "sigint": ["interrupt"],
        "abort": ["interrupt"],
    }.get(case, [case])
    return [("sim_probe", {"job": job}) for job in jobs]


class Handler(BaseHTTPRequestHandler):
    timeout = 4

    def log_message(self, *args):
        pass

    def do_POST(self):
        sim = self.server.sim
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        sim.log("request", path=self.path, body=body)
        if not self.path.endswith("/chat/completions"):
            self.send_error(404)
            return
        if not body.get("tools"):
            self.stream([{"content": "simulated title"}], "stop")
        elif sim.first:
            sim.first = False
            calls = [
                {
                    "index": i,
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
                for i, (name, args) in enumerate(calls_for(sim.case, sim.root))
            ]
            self.stream([{"tool_calls": calls}], "tool_calls")
            if sim.case == "refused":
                sim.close()
                sim.reopen = time.monotonic() + 15
                sim.log("down")
        elif sim.errors:
            after = sim.errors.pop(0)
            sim.log("503", after=after)
            self.send_response(503)
            if after is not None:
                self.send_header("Retry-After", str(after))
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"simulated outage","type":"server_error"}}')
        else:
            sim.log("success")
            self.stream([{"content": "SIMULATED-FINISH"}], "stop")

    def stream(self, deltas, reason):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for delta in [{"role": "assistant"}, *deltas, {}]:
            data = dict(
                id="chatcmpl-sim",
                object="chat.completion.chunk",
                created=int(time.time()),
                model="probe",
                choices=[dict(index=0, delta=delta, finish_reason=None if delta else reason)],
            )
            self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class Simulated:
    def __init__(self, case, root, log):
        self.case, self.root, self.log = case, root, log
        self.errors = list(OUTAGES.get(case, []))
        self.first = True
        self.reopen = None
        self.listen(0)

    def listen(self, port):
        self.http = HTTPServer((HOST, port), Handler)
        self.port = self.http.server_port
        if self.port in (8080, 8081, 8082):
            self.close()
            raise ValueError("reserved port")
        self.http.sim = self
        self.http.timeout = 0.04

    def step(self):
        if self.reopen:
            if time.monotonic() < self.reopen:
                time.sleep(0.04)
                return
            self.listen(self.port)
            self.reopen = None
            self.log("up")
        self.http.handle_request()

    def close(self):
        self.http.server_close()
