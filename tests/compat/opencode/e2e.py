"""OpenCode against the installed MCP adapter and a private dry-run daemon."""

import argparse
import asyncio
import base64
import ctypes
import json
import re
import shutil
import signal
import subprocess as sp
import sys
import tempfile
import time
import tomllib
from contextlib import ExitStack, closing, contextmanager, nullcontext
from functools import partial
from importlib.metadata import version
from pathlib import Path

from confined import limit_network
from report import require, rows
from run import (
    HERE,
    PYTHON,
    STOP,
    api_request,
    api_server,
    command,
    configure,
    prepare,
    process,
    reap,
    validate,
)
from simulated import HOST, Handler, Simulated

from local_ai_orchestrator import ipc
from local_ai_orchestrator.errors import OrchestratorError
from local_ai_orchestrator.paths import APP

EXAMPLES = HERE.parents[2] / "examples"
PROGRAM = str(Path(PYTHON).with_name("ai-orchestrator"))
SUBMIT = "orchestrator_submit_job"
INTERRUPTS = ("sigint", "abort")
CASES = ("image", *INTERRUPTS, "broken", "invalid", "missing", "offline", "pair", "restart")
# Only the two interrupt probes interpose this recorder. exec keeps the pipes and PID.
RECORDER = """
import json, os, sys
from pathlib import Path
out, *cmd = sys.argv[1:]
keys = ('HOME', 'XDG_CONFIG_HOME', 'XDG_DATA_HOME', 'XDG_STATE_HOME', 'XDG_CACHE_HOME', 'XDG_RUNTIME_DIR')
data = {key: os.getenv(key) for key in keys}
Path(out).write_text(json.dumps(data))
if data['HOME'] != str(Path(out).parent / 'home'):
    sys.exit('unexpected HOME')
os.execv(cmd[0], cmd)
"""


def setup(root, case, port, options):
    configure(root, case, port)
    path = root / "project/opencode.json"
    cfg = json.loads(path.read_text())
    cfg["mcp"] = json.loads((EXAMPLES / "opencode.json").read_text())["mcp"]
    peer = cfg["mcp"]["servers"]["orchestrator"]
    require(peer["codemode"] is False, "need direct tools")
    peer["command"] = [PROGRAM, "mcp"]
    if case in INTERRUPTS:
        peer["command"][:0] = [PYTHON, "-IBc", RECORDER, str(root / "xdg.json")]
    path.write_text(json.dumps(cfg))
    data = (EXAMPLES / "dry-run.toml").read_text()
    parsed = tomllib.loads(data)
    require(parsed["mode"] == "dry-run" and "paths" not in parsed, "expected private dry run")
    if case in (*INTERRUPTS, "restart"):
        data = data.replace('kind = "mock-image"', 'kind = "mock-image"\noptions = { job_delay_s = 15 }', 1)
    config = root / "xdg_config_home" / APP / "config.toml"
    config.parent.mkdir()
    config.write_text(data)
    sp.run(["/usr/bin/git", "init", "-q"], **options, check=True, timeout=5)


def ask(root, method, **params):
    path = root / "xdg_runtime_dir" / APP / "dry-run/orchestrator.sock"
    return asyncio.run(ipc.call(path, method, params, timeout_s=5))


@contextmanager
def daemon(root, options, log):
    with (root / "daemon.log").open("a") as out:
        # Single-threaded runner. This process only needs AF_UNIX.
        proc = sp.Popen(
            [PROGRAM, "daemon"], **options, stdout=out, stderr=out, preexec_fn=partial(limit_network, [])
        )
        try:
            for _ in range(200):
                require(proc.poll() is None and not STOP.is_set(), "daemon stopped during startup")
                try:
                    status = ask(root, "get_status")
                except OrchestratorError:
                    time.sleep(0.04)
                    continue
                require(status["mode"] == "dry-run" and status["pid"] == proc.pid, "wrong daemon")
                if status["recovery"]["state"] == "ok":
                    log("ready", pid=proc.pid)
                    yield proc
                    return
                time.sleep(0.04)
            raise TimeoutError("daemon startup")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(5)
                except sp.TimeoutExpired:
                    proc.kill()
                    proc.wait(3)
                    raise
                require(proc.returncode == 0, "daemon shutdown failed")


def submissions(case):
    for seed in range(2 if case == "pair" else 1):
        params = dict(prompt="test pattern", width=256, height=256, seed=seed)
        args = dict(capability="image.generate", params=params)
        if case == "broken":
            args["backend"] = "broken-image"
        if case == "invalid":
            params["width"] = 7
        if case == "missing":
            del params["prompt"]
        yield SUBMIT, args


class Script(Handler):
    def do_POST(self):
        sim = self.server.sim
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        sim.log("request", body=body, wall=time.time())
        if not self.path.endswith("/chat/completions"):
            self.send_error(404)
            return
        if not body.get("tools"):
            self.stream([{"content": "simulated title"}], "stop")
            return
        sim.turns.append(body)
        if len(sim.turns) == 1:
            calls = list(submissions(sim.case))
        elif sim.case == "image" and len(sim.turns) == 2:
            message = body["messages"][-1]
            match = re.search(r"^File: (.+\.png) \(", message["content"], re.MULTILINE)
            if not match or message["role"] != "tool":
                self.stream([{"content": "No path"}], "stop")
                return
            path = Path(match[1])
            if not (path.resolve().is_relative_to(sim.root / "xdg_data_home") and path.is_file()):
                self.stream([{"content": "Invalid path"}], "stop")
                return
            calls = [("read", {"path": str(path)})]
        else:
            self.stream([{"content": "SIMULATED-FINISH"}], "stop")
            return
        tools = [
            dict(
                index=i,
                id=f"call_{len(sim.turns)}_{i}",
                type="function",
                function=dict(name=name, arguments=json.dumps(args)),
            )
            for i, (name, args) in enumerate(calls)
        ]
        self.stream([{"tool_calls": tools}], "tool_calls")


def turn(root, options, sim, log, port, stack, service):
    connection = ["--server", f"http://{HOST}:{port}"] if port else ["--standalone"]
    flags = [
        "run",
        *connection,
        "--format",
        "json",
        "--model",
        "simulated/probe",
        "--title",
        "simulation",
        "SIMULATED-USER",
    ]
    with process(root, options, [port or sim.port], flags, log) as proc:
        deadline = time.monotonic() + 45
        pending = sim.case in (*INTERRUPTS, "restart")
        while proc.poll() is None:
            if STOP.is_set() or time.monotonic() >= deadline:
                raise TimeoutError("interrupted or watchdog expired")
            sim.step()
            if not (pending and sim.turns):
                continue
            jobs = ask(root, "get_status")["jobs"]
            if not jobs or jobs[0]["stage"] != "executing":
                continue
            require(jobs[0]["llm"] == "unloaded", "missed unload")
            log(sim.case, job=jobs[0])
            pending = False
            if sim.case == "sigint":
                proc.send_signal(signal.SIGINT)
            elif sim.case == "abort":
                sid = rows(root / "stdout")[0]["sessionID"]
                status = api_request(port, "POST", f"/api/session/{sid}/interrupt")
                log("interrupt-response", status=status)
                require(status == 200, "interrupt rejected")
            else:
                service.kill()
                service.wait(3)
                stack.enter_context(daemon(root, options, log))
        require(not pending, "missed executing stage")
        expected = {"sigint": 130, "abort": 1}.get(sim.case, 0)
        require(proc.returncode == expected, f"unexpected exit {proc.returncode}")


def catalog(deck):
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in deck}
    sizes = {
        k: len(json.dumps(v, separators=(",", ":"), ensure_ascii=False).encode()) for k, v in schemas.items()
    }
    print("Parameter bytes", sizes)
    props = schemas[SUBMIT]["properties"]
    require(set(props["capability"]["enum"]) == {"image.generate", "speech.synthesize"}, "capabilities")
    require("image.generate needs prompt" in props["params"]["description"], "missing prompt rule")
    require(props["params"]["properties"]["width"]["multipleOf"] == 16, "missing width rule")


def check(root, case, options, turns, log):
    require(turns and any(t["function"]["name"] == SUBMIT for t in turns[0]["tools"]), "submit missing")
    if case == "image":
        catalog(turns[0]["tools"])
    expected = 1 if case in INTERRUPTS else 3 if case == "image" else 2
    require(len(turns) == expected, f"provider got {len(turns)} turns")
    messages = turns[-1]["messages"]
    replies = [m["content"] for m in messages if m["role"] == "tool"]
    if case in INTERRUPTS:
        env = json.loads((root / "xdg.json").read_text())
        require(env == {k: options["env"][k] for k in env}, "MCP environment changed")
        print(case, "inherited", *env)
    else:
        require(
            any(r.get("part", {}).get("text") == "SIMULATED-FINISH" for r in rows(root / "stdout")),
            "turn incomplete",
        )
        require(len(replies) == (2 if case in ("pair", "image") else 1), "missing tool result")
        print(case, json.dumps(replies).replace(str(root), "<tmp>"))
    if case == "offline":
        require("daemon_unavailable" in json.loads(replies[0])["error"]["message"], "offline error missing")
        return
    jobs = ask(root, "list_jobs")["jobs"]
    if case in ("invalid", "missing"):
        phrase = "width" if case == "invalid" else "prompt"
        error = json.loads(replies[0])["error"]
        require(
            not jobs and phrase in error["message"] and error["type"] == "tool.execution",
            "expected parameter error before submission",
        )
        return
    require(len(jobs) == (2 if case == "pair" else 1), "unexpected job count")
    jobs = [ask(root, "wait_job", job_id=j["job_id"], timeout_s=3) for j in jobs]
    status = ask(root, "get_status")
    require(not status["jobs"] and status["services"]["mock-llm"]["loaded"], "LLM not back")
    events = [r for r in rows(root / "events.jsonl") if r["event"] == "request" and r["body"].get("tools")]
    intervals = []
    for job in jobs:
        jid = job["job_id"]
        tr = ask(root, "get_transition", transition_id=jid)
        log("finished", job=job, transition=tr, status=status)
        require(tr["state"] == "completed" and job["simulated"], "unfinished transition")
        start, end = tr["entries"][0]["at"], tr["entries"][-1]["at"]
        intervals.append((start, end))
        print(case, jid, job["state"], job["llm"], tr["state"], f"{end - start:.3f}s")
        if case in INTERRUPTS:
            require((job["state"], job["llm"]) == ("cancelled", "restored"), "cancel failed")
            continue
        reply = next(r for r in replies if jid in r)
        require(events[1]["wall"] >= end - 0.001, "early result")
        print("Model follow-up after completion", f"{events[1]['wall'] - end:.3f}s")
        if case in ("broken", "restart"):
            code = "backend_crashed" if case == "broken" else "interrupted"
            require(
                job["state"] == "failed"
                and job["error"]["code"] == code
                and code in json.loads(reply)["error"]["message"],
                "failure lost",
            )
            continue
        require((job["state"], job["llm"]) == ("succeeded", "restored"), "job failed")
        if case == "pair":
            index = job["params"]["seed"]
            require(jid in replies[index], "wrong result order")
        path = Path(job["artifacts"][0]["path"])
        require(str(path) in reply and "SIMULATED" in reply and path.is_file(), "missing simulated file")
        if case == "image":
            png = path.read_bytes()
            url = "data:image/png;base64," + base64.b64encode(png).decode()
            require(
                png.startswith(b"\x89PNG\r\n\x1a\n")
                and messages[-1]["role"] == "user"
                and any(p.get("image_url", {}).get("url") == url for p in messages[-1]["content"]),
                "PNG lost",
            )
            print("Matching PNG", len(png), "bytes")
    if case == "pair":
        events = [
            r["event"] for r in rows(root / "daemon.log") if r["event"] in ("job.accepted", "job.finished")
        ]
        require(events == ["job.accepted"] * 2 + ["job.finished"] * 2, "submissions did not overlap")
        first, second = sorted(intervals)
        require(first[0] < second[0] and second[1] < first[1], "the LLM came back in between")


def scenario(root, case):
    root.mkdir()
    options = prepare(root)
    options["env"]["PYTHONDONTWRITEBYTECODE"] = "1"
    validate(root, options)

    def log(event, **fields):
        with (root / "events.jsonl").open("a") as f:
            print(json.dumps(dict(t=time.monotonic(), event=event, **fields)), file=f)

    log(
        "versions",
        oc=sp.check_output(command([], "--version"), **options, text=True, timeout=10).strip(),
        mcp=version("mcp"),
    )
    with closing(Simulated(case, root, log)) as sim, ExitStack() as stack:
        sim.http.RequestHandlerClass = Script
        sim.turns = []
        setup(root, case, sim.port, options)
        service = None if case == "offline" else stack.enter_context(daemon(root, options, log))
        with api_server(root, options, sim, log) if case == "abort" else nullcontext() as port:
            turn(root, options, sim, log, port, stack, service)
        check(root, case, options, sim.turns, log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="case", help="default all: " + ", ".join(CASES))
    parser.add_argument("--keep", action="store_true", help="retain simulated captures")
    args = parser.parse_args()
    cases = list(dict.fromkeys(args.cases or CASES))
    if set(cases) - set(CASES):
        parser.error("unknown case, see --help")
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:
        raise RuntimeError("need Linux child subreaper")
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *args: STOP.set())
    root = Path(tempfile.mkdtemp(prefix="oc-e2e-")).resolve()
    if args.keep:
        print("Simulated captures", root, flush=True)
    try:
        for case in cases:
            if STOP.is_set():
                return 1
            try:
                scenario(root / case, case)
            finally:
                require(not reap(), "forced cleanup of orphaned child")
    finally:
        if args.keep:
            for child in root.glob("*/*"):
                if child.is_dir():
                    shutil.rmtree(child)
        else:
            shutil.rmtree(root)
    return int(STOP.is_set())


if __name__ == "__main__":
    sys.exit(main())
