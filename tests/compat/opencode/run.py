"""Opt-in OpenCode stdio compatibility probes."""

import argparse
import base64
import ctypes
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess as sp
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, contextmanager, nullcontext
from importlib.metadata import version
from pathlib import Path

from report import report, rows
from simulated import HOST, Simulated

FIXTURE_VALUE = "simulated"
STOP = threading.Event()
CASES = (
    "long",
    "progress",
    "code-long",
    "code-progress",
    "refused",
    "retry2",
    "retry15",
    "noheader",
    "timeout",
    "timeout-silent",
    "sigint",
    "abort",
    "default",
    "search",
    "direct",
    "auto",
    "legacy",
    "structured",
    "structured-text",
    "error",
    "error-text",
    "image",
    "image-text",
    "png",
    "png-text",
    "code-structured",
    "code-structured-text",
    "code-error",
    "code-error-text",
    "code-image",
    "code-image-text",
    "code-timeout",
    "read-in",
    "read-out",
    "read-ask",
    "read-deny",
    "read-allow",
    "read-in-text",
    "pair",
)

HERE = Path(__file__).resolve().parent
PYTHON = str(HERE.parents[2] / ".venv/bin/python")
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="


def prepare(root):
    env = {
        "PATH": "/usr/bin:/bin",
        "OPENCODE_DISABLE_AUTOUPDATE": "1",
        "OPENCODE_DISABLE_SHARE": "1",
        "OPENCODE_DISABLE_MODELS_FETCH": "1",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1",
    }
    for key in [
        "HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "XDG_CACHE_HOME",
        "TMPDIR",
        "XDG_RUNTIME_DIR",
    ]:
        path = root / key.lower()
        path.mkdir(mode=0o700)
        env[key] = str(path)
    project = root / "project"
    project.mkdir()
    return dict(cwd=project, env=env, stdin=sp.DEVNULL)


def command(ports, *args):
    return [PYTHON, "-IB", str(HERE / "confined.py"), ",".join(map(str, ports)), *args]


def validate(root, options):
    listing = sp.check_output(command([], "debug", "paths"), **options, timeout=10, text=True)
    paths = [line.split(None, 1) for line in listing.splitlines()]
    if not {"home", "data", "cache", "state", "config", "tmp", "db"} <= {k for k, _ in paths} or not all(
        Path(p).is_absolute() and Path(p).resolve().is_relative_to(root) for _, p in paths
    ):
        raise RuntimeError("OpenCode isolation failed")
    (root / "paths.txt").write_text(listing)


def configure(root, case, port):
    peer = {"type": "local", "command": [PYTHON, "-IB", str(HERE / "stub.py"), str(root)]}
    if case not in ("default", "search") and not case.startswith("code-"):
        peer["codemode"] = False
    if case == "auto":
        peer["protocol"] = "auto"
    if case == "legacy":
        peer["protocol"] = "legacy"
    if case.removeprefix("code-").startswith("timeout"):
        peer["timeout"] = {"execution": 5000}
    model = {
        "name": "Probe",
        "modelID": "probe",
        "capabilities": {
            "tools": True,
            "input": ["text"] if case.endswith("-text") else ["text", "image"],
            "output": ["text"],
        },
        "limit": {"context": 131072, "output": 16384},
    }
    provider = {
        "name": "Simulated",
        "package": "@opencode/ai/providers/openai-compatible",
        "settings": {"baseURL": f"http://{HOST}:{port}/v1", "apiKey": FIXTURE_VALUE},
        "models": {"probe": model},
    }
    config = {"providers": {"simulated": provider}, "mcp": {"servers": {"sim": peer}}}
    if case in ("read-deny", "read-allow", "read-ask"):
        action = "external_directory"
        config["permissions"] = [
            {"action": action, "resource": "*", "effect": "ask" if case == "read-ask" else "deny"}
        ]
        if case == "read-allow":
            config["permissions"].append(
                {"action": action, "resource": str(root / "outside/*"), "effect": "allow"}
            )
    (root / "project/opencode.json").write_text(json.dumps(config))
    (root / "png.b64").write_text(PNG)
    (root / "outside").mkdir()
    for folder in ("project", "outside"):
        (root / folder / "pixel.png").write_bytes(base64.b64decode(PNG))


@contextmanager
def process(root, options, ports, flags, log, prefix=""):
    with (root / (prefix + "stdout")).open("w") as out, (root / (prefix + "stderr")).open("w") as err:
        proc = sp.Popen(command(ports, *flags), stdout=out, stderr=err, start_new_session=True, **options)
        try:
            yield proc
        finally:
            if proc.poll() is None:
                log(prefix + "terminate")
                proc.terminate()
                try:
                    proc.wait(3)
                except sp.TimeoutExpired:
                    log(prefix + "kill")
                    proc.kill()
                    proc.wait()
            log(prefix + "exit", status=proc.returncode)


def api_request(port, method, path):
    # Both sides use this literal fixture value. No real credentials or client config.
    auth = base64.b64encode(f"opencode:{FIXTURE_VALUE}".encode()).decode()
    with closing(http.client.HTTPConnection(HOST, port, timeout=3)) as conn:
        conn.request(
            method,
            path,
            body=b"{}" if method == "POST" else None,
            headers={"Authorization": "Basic " + auth, "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        response.read()
        return response.status


@contextmanager
def api_server(root, options, sim, log):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    if port < 1024 or port in (8080, 8081, 8082):
        raise ValueError("reserved API port")
    options["env"]["OPENCODE_SERVER_PASSWORD"] = FIXTURE_VALUE
    flags = ["serve", "--hostname", HOST, "--port", str(port)]
    with process(root, options, [sim.port], flags, log, "api-") as server:
        for _ in range(100):
            if server.poll() is not None or STOP.is_set():
                break
            try:
                status = api_request(port, "GET", "/api/info")
            except ConnectionRefusedError:
                time.sleep(0.05)
                continue
            log("api-ready-check", status=status)
            if status == 200:
                yield port
                # Distinguish cancellation from EOF at deliberate API shutdown.
                time.sleep(1)
                return
            # A listening socket can precede application readiness.
            time.sleep(0.1)
        raise RuntimeError("private API did not start")


def run_turn(root, case, options, sim, log, port):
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
        "--print-logs",
        "--log-level",
        "debug",
        "SIMULATED-USER",
    ]
    with process(root, options, [port or sim.port], flags, log) as proc:
        stop = time.monotonic() + (100 if case.removeprefix("code-") in ("progress", "long") else 55)
        pending = case in ("sigint", "abort")
        wire = root / "wire.jsonl"
        while proc.poll() is None:
            if STOP.is_set() or time.monotonic() >= stop:
                raise TimeoutError("interrupted or watchdog expired")
            sim.step()
            if pending and wire.exists() and '"event": "start"' in wire.read_text():
                pending = False
                time.sleep(0.5)
                if case == "sigint":
                    log("SIGINT")
                    proc.send_signal(signal.SIGINT)
                else:
                    call = next(
                        row["rpc"] for row in rows(wire) if row.get("rpc", {}).get("method") == "tools/call"
                    )
                    sid = call["params"]["_meta"]["ai.opencode/sessionID"]
                    log("interrupt")
                    status = api_request(port, "POST", f"/api/session/{sid}/interrupt")
                    log("response", status=status)
                    if status // 100 != 2:
                        raise RuntimeError(f"interrupt returned {status}")


def scenario(case, root):
    if STOP.is_set():
        return
    root.mkdir()
    options = prepare(root)
    try:
        validate(root, options)
    except Exception:
        STOP.set()
        raise

    def log(event, **fields):
        with (root / "events.jsonl").open("a") as f:
            print(json.dumps(dict(t=time.monotonic(), event=event, **fields)), file=f)

    log(
        "versions",
        oc=sp.check_output(command([], "--version"), **options, text=True, timeout=10).strip(),
        mcp=version("mcp"),
    )
    with closing(Simulated(case, root, log)) as sim:
        configure(root, case, sim.port)
        if case.startswith("read"):
            sp.run(["/usr/bin/git", "init", "-q"], **options, check=True, timeout=5)
        with api_server(root, options, sim, log) if case == "abort" else nullcontext() as port:
            run_turn(root, case, options, sim, log, port)
    return report(root, case)


def reap():
    # The runner is a Linux child subreaper. Wait for any orphaned private
    # servers and MCP peers, including ones that changed process groups.
    deadline = time.monotonic() + 3
    forced = False
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return forced
        if not pid:
            if time.monotonic() > deadline:
                for pid in Path(f"/proc/self/task/{os.getpid()}/children").read_text().split():
                    # Only unreaped children of this single-threaded runner.
                    os.kill(int(pid), signal.SIGKILL)
                    forced = True
            time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="case", help="default all: " + ", ".join(CASES))
    parser.add_argument("--keep", action="store_true", help="retain simulated captures in /tmp")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    cases = list(dict.fromkeys(args.cases or CASES))
    if set(cases) - set(CASES):
        parser.error("unknown case, see --help")
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise RuntimeError("need Linux child subreaper")
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *args: STOP.set())
    root = Path(tempfile.mkdtemp(prefix="oc-sim-", dir="/tmp"))
    started = time.monotonic()
    failed = False
    try:
        if args.keep:
            print(f"Simulated captures: {root}", flush=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            jobs = {pool.submit(scenario, case, root / case): case for case in cases}
            for job in as_completed(jobs):
                try:
                    print(jobs[job], job.result(), flush=True)
                except Exception as exc:
                    failed = True
                    print(jobs[job], "FAILED", type(exc).__name__, exc, flush=True)
    finally:
        if reap():
            print("forced cleanup of orphaned child")
            failed = True
        if args.keep:
            for child in root.glob("*/*"):
                if child.is_dir():
                    shutil.rmtree(child)
                elif child.name not in ("events.jsonl", "wire.jsonl", "paths.txt", "stdout", "stderr"):
                    child.unlink()
        else:
            shutil.rmtree(root)
    print(f"{len(cases)} simulated cases in {time.monotonic() - started:.1f}s")
    return int(failed or STOP.is_set())


if __name__ == "__main__":
    sys.exit(main())
