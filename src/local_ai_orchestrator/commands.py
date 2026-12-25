"""What the subcommands do. Everything a daemon answers is printed as JSON."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import sys
import tempfile
from collections.abc import Coroutine
from datetime import datetime
from pathlib import Path
from typing import Any, NoReturn

from local_ai_orchestrator import config as configuration
from local_ai_orchestrator import ipc, logs
from local_ai_orchestrator.api import MAX_WAIT_S
from local_ai_orchestrator.config import Config
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.orchestrator import Orchestrator, paths_for


def run(args: argparse.Namespace) -> int:
    if args.command == "demo":
        return asyncio.run(_demo())
    config = configuration.load(args.config)
    match args.command:
        case "check":
            _show(config.model_dump(mode="json"))
            return 0
        case "daemon":
            from local_ai_orchestrator.daemon import serve

            logs.configure(config.log_level)
            asyncio.run(_leave_after(serve(config)))
        case "try":
            from local_ai_orchestrator import trial

            asyncio.run(_leave_after(trial.run(config, _params(args.params), args.backend)))
        case "mcp":
            return _mcp(config, wait=not args.no_wait)
    return asyncio.run(_ask(args, paths_for(config).socket))


async def _leave_after(work: Coroutine[Any, Any, bool]) -> NoReturn:
    """A normal exit would wait for threads that still talk to the LLM server or to a driver, and for tasks of
    a backend that ignores being stopped. What matters is done, or in the journal for the next start."""
    try:
        code = 0 if await work else 1
    except OrchestratorError as exc:
        code = explain(exc)
    with contextlib.suppress(OSError, ValueError):  # nobody may be left to read it
        sys.stderr.flush()
    os._exit(code)


def explain(error: OrchestratorError) -> int:
    """To whoever is at the terminal, if there still is somebody. Returns the exit code."""
    with contextlib.suppress(OSError, ValueError):
        print(f"error: {error.message}", file=sys.stderr)
        if error.hint:
            print(f"hint: {error.hint}", file=sys.stderr)
    return 3 if error.code is ErrorCode.DAEMON_UNAVAILABLE else 2


def _mcp(config: Config, *, wait: bool) -> int:
    try:
        from local_ai_orchestrator import mcp_server
    except ModuleNotFoundError as exc:
        raise OrchestratorError(
            ErrorCode.INVALID_CONFIG,
            f"the MCP server needs an optional package ({exc.name} is missing)",
            hint="Install it with: pip install 'local-ai-orchestrator[mcp]'",
        ) from None
    logs.configure(config.log_level)
    asyncio.run(mcp_server.serve(paths_for(config).socket, wait=wait))
    return 0


async def _ask(args: argparse.Namespace, socket: Path) -> int:
    async def ask(method: str, **params: Any) -> dict[str, Any]:
        return await ipc.call(socket, method, params, timeout_s=MAX_WAIT_S + 30)

    match args.command:
        case "status":
            _show(await ask("get_status"))
        case "backends":
            _show(await ask("list_backends"))
        case "resources":
            _show(await ask("inspect_resources"))
        case "plan":
            _show(
                await ask(
                    "plan_job", capability=args.capability, params=_params(args.params), backend=args.backend
                )
            )
        case "submit":
            job = await ask(
                "submit_job", capability=args.capability, params=_params(args.params), backend=args.backend
            )
            if not args.no_wait:
                job = await _follow(ask, job)
            _show(job)
            return 0 if job["state"] in ("succeeded", "queued", "running") else 1
        case "jobs":
            _show(await ask("list_jobs", limit=args.limit))
        case "job":
            _show(await ask("get_job", job_id=args.job_id))
        case "cancel":
            await ask("cancel_job", job_id=args.job_id)
            _show(await _follow(ask, await ask("get_job", job_id=args.job_id)))
        case "journal":
            if args.transition_id:
                _show(_with_clock_times(await ask("get_transition", transition_id=args.transition_id)))
            else:
                _show(_with_clock_times(await ask("list_transitions", limit=args.limit)))
        case "recover":
            recovery = await ask("recover", dismiss=args.dismiss)
            while recovery["state"] in ("starting", "retrying"):
                await asyncio.sleep(1)
                recovery = (await ask("get_status"))["recovery"]
            _show(recovery)
            return 0 if recovery["state"] == "ok" else 1
    return 0


async def _follow(ask: Any, job: dict[str, Any]) -> dict[str, Any]:
    """Report the steps on stderr. Ctrl-C cancels the job, but still waits for the LLM to return."""
    loop = asyncio.get_running_loop()
    background: set[asyncio.Task[Any]] = set()

    def on_interrupt() -> None:
        print("cancelling; press Ctrl-C again to stop watching", file=sys.stderr)
        loop.remove_signal_handler(signal.SIGINT)
        background.add(asyncio.create_task(ask("cancel_job", job_id=job["job_id"])))

    loop.add_signal_handler(signal.SIGINT, on_interrupt)
    try:
        while job["state"] in ("queued", "running"):
            print(f"{job['job_id']}: {job['stage']} {job.get('message', '')}".rstrip(), file=sys.stderr)
            job = await ask("wait_job", job_id=job["job_id"], revision=job["revision"])
    finally:
        loop.remove_signal_handler(signal.SIGINT)
    return job


def _params(pairs: list[str]) -> dict[str, str]:
    """Values stay text; the parameter model turns them into numbers where it wants numbers."""
    out = {}
    for pair in pairs:
        name, separator, value = pair.partition("=")
        if not separator:
            raise OrchestratorError(ErrorCode.INVALID_REQUEST, f"expected NAME=VALUE, got {pair!r}")
        out[name] = value
    return out


def _with_clock_times(journal: Any) -> Any:
    """The journal counts seconds since 1970, which nobody can read."""
    if isinstance(journal, list):
        return [_with_clock_times(part) for part in journal]
    if not isinstance(journal, dict):
        return journal
    out = {name: _with_clock_times(value) for name, value in journal.items()}
    for name in ("at", "started_at", "updated_at"):
        with contextlib.suppress(KeyError, TypeError, ValueError, OverflowError, OSError):
            moment = datetime.fromtimestamp(journal[name]).astimezone()
            out[name] = moment.isoformat(sep=" ", timespec="milliseconds")
    return out


def _show(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


async def _demo() -> int:
    """An image, speech, and a backend that crashes, each with every journalled step."""
    logs.configure("error")
    with tempfile.TemporaryDirectory(prefix="ai-orchestrator-demo-") as directory:
        config = configuration.parse(
            {
                "paths": {
                    name: f"{directory}/{name}" for name in ("state_dir", "runtime_dir", "artifact_dir")
                },
                "retries": {"backend_start_attempts": 1},
                "backends": [
                    {"name": "mock-image", "kind": "mock-image"},
                    {"name": "crashing-image", "kind": "mock-image", "options": {"fault": "crash"}},
                    {"name": "mock-speech", "kind": "mock-speech"},
                ],
            }
        )
        orchestrator = Orchestrator(config)
        await orchestrator.start()
        print("Everything here is simulated: no real GPU, LLM or service is involved.")
        for title, capability, params, backend in (
            ("An image. The LLM has to make room", "image.generate", {"prompt": "demo"}, "mock-image"),
            ("Speech runs on the CPU. The LLM stays", "speech.synthesize", {"text": "Szia!"}, "mock-speech"),
            (
                "A backend that crashes. The LLM comes back",
                "image.generate",
                {"prompt": "demo"},
                "crashing-image",
            ),
        ):
            job = orchestrator.scheduler.submit(capability, params, backend)
            job = await orchestrator.scheduler.wait(job.id, timeout_s=60)
            print(f"\n{title}\n  result: {job.state}, LLM: {job.llm}")
            if job.error:
                print(f"  error: {job.error['message']}")
            for artifact in job.artifacts:
                print(f"  file: {Path(artifact.path).name}, {artifact.bytes} bytes, {artifact.details}")
            for entry in orchestrator.transition(job.id)["entries"]:
                print(f"    {entry.get('state') or '  - ' + entry['note']}")
        await orchestrator.close()
    return 0
