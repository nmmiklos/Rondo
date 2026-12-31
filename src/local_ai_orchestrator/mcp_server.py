"""The MCP face of the daemon: a thin, stateless adapter on stdin and stdout.

``submit_job`` returns only when the job has ended and the LLM is loaded again. This is
not a convenience: the model that calls the tool is the one that gets unloaded, so an
early answer would make the client talk to a model that is not there.

How the installed OpenCode treats such a server was measured, see
docs/opencode-compatibility.md. Two results shape this file. Depending on the client's
settings the model sees either the text or the structured content, never both, so each
of them is complete. And an interrupted turn arrives as ``notifications/cancelled``,
while a client that merely goes away closes the pipe; only the first cancels the job.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from local_ai_orchestrator import __version__, ipc
from local_ai_orchestrator.api import MAX_WAIT_S
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError, describe_exception
from local_ai_orchestrator.logs import Log

log = Log(__name__)
_HEARTBEAT_S = 2.0
_DAEMON_RESTART_S = 30.0
_JOB_ID = {
    "type": "object",
    "properties": {"job_id": {"type": "string", "description": "As returned by submit_job."}},
    "required": ["job_id"],
    "additionalProperties": False,
}
_NOTHING = {"type": "object", "properties": {}, "additionalProperties": False}
_INSTRUCTIONS = (
    "Creates images, speech and other files with specialised models on this computer. "
    "Results marked as simulated are test data; say so when you present them."
)
# The skills in examples/skills. A model that sees both a skill and the tool it is about was seen
# to go straight for the tool, so the tool has to send it back.
_SKILLS = {
    "image.generate": "image-generation",
    "image.edit": "image-editing",
    "music.generate": "music-generation",
}


class Adapter:
    def __init__(self, socket: Path, *, wait: bool = True) -> None:
        self._socket = socket
        self._wait = wait
        # Never tidied up: the SDK stops the handler of a cancelled request before anybody
        # here sees the cancellation, so the handler's end is no reason to forget its job.
        self._jobs: dict[types.RequestId, str] = {}
        self._cancelled: set[types.RequestId] = set()
        self._background: set[asyncio.Task[Any]] = set()

    async def _ask(self, method: str, /, **params: Any) -> dict[str, Any]:
        return await ipc.call(self._socket, method, params, timeout_s=MAX_WAIT_S + 30)

    def _detach[T](self, work: Coroutine[Any, Any, T]) -> asyncio.Task[T]:
        """Run ``work`` so that it survives the cancellation of the request it belongs to."""
        task = asyncio.create_task(work)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    async def finish(self) -> None:
        """The client is gone. Let a cancellation it sent just before still get through, even if
        the daemon has not answered the submission yet that it belongs to."""
        while self._background:
            await asyncio.wait(self._background)  # not for ever: every call has its own time limit

    # -- tools --------------------------------------------------------------------------

    async def list_tools(self, ctx: Any, params: Any) -> types.ListToolsResult:
        try:
            usable = (await self._ask("list_backends"))["usable_capabilities"]
        except OrchestratorError:
            usable = None  # not running yet; calling a tool explains what to do about it
        tools = [
            _tool("get_status", "Is the orchestrator working, what is running, is the LLM loaded?", _NOTHING),
            _tool(
                "list_backends",
                "List the AI backends, what each can do and whether it is available.",
                _NOTHING,
            ),
            _tool("inspect_resources", "Show GPU memory and RAM: total, in use, and who uses it.", _NOTHING),
            _tool("get_job_status", "Show the state and progress of a job.", _JOB_ID),
            _tool("get_job_result", "Show the files and other results of a finished job.", _JOB_ID),
            _tool(
                "cancel_job", "Cancel a job. Returns when everything is back in place.", _JOB_ID, writes=True
            ),
        ]
        if usable != {}:  # offering a tool that can only fail would be a promise we cannot keep
            tools.insert(
                0, _tool("submit_job", self._submit_summary(usable), _submit_schema(usable), writes=True)
            )
        return types.ListToolsResult(tools=tools)

    def _submit_summary(self, usable: dict[str, Any] | None) -> str:
        what = f"Available now: {', '.join(usable)}. " if usable else ""
        if skills := [f"{_SKILLS[name]} for {name}" for name in usable or () if name in _SKILLS]:
            what += (
                "Before you call this, load the skill that tells how to write the prompt, if it is in "
                f"your list of skills: {', '.join(skills)}. "
            )
        if self._wait:
            how = (
                "Returns when the file is ready, which can take minutes. If the job needs the GPU, you are "
                "unloaded meanwhile and loaded again afterwards. One call makes one file; do not repeat it. "
                "If several files are wanted, make all the calls in the same answer: then you are usually "
                "unloaded only once."
            )
        else:
            how = "Returns a job_id at once; ask get_job_result for the outcome."
        return f"Let a specialised local model create a file, for example an image. {what}{how}"

    async def call_tool(self, ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        arguments = params.arguments or {}
        try:
            match params.name:
                case "submit_job":
                    job = await self._submit(ctx, arguments)
                    did_not_work = job["state"] in ("failed", "cancelled")
                    return _reply(_job_text(job), _job_summary(job), is_error=did_not_work)
                case "get_job_status":
                    job = await self._ask("get_job", **arguments)
                    return _reply(_job_text(job), _job_summary(job))
                case "get_job_result":
                    job = await self._ask("get_job", **arguments)
                    return _reply(_job_text(job), {**_job_summary(job), "params": job["params"]})
                case "cancel_job":
                    await self._ask("cancel_job", **arguments)
                    job = await self._until_finished(ctx, await self._ask("get_job", **arguments))
                    return _reply(_job_text(job), _job_summary(job))
                case "get_status":
                    result = await self._ask("get_status", **arguments)
                case "inspect_resources":
                    result = await self._ask("inspect_resources", **arguments)
                case "list_backends":
                    result = await self._ask("list_backends", **arguments)
                    # The schemas are part of submit_job already and would only cost context here.
                    result["usable_capabilities"] = {
                        name: entry["backends"] for name, entry in result["usable_capabilities"].items()
                    }
                case unknown:
                    error = OrchestratorError(ErrorCode.INVALID_REQUEST, f"there is no tool {unknown!r}")
                    return _failure(error)
            return _reply(json.dumps(result, ensure_ascii=False), result)
        except Exception as exc:  # the model can only react to what it gets to read
            error = describe_exception(exc)
            if error.code is ErrorCode.INTERNAL:
                log.exception("mcp.internal_error", tool=params.name)
            return _failure(error)

    async def _submit(self, ctx: Any, arguments: dict[str, Any]) -> dict[str, Any]:
        request_id = ctx.request_id

        async def create() -> dict[str, Any]:
            job = await self._ask("submit_job", **arguments)
            self._jobs[request_id] = job["job_id"]
            if request_id in self._cancelled:  # while the job was being created
                await self._ask("cancel_job", job_id=job["job_id"])
            return job

        job = await asyncio.shield(self._detach(create()))
        return await self._until_finished(ctx, job) if self._wait else job

    async def _until_finished(self, ctx: Any, job: dict[str, Any]) -> dict[str, Any]:
        started = last_contact = time.monotonic()
        last_report = started - 1
        while job["state"] in ("queued", "running"):
            now = time.monotonic()
            if now - last_report >= 1:  # progress has to increase, and nobody reads any faster
                last_report = now
                note = f"{job['stage']} {job.get('message', '')}".rstrip()
                await ctx.session.report_progress(round(now - started, 1), None, note)
            try:
                job = await self._ask(
                    "wait_job", job_id=job["job_id"], revision=job["revision"], timeout_s=_HEARTBEAT_S
                )
                last_contact = time.monotonic()
            except OrchestratorError as exc:
                # A daemon that comes back within seconds knows what became of the job.
                out_of_patience = time.monotonic() - last_contact > _DAEMON_RESTART_S
                if exc.code is not ErrorCode.DAEMON_UNAVAILABLE or out_of_patience:
                    raise
                await asyncio.sleep(1)
        return job

    async def notice_cancellation(self, ctx: Any, call_next: Any) -> Any:
        """Middleware. The SDK stops the waiting handler by itself, but the job is elsewhere."""
        if ctx.method == "notifications/cancelled":
            request_id = (ctx.params or {}).get("requestId")
            if isinstance(request_id, str | int):
                self._cancelled.add(request_id)
                if job_id := self._jobs.get(request_id):
                    self._detach(self._ask("cancel_job", job_id=job_id))
        return await call_next(ctx)


async def serve(socket: Path, *, wait: bool) -> None:
    adapter = Adapter(socket, wait=wait)
    server: Server[Any] = Server(
        "local-ai-orchestrator",
        version=__version__,
        instructions=_INSTRUCTIONS,
        on_list_tools=adapter.list_tools,
        on_call_tool=adapter.call_tool,
    )
    server.middleware.append(adapter.notice_cancellation)
    async with stdio_server() as (incoming, outgoing):
        await server.run(incoming, outgoing, server.create_initialization_options())
    await adapter.finish()


# -- what the model gets to read ----------------------------------------------------------


def _tool(name: str, description: str, schema: dict[str, Any], *, writes: bool = False) -> types.Tool:
    hints = types.ToolAnnotations(read_only_hint=not writes, destructive_hint=False, open_world_hint=False)
    return types.Tool(name=name, description=description, input_schema=schema, annotations=hints)


def _submit_schema(usable: dict[str, Any] | None) -> dict[str, Any]:
    """One flat list of parameters. Small models cope with that much better than with
    alternatives, and the daemon checks exactly what each capability accepts anyway."""
    capability: dict[str, Any] = {"type": "string", "description": "What to do."}
    params: dict[str, Any] = {"type": "object", "description": "Call list_backends first."}
    if usable:
        capability["enum"] = list(usable)
        properties: dict[str, Any] = {}
        rules = []
        for name, entry in usable.items():
            schema = entry["params_schema"]
            required = schema.get("required", [])
            optional = [p for p in schema["properties"] if p not in required]
            rules.append(f"{name} needs {', '.join(required)} and accepts {', '.join(optional)}.")
            for parameter, spec in schema["properties"].items():
                properties.setdefault(parameter, _simplified(spec))
        params = {"type": "object", "description": " ".join(rules), "properties": properties}
    backend = {"type": "string", "description": "Leave out to use the best available backend."}
    return {
        "type": "object",
        "properties": {"capability": capability, "params": params, "backend": backend},
        "required": ["capability", "params"],
        "additionalProperties": False,
    }


def _simplified(spec: dict[str, Any]) -> dict[str, Any]:
    """``anyOf [integer, null]`` becomes ``integer``: an optional parameter can be left out."""
    out = {k: v for k, v in spec.items() if k not in ("title", "anyOf") and v is not None}
    for variant in spec.get("anyOf", []):
        if variant.get("type") != "null":
            out |= variant
            break
    return out


def _asked_for(job: dict[str, Any]) -> str:
    """How a model that has asked for several files knows which one this is."""
    params = job["params"]
    text = " ".join((params.get("prompt") or params.get("text") or "").split())
    return text if len(text) <= 100 else text[:99] + "…"


def _job_summary(job: dict[str, Any]) -> dict[str, Any]:
    kept = {k: v for k, v in job.items() if k not in ("params", "revision")}
    return kept | {"asked_for": _asked_for(job)}


def _job_text(job: dict[str, Any]) -> str:
    state, stage = job["state"], job["stage"]
    lines = [f"Job {job['job_id']} ({job['capability']} on {job['backend']}): {state}"]
    if asked := _asked_for(job):
        lines.append(f"Asked for: {asked}")
    if state in ("queued", "running"):
        lines.append(f"Now: {stage} {job.get('message', '')}".rstrip())
        lines.append("It is not finished. Ask again later.")
    if job["simulated"]:
        lines.append("SIMULATED: the output is test data from a mock backend, not a real result.")
    for artifact in job.get("artifacts", []):
        facts = ", ".join(f"{k} {v}" for k, v in artifact["details"].items())
        lines.append(f"File: {artifact['path']} ({artifact['media_type']}, {facts})")
        if artifact["media_type"].startswith("image/"):
            lines.append("If you have to look at it yourself, open this path with your file reading tool.")
    if output := job.get("output"):
        lines.append(f"Output: {json.dumps(output, ensure_ascii=False)}")
    if error := job.get("error"):
        lines.append(_error_text(error))
    lines += [f"Warning: {warning}" for warning in job.get("warnings", [])]
    return "\n".join(lines)


def _error_text(error: dict[str, Any]) -> str:
    text = f"Error {error['code']}: {error['message']}"
    if details := {k: v for k, v in error.get("details", {}).items() if k != "schema"}:
        text += f"\nDetails: {json.dumps(details, ensure_ascii=False)}"
    return f"{text}\nHint: {error['hint']}" if error.get("hint") else text


def _reply(text: str, data: dict[str, Any], *, is_error: bool = False) -> types.CallToolResult:
    content: list[types.ContentBlock] = [types.TextContent(text=text)]
    return types.CallToolResult(content=content, structured_content=data, is_error=is_error)


def _failure(error: OrchestratorError) -> types.CallToolResult:
    data = error.to_dict()
    return _reply(_error_text(data), {"error": data}, is_error=True)
