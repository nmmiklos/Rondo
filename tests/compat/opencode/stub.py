"""Simulated MCP peer. Log both directions around the SDK's stdio transport."""

import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path

import anyio
import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

root = Path(sys.argv[1])
trace = os.open(root / "wire.jsonl", os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)


def log(event, **fields):
    row = dict(t=time.monotonic(), pid=os.getpid(), event=event, **fields)
    os.write(trace, (json.dumps(row) + "\n").encode())


def on_signal(signum, frame):
    log("signal", name=signal.Signals(signum).name)
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


class Input:
    async def __aiter__(self):
        async for line in anyio.wrap_file(sys.stdin):
            log("in", rpc=json.loads(line))
            yield line
        log("EOF")


class Output:
    async def write(self, line):
        log("out", rpc=json.loads(line))
        sys.stdout.write(line)

    async def flush(self):
        sys.stdout.flush()


async def tools(ctx, params):
    return types.ListToolsResult(
        tools=[
            types.Tool(
                name="probe",
                description="Simulated orchestrator probe.",
                input_schema={
                    "type": "object",
                    "properties": {"job": {"type": "string"}},
                    "required": ["job"],
                    "additionalProperties": False,
                },
            )
        ]
    )


async def call(ctx, params):
    job = params.arguments["job"]
    log("start", job=job)
    try:
        if job in ("long", "progress", "timeout", "timeout-silent", "interrupt"):
            interval = {"progress": 5, "timeout": 2}.get(job, 75)
            for elapsed in range(interval, 75, interval):
                await asyncio.sleep(interval)
                await ctx.session.report_progress(elapsed, 75, "tick")
            await asyncio.sleep(75 % interval or interval)
        elif job.startswith("pair"):
            await asyncio.sleep(2)
        content = [types.TextContent(text="TEXT-" + job)]
        if job == "png":
            content.clear()
        if job in ("image", "png"):
            content.append(types.ImageContent(data=(root / "png.b64").read_text(), mime_type="image/png"))
        return types.CallToolResult(
            content=content,
            is_error=job == "error",
            structured_content={"onlyHere": "STRUCTURED"} if job == "structured" else None,
        )
    except asyncio.CancelledError:
        log("cancelled", job=job)
        raise
    finally:
        log("end", job=job)


async def main():
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(sig, on_signal)
    log("ready")
    server = Server("simulated", version="1", on_list_tools=tools, on_call_tool=call)
    async with stdio_server(Input(), Output()) as (incoming, outgoing):
        await server.run(incoming, outgoing, server.create_initialization_options())
    log("exit")


asyncio.run(main())
