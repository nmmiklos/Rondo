"""Parts of the MCP adapter that need more patience than a test with a real daemon has."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

from local_ai_orchestrator.mcp_server import Adapter


async def test_arguments_may_have_any_name(monkeypatch):
    asked = []

    async def call(socket, method, params, *, timeout_s):
        asked.append((method, params))
        return {}

    monkeypatch.setattr("local_ai_orchestrator.mcp_server.ipc.call", call)
    question = SimpleNamespace(name="get_status", arguments={"self": 1, "method": "x"})
    await Adapter(Path("/no/such/socket")).call_tool(None, question)
    assert asked == [("get_status", {"self": 1, "method": "x"})]


async def test_cancellation_of_something_that_cannot_be_a_request():
    async def call_next(_):
        return "next"

    strange = SimpleNamespace(method="notifications/cancelled", params={"requestId": {"a": 1}})
    assert await Adapter(Path("/no/such/socket")).notice_cancellation(strange, call_next) == "next"


async def test_cancellation_gets_through_however_long_the_submission_takes():
    """The user pressed Esc and closed OpenCode before the daemon had answered."""
    adapter = Adapter(Path("/no/such/socket"))
    asked = []

    async def ask(method, **params):
        await asyncio.sleep(60)
        asked.append((method, params.get("job_id")))
        return {"job_id": "job-1", "state": "queued"}

    async def call_next(_):
        return None

    adapter._ask = ask
    submit = SimpleNamespace(name="submit_job", arguments={"capability": "image.generate", "params": {}})
    call = asyncio.create_task(adapter.call_tool(SimpleNamespace(request_id=1), submit))
    await asyncio.sleep(1)
    cancelled = SimpleNamespace(method="notifications/cancelled", params={"requestId": 1})
    await adapter.notice_cancellation(cancelled, call_next)
    call.cancel()  # what the SDK does next
    await adapter.finish()
    assert asked == [("submit_job", None), ("cancel_job", "job-1")]
