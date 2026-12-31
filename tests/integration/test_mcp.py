"""The MCP server as a client sees it: a child process that speaks on its pipes."""

import asyncio
import json
import signal
import subprocess
import sys

import pytest
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

from support.daemon import IMAGE

pytestmark = pytest.mark.realtime
OPENCODE_LIMITS = {"bytes": 7500, "lines": 90}  # above this the tested configuration cuts results off


@pytest.fixture(params=["auto", "legacy"])
def connect(daemon, request):
    """Both protocol generations: 2026-07-28 and the older initialize handshake."""

    def client(*options):
        program, *arguments = daemon.command("mcp", *options)
        server = StdioServerParameters(command=program, args=arguments)
        return Client(stdio_client(server, errlog=sys.stderr), mode=request.param)

    return client


def text_of(result):
    (content,) = result.content
    assert len(content.text.encode()) < OPENCODE_LIMITS["bytes"]
    assert content.text.count("\n") < OPENCODE_LIMITS["lines"]
    return content.text


async def test_tools_offer_exactly_what_works(daemon, connect):
    await daemon.start()
    async with connect() as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {
        "submit_job",
        "get_status",
        "list_backends",
        "inspect_resources",
        "get_job_status",
        "get_job_result",
        "cancel_job",
    }
    submit = tools["submit_job"].input_schema["properties"]
    assert submit["capability"]["enum"] == ["image.generate", "speech.synthesize"]
    assert submit["params"]["properties"]["width"]["type"] == "integer"
    assert submit["params"]["properties"]["seed"]["type"] == "integer", "no anyOf for small models"
    assert "image.generate needs prompt" in submit["params"]["description"]
    summary = tools["submit_job"].description
    assert "load the skill" in summary and "image-generation for image.generate." in summary
    assert "image-editing" not in summary, "nothing here can change pictures"
    assert tools["get_status"].annotations.read_only_hint
    assert not tools["submit_job"].annotations.read_only_hint


async def test_job_is_not_offered_if_no_backend_works(daemon, connect):
    rest = daemon.file.read_text().split("[[backends]]")[0]
    daemon.file.write_text(rest + '[[backends]]\nname = "music"\nkind = "music"\n')
    await daemon.start()
    async with connect() as client:
        names = {tool.name for tool in (await client.list_tools()).tools}
    assert "list_backends" in names
    assert "submit_job" not in names


async def test_submit_returns_when_file_and_llm_are_there(daemon, connect):
    await daemon.start()
    async with connect() as client:
        result = await client.call_tool("submit_job", {"capability": "image.generate", "params": IMAGE})
        assert not result.is_error
        job, text = result.structured_content, text_of(result)
        assert (job["state"], job["llm"], job["simulated"]) == ("succeeded", "restored", True)
        path = job["artifacts"][0]["path"]
        assert path in text, "clients show the model either the text or the structured content"
        assert "SIMULATED" in text

        again = await client.call_tool("get_job_result", {"job_id": job["job_id"]})
        assert again.structured_content["params"]["prompt"] == "a red fox"
        assert path in text_of(again)
        status = await client.call_tool("get_job_status", {"job_id": job["job_id"]})
        assert status.structured_content["state"] == "succeeded"


async def test_questions(daemon, connect):
    await daemon.start()
    async with connect() as client:
        for tool in ("get_status", "list_backends", "inspect_resources"):
            result = await client.call_tool(tool, {})
            assert json.loads(text_of(result)) == result.structured_content
        assert result.structured_content["gpu"]["simulated"]


async def test_mistakes_are_answers_and_not_crashes(daemon, connect):
    await daemon.start()
    async with connect() as client:
        for tool, arguments, words in (
            ("submit_job", {"capability": "image.generate", "params": {"prompt": "x", "width": 7}}, "width"),
            ("submit_job", {"capability": "image.edit", "params": {}}, "nothing here can do"),
            (
                "submit_job",
                {"capability": "music.generate", "params": {"prompt": "x"}, "backend": "music"},
                "unavailable",
            ),
            ("submit_job", {"params": {}}, "capability"),
            ("get_job_status", {"job_id": "1; rm -rf /"}, "job_id"),
            ("get_job_result", {}, "job_id"),
            ("get_status", {"x": 1}, "x"),
            ("run_shell", {"command": "id"}, "no tool"),
        ):
            result = await client.call_tool(tool, arguments)
            assert result.is_error, tool
            assert words in text_of(result)
            assert result.structured_content["error"]["code"] in ("invalid_request", "capability_unavailable")


async def test_progress_is_reported(daemon, connect):
    await daemon.start()
    seen = []

    async def progress(value, total, message):
        seen.append((value, message))

    async with connect() as client:
        call = asyncio.create_task(
            client.call_tool(
                "submit_job",
                {"capability": "image.generate", "params": IMAGE, "backend": "slow"},
                progress_callback=progress,
            )
        )
        job = await running_job(daemon)
        for _ in range(300):
            if any("step 1 of 4" in message or "executing" in message for _, message in seen):
                break
            await asyncio.sleep(0.05)
        else:
            raise AssertionError(f"nothing about the job in 15 s: {seen}")
        await client.call_tool("cancel_job", {"job_id": job["job_id"]})
        result = await call
    assert result.is_error, "the file that was asked for does not exist"
    assert result.structured_content["state"] == "cancelled"
    values = [value for value, _ in seen]
    assert values == sorted(set(values)), "MCP demands that progress increases"


async def test_two_calls_at_once(daemon, connect):
    await daemon.start()
    long = "a small blue dragon\nwith a star " + "and another one " * 20

    def call(prompt):
        return {"capability": "image.generate", "params": IMAGE | {"prompt": prompt}}

    async with connect() as client:
        results = await asyncio.gather(
            *(client.call_tool("submit_job", call(prompt)) for prompt in ("a red fox", long))
        )
    assert [r.structured_content["state"] for r in results] == ["succeeded"] * 2
    assert len({r.structured_content["job_id"] for r in results}) == 2
    fox, dragon = (text_of(result).splitlines()[1] for result in results)
    assert fox == "Asked for: a red fox", "or nobody knows which file is which"
    assert dragon.startswith("Asked for: a small blue dragon with a star and another one")
    assert dragon == f"Asked for: {results[1].structured_content['asked_for']}"
    assert dragon.endswith("…") and len(dragon) <= 111


async def test_no_wait_is_for_clients_that_live_elsewhere(daemon, connect):
    await daemon.start()
    async with connect("--no-wait") as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert "job_id at once" in tools["submit_job"].description
        result = await client.call_tool(
            "submit_job", {"capability": "image.generate", "params": IMAGE, "backend": "slow"}
        )
        job = result.structured_content
        assert job["state"] in ("queued", "running")
        assert "not finished" in text_of(result)
        done = await client.call_tool("cancel_job", {"job_id": job["job_id"]})
        assert done.structured_content["state"] == "cancelled"


async def test_daemon_that_is_not_running(daemon, connect):
    async with connect() as client:
        assert "submit_job" in {t.name for t in (await client.list_tools()).tools}
        result = await client.call_tool("get_status", {})
        assert result.is_error
        assert "ai-orchestrator daemon" in text_of(result)
        await daemon.start()
        assert not (await client.call_tool("get_status", {})).is_error, "it is found as soon as it runs"


# -- the end of a conversation, message by message ----------------------------------------


class Wire:
    """What OpenCode sends, without a library that would tidy up behind our back."""

    def __init__(self, command):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def send(self, **message):
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}).encode() + b"\n")
        self.process.stdin.flush()

    async def answer(self):
        return json.loads(await asyncio.to_thread(self.process.stdout.readline))

    async def greet(self):
        info = {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "t", "version": "1"},
        }
        self.send(id=0, method="initialize", params=info)
        assert (await self.answer())["result"]["serverInfo"]["name"] == "local-ai-orchestrator"
        self.send(method="notifications/initialized")

    def submit(self, request_id, backend="slow"):
        arguments = {"capability": "image.generate", "params": IMAGE, "backend": backend}
        self.send(id=request_id, method="tools/call", params={"name": "submit_job", "arguments": arguments})


@pytest.fixture
def wire(daemon):
    w = Wire(daemon.command("mcp"))
    with w.process:  # closes the pipes, also those that a test has closed already
        yield w
        w.process.kill()


async def running_job(daemon):
    for _ in range(300):
        if jobs := (await daemon.ask("get_status"))["jobs"]:
            return await daemon.reach(await daemon.ask("get_job", job_id=jobs[0]["job_id"]), "executing")
        await asyncio.sleep(0.02)
    raise AssertionError("no job arrived")


async def test_interrupted_turn_cancels_the_job(daemon, wire):
    """The user pressed Esc. OpenCode sends this notification and expects no answer."""
    await daemon.start()
    await wire.greet()
    wire.submit(1)
    job = await running_job(daemon)
    wire.send(method="notifications/cancelled", params={"requestId": 1, "reason": "AbortError"})
    job = await daemon.finish(job)
    assert (job["state"], job["llm"]) == ("cancelled", "restored")

    wire.submit(2, backend="fast")
    answer = await wire.answer()
    assert (answer["id"], answer["result"]["structuredContent"]["state"]) == (2, "succeeded")


async def test_cancellation_directly_followed_by_the_end(daemon, wire):
    """What Ctrl-C in OpenCode looks like: 30 ms after the notification the pipe is closed."""
    await daemon.start()
    await wire.greet()
    wire.submit(1)
    job = await running_job(daemon)
    wire.send(method="notifications/cancelled", params={"requestId": 1})
    wire.process.stdin.close()
    assert (await daemon.finish(job))["state"] == "cancelled"
    assert await asyncio.to_thread(wire.process.wait, 10) == 0


async def test_cancellation_that_overtakes_the_submission(daemon, wire):
    await daemon.start()
    await wire.greet()
    wire.submit(1)
    wire.send(method="notifications/cancelled", params={"requestId": 1})
    wire.send(id=2, method="tools/call", params={"name": "get_status", "arguments": {}})
    assert (await wire.answer())["id"] == 2
    wire.process.stdin.close()  # it only ends when it knows what became of the submission
    assert await asyncio.to_thread(wire.process.wait, 10) == 0
    for job in (await daemon.ask("list_jobs"))["jobs"]:
        assert (await daemon.finish(job))["state"] == "cancelled"


@pytest.mark.parametrize("ending", ["closed pipe", "SIGKILL"])
async def test_job_survives_a_client_that_goes_away(daemon, wire, ending):
    """T3 was closed or has crashed. The file is still wanted, and the LLM must come back."""
    await daemon.start()
    await wire.greet()
    wire.submit(1)
    job = await running_job(daemon)
    if ending == "SIGKILL":
        wire.process.send_signal(signal.SIGKILL)
    else:
        wire.process.stdin.close()
    await asyncio.to_thread(wire.process.wait, 10)
    await asyncio.sleep(0.3)
    assert (await daemon.ask("get_job", job_id=job["job_id"]))["state"] == "running"


async def test_daemon_restart_during_a_call_gives_a_definite_answer(daemon, wire):
    await daemon.start()
    await wire.greet()
    wire.submit(1)
    await running_job(daemon)
    await daemon.stop(signal.SIGKILL)
    await daemon.start()
    result = (await wire.answer())["result"]
    assert result["structuredContent"]["error"]["code"] == "interrupted"
    assert "interrupted" in result["content"][0]["text"]
