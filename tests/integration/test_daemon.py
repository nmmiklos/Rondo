"""The daemon and the command line, as separate processes."""

import asyncio
import gc
import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time

import pytest

from fakes.pytorch import gone
from local_ai_orchestrator import ipc
from local_ai_orchestrator.backends.process import owned_processes
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.journal import UNLOADED, Journal, TransitionState
from support.daemon import Daemon

pytestmark = pytest.mark.realtime


async def test_job_from_the_command_line(daemon):
    await daemon.start()
    done = daemon.cli("submit", "image.generate", "prompt=a red fox", "width=256", "height=256", "seed=7")
    job = json.loads(done.stdout)
    assert done.returncode == 0
    assert (job["state"], job["llm"], job["backend"]) == ("succeeded", "restored", "fast")
    assert job["params"]["seed"] == 7
    assert "restoring_services" in done.stderr or "releasing_services" in done.stderr

    assert json.loads(daemon.cli("job", job["job_id"]).stdout) == job
    assert json.loads(daemon.cli("jobs").stdout)["jobs"][0]["job_id"] == job["job_id"]
    steps = json.loads(daemon.cli("journal", job["job_id"]).stdout)["entries"]
    assert steps[-1]["state"] == "completed"
    latest = json.loads(daemon.cli("journal").stdout)["transitions"][0]
    assert latest["finished"]
    assert steps[-1]["at"] == latest["updated_at"]
    assert latest["started_at"][:16] == job["created_at"][:16].replace("T", " "), "a time to read"
    assert await daemon.stop() == 0


async def test_questions_from_the_command_line(daemon):
    await daemon.start()
    status = json.loads(daemon.cli("status").stdout)
    assert (status["mode"], status["jobs"]) == ("dry-run", [])
    assert status["services"]["llm"]["loaded"] and status["services"]["llm"]["simulated"]
    backends = json.loads(daemon.cli("backends").stdout)
    assert {b["name"]: b["availability"] for b in backends["backends"]}["music"] == "unavailable"
    assert set(backends["usable_capabilities"]) == {"image.generate", "speech.synthesize"}
    assert json.loads(daemon.cli("resources").stdout)["gpu"]["lease"] is None
    plan = json.loads(daemon.cli("plan", "image.generate", "prompt=x").stdout)
    assert plan["services_to_unload"] == ["llm"]
    recovery = daemon.cli("recover")
    assert (recovery.returncode, json.loads(recovery.stdout)["state"]) == (0, "ok")
    assert json.loads(daemon.cli("jobs").stdout) == {"jobs": []}


async def test_mistakes_on_the_command_line(daemon):
    await daemon.start()
    for arguments, words in (
        (("submit", "video.generate"), "unknown capability"),
        (("submit", "music.generate", "prompt=x"), "nothing here can do"),
        (("submit", "image.generate", "prompt"), "expected NAME=VALUE"),
        (("submit", "image.generate", "prompt=x", "width=3"), "width"),
        (("job", "../../etc/passwd"), "job_id"),
        (("job", "job-20260101-000000-abcdef"), "there is no job"),
        (("daemon",), "another orchestrator"),
    ):
        done = daemon.cli(*arguments)
        assert done.returncode == 2, arguments
        assert words in done.stderr
        assert "Traceback" not in done.stderr


@pytest.mark.parametrize(("backend", "code", "state"), [("fast", 0, "succeeded"), ("crashing", 1, "failed")])
async def test_exit_code_tells_how_the_job_ended(tmp_path, backend, code, state):
    crashing = '[[backends]]\nname = "crashing"\nkind = "mock-image"\noptions = { fault = "crash" }\n'
    daemon = Daemon(tmp_path, extra=crashing)
    try:
        await daemon.start()
        arguments = ("submit", "image.generate", "prompt=x", "width=256", "--backend", backend)
        done = await asyncio.to_thread(daemon.cli, *arguments)
    finally:
        daemon.clean_up()
    assert (done.returncode, json.loads(done.stdout)["state"]) == (code, state)


async def test_cancelling_waits_until_the_llm_is_back(daemon):
    await daemon.start()
    job = await daemon.submit()
    done = await asyncio.to_thread(daemon.cli, "cancel", job["job_id"])
    assert json.loads(done.stdout)["state"] == "cancelled"
    assert (await daemon.ask("get_status"))["services"]["llm"]["loaded"]


def test_without_a_daemon(daemon):
    done = daemon.cli("status")
    assert done.returncode == 3
    assert "ai-orchestrator daemon" in done.stderr


def test_commands_that_need_no_daemon(daemon):
    demo = daemon.cli("demo")
    assert demo.returncode == 0, demo.stderr
    assert "LLM: restored" in demo.stdout
    assert json.loads(daemon.cli("check").stdout)["mode"] == "dry-run"
    daemon.file.write_text("mode = 'nonsense'")
    broken = daemon.cli("check")
    assert (broken.returncode, "mode" in broken.stderr) == (2, True)


async def test_sigterm_cancels_the_job_and_brings_the_llm_back_first(daemon):
    await daemon.start()
    job = await daemon.reach(await daemon.submit(), "executing")
    waiting = asyncio.create_task(daemon.finish(job))
    await asyncio.sleep(0.1)
    assert await daemon.stop() == 0

    last = await waiting
    assert (last["state"], last["llm"]) == ("cancelled", "restored"), "even the waiting client is told"
    assert not daemon.paths.socket.exists()
    assert daemon.events()[-1] == "daemon.stopped"
    await daemon.start()
    assert (await daemon.ask("get_job", job_id=job["job_id"]))["state"] == "cancelled"


async def test_sigterm_during_the_start_lets_the_recovery_finish(daemon):
    """The last run was killed while it had an LLM unloaded, and this one is loading it."""
    second_llm = """
        [gpu]
        mock_total_mib = 40000
        [[services]]
        name = "second"
        kind = "mock"
        expected_vram_mib = 15000
    """
    daemon.file.write_text(daemon.file.read_text() + textwrap.dedent(second_llm))
    daemon.paths.create()
    journal = Journal(daemon.paths.journal_dir)
    interrupted = journal.begin("job-20260101-000000-abcdef", backend="fast")
    interrupted.record(TransitionState.RELEASING_SERVICES, services=["second"])
    interrupted.note("service released", service="second", result=UNLOADED)

    daemon.launch()
    for _ in range(1000):
        if "recovery.interrupted_transition" in daemon.log():
            break
        await asyncio.sleep(0.01)
    assert await daemon.stop() == 0
    assert journal.load(interrupted.id).llm == "restored"
    assert "service restored" in daemon.log()


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT])
async def test_stopped_while_it_looks_for_the_card(daemon, pytorch, number):
    """Loading PyTorch for the first time can take a minute, and nothing has begun yet."""
    torch = pytorch(import_hangs="deaf")
    simulated = daemon.file.read_text().partition("[[services]]")[0]
    probe = f'[gpu]\nprobe = "torch"\npython = "{torch.python}"\n'
    daemon.file.write_text(f'mode = "live"\nservices = []\nbackends = []\n{simulated}\n{probe}')
    daemon.launch()
    while not torch.loaded:
        assert daemon.process.poll() is None, daemon.log()
        await asyncio.sleep(0.02)
    began = time.monotonic()
    assert await daemon.stop(number) == 1, "what the last run may have left is not done"
    assert time.monotonic() - began < 10
    assert daemon.events() == ["daemon.stopping", "daemon.stopped"]
    assert gone(*torch.loaded)


async def test_second_signal_ends_it_at_once_and_the_next_start_cleans_up(daemon):
    await daemon.start()
    job = await daemon.submit("stubborn", params={"prompt": "x", "width": 2048, "height": 2048})
    await daemon.reach(job, "executing")
    assert await daemon.stop(signal.SIGTERM, signal.SIGTERM) == 128 + signal.SIGTERM
    for _ in range(100):
        if not owned_processes(job["job_id"]):
            break
        await asyncio.sleep(0.02)
    assert owned_processes(job["job_id"]) == []

    await daemon.start()
    assert "recovery.interrupted_transition" in daemon.events()
    job = await daemon.ask("get_job", job_id=job["job_id"])
    assert job["error"]["code"] == "interrupted"
    assert (await daemon.ask("list_transitions"))["transitions"][0]["finished"]


async def test_client_that_does_not_read_its_answers_cannot_delay_the_end(daemon):
    await daemon.start()
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(str(daemon.paths.socket))
        client.sendall(b'{"id": 1, "method": "list_backends"}\n' * 1000)
        await asyncio.sleep(0.5)
        before = time.monotonic()
        assert await daemon.stop() == 0
        assert time.monotonic() - before < 5


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
@pytest.mark.parametrize("ticks", range(6))
async def test_connection_at_the_last_moment_cannot_delay_the_end(socket_path, ticks):
    """It exists before its handler does, so there is a moment when nobody knows about it."""
    server = ipc.IpcServer(socket_path, None)
    await server.start()
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(str(socket_path))
        for _ in range(ticks):
            await asyncio.sleep(0)
        before = time.monotonic()
        await server.close()
        assert time.monotonic() - before < 1
    gc.collect()  # asyncio merely drops what it had accepted, but not passed on yet, and warns


def test_work_that_never_ends_cannot_delay_the_end():
    """Python waits for it at a normal exit, and the end of the session would wait for Python."""
    program = """
import asyncio
from local_ai_orchestrator.commands import _leave_after

async def never_ends():
    while True:
        try:
            await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass

async def serve():
    serve.task = asyncio.create_task(never_ends())
    await asyncio.sleep(0)
    return True

asyncio.run(_leave_after(serve()))
"""
    assert subprocess.run([sys.executable, "-c", program], timeout=20).returncode == 0


def test_card_that_never_answers_cannot_delay_the_end(daemon):
    program = """
import sys, threading
from local_ai_orchestrator import cli, orchestrator

orchestrator._GPU_START_S = 0.2
orchestrator._gpu_for = lambda config: threading.Event().wait()
sys.exit(cli.main(["--config", sys.argv[1], "daemon"]))
"""
    ended = subprocess.run(
        [sys.executable, "-c", program, str(daemon.file)], timeout=20, stderr=subprocess.PIPE, text=True
    )
    assert ended.returncode == 2
    assert ended.stderr == "error: the graphics card did not answer within 0.2 s\n"


async def test_killed_daemon_leaves_nothing_that_prevents_a_restart(daemon):
    await daemon.start()
    await daemon.reach(await daemon.submit(), "executing")
    await daemon.stop(signal.SIGKILL)
    assert daemon.paths.socket.exists()
    await daemon.start()
    assert (await daemon.finish(await daemon.submit("fast")))["state"] == "succeeded"


async def test_broken_requests_do_not_disturb_the_daemon(daemon):
    await daemon.start()
    reader, writer = await asyncio.open_unix_connection(daemon.paths.socket)

    async def exchange(line):
        writer.write(line + b"\n")
        return json.loads(await reader.readline())

    assert (await exchange(b"{"))["error"]["code"] == -32700
    assert (await exchange(b"[1, 2]"))["error"]["code"] == -32600
    assert (await exchange(b'{"id": 1, "method": "shell", "params": {"command": "id"}}'))["error"]["data"][
        "code"
    ] == "invalid_request"
    unknown = {"id": 2, "method": "get_status", "params": {"surprise": 1}}
    assert "surprise" in (await exchange(json.dumps(unknown).encode()))["error"]["message"]
    good = await exchange(b'{"jsonrpc": "2.0", "id": "x", "method": "get_status"}')
    assert (good["id"], good["result"]["mode"]) == ("x", "dry-run")
    for strange_id in (b"NaN", b"1.5", b"[1]", b"{}"):
        reply = await exchange(b'{"method": "get_status", "id": ' + strange_id + b"}")
        assert (reply["id"], reply["error"]["code"]) == (None, -32600)
    for not_an_object in (b"[]", b"false", b"0", b'""'):
        reply = await exchange(b'{"id": 3, "method": "get_status", "params": ' + not_an_object + b"}")
        assert reply["error"]["data"]["code"] == "invalid_request"
    assert (await exchange(b"[" * 500_000))["error"]["code"] == -32700
    writer.write(b"x" * 2_000_000 + b"\n")
    assert "too long" in json.loads(await reader.readline())["error"]["message"]
    writer.close()
    assert (await daemon.ask("get_status"))["version"]


async def test_files_are_private(daemon):
    await daemon.start()
    await daemon.finish(await daemon.submit("fast"))
    for top in (daemon.paths.state_dir, daemon.paths.runtime_dir, daemon.paths.artifact_dir):
        for directory, _, files in os.walk(top):
            assert os.stat(directory).st_mode & 0o077 == 0, directory
            for file in files:
                path = os.path.join(directory, file)
                assert os.stat(path).st_mode & 0o077 == 0, path


async def test_prompts_stay_out_of_log_and_journal(daemon):
    await daemon.start()
    await daemon.finish(await daemon.submit("fast", params={"prompt": "my secret diary", "width": 256}))
    journal = "".join(p.read_text() for p in daemon.paths.journal_dir.iterdir())
    assert "diary" not in daemon.log() + journal


async def test_other_users_are_turned_away(socket_path, monkeypatch):
    async def handler(method, params):
        raise AssertionError("nobody may get this far")

    server = ipc.IpcServer(socket_path, handler)
    await server.start()
    me = os.getuid()
    monkeypatch.setattr("local_ai_orchestrator.ipc.os.getuid", lambda: me + 1)
    with pytest.raises(OrchestratorError) as error:
        await ipc.call(socket_path, "get_status")
    assert error.value.code is ErrorCode.DAEMON_UNAVAILABLE
    await server.close()


async def test_clients_that_say_nothing_do_not_use_up_all_files(socket_path, monkeypatch):
    monkeypatch.setattr(ipc, "_MAX_CONNECTIONS", 3)
    monkeypatch.setattr(ipc, "_IDLE_S", 0.5)

    async def handler(method, params):
        return {"method": method}

    server = ipc.IpcServer(socket_path, handler)
    await server.start()
    silent = [await asyncio.open_unix_connection(socket_path) for _ in range(3)]
    silent[0][1].write(b'{"half a request')
    with pytest.raises(OrchestratorError, match="has 3 connections already") as error:
        await ipc.call(socket_path, "one too many")
    assert error.value.code is ErrorCode.DAEMON_UNAVAILABLE
    for reader, writer in silent:
        assert await reader.read() == b"", "after a while they are sent away"
        writer.close()
    assert await ipc.call(socket_path, "welcome") == {"method": "welcome"}
    await server.close()


async def test_client_that_never_reads_is_sent_away_as_well(socket_path, monkeypatch):
    monkeypatch.setattr(ipc, "_MAX_CONNECTIONS", 1)
    monkeypatch.setattr(ipc, "_IDLE_S", 0.3)

    async def handler(method, params):
        return {"text": "x" * 1_000_000}

    server = ipc.IpcServer(socket_path, handler)
    await server.start()
    with socket.socket(socket.AF_UNIX) as deaf:
        deaf.connect(str(socket_path))
        deaf.sendall(b'{"id": 1, "method": "a long story"}\n')
        await asyncio.sleep(0.1)
        with pytest.raises(OrchestratorError):
            await ipc.call(socket_path, "too early")
        await asyncio.sleep(1.5)  # 0.3 s for the answer, 1 s for a polite goodbye
        assert len((await ipc.call(socket_path, "welcome"))["text"]) == 1_000_000
    await server.close()


async def test_answer_that_takes_too_long_does_not_look_like_a_missing_daemon(socket_path):
    async def handler(method, params):
        await asyncio.sleep(60)

    server = ipc.IpcServer(socket_path, handler)
    await server.start()
    with pytest.raises(OrchestratorError, match=r"did not answer get_status within 0\.1 s"):
        await ipc.call(socket_path, "get_status", timeout_s=0.1)
    await server.close()


async def test_daemon_that_ends_without_an_answer_was_there(socket_path):
    """ "Start it" would be the wrong advice for somebody who only has to look into the log."""

    async def handler(method, params):
        if method == "end":
            asyncio.get_running_loop().create_task(server.close())
            await asyncio.sleep(60)
        return {"text": "x" * 20_000_000}

    server = ipc.IpcServer(socket_path, handler)
    await server.start()
    for method in ("a story that is too long", "end"):
        with pytest.raises(OrchestratorError, match=f"without an answer to {method}") as error:
            await ipc.call(socket_path, method)
        assert error.value.code is ErrorCode.DAEMON_UNAVAILABLE


async def test_answer_that_breaks_off_is_none(socket_path):
    async def break_off(reader, writer):
        await reader.readline()
        writer.write(b'{"jsonrpc": "2.0", "id": 1, "result": {"state": "ok"}}')  # not the end of the line
        writer.close()

    async with await asyncio.start_unix_server(break_off, socket_path):
        with pytest.raises(OrchestratorError, match="without an answer to get_status"):
            await ipc.call(socket_path, "get_status")


async def test_request_that_is_too_long_is_not_even_sent(tmp_path):
    with pytest.raises(OrchestratorError, match="the request has 2000") as error:
        await ipc.call(tmp_path / "nobody", "submit_job", {"prompt": "x" * 2_000_000})
    assert error.value.code is ErrorCode.INVALID_REQUEST


async def test_socket_address_that_is_too_long_is_explained(tmp_path):
    with pytest.raises(OrchestratorError, match="too long"):
        await ipc.IpcServer(tmp_path / ("x" * 120), None).start()
