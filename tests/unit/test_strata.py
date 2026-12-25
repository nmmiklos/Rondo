"""The real adapter against a server that behaves like Strata 0.1.90."""

import asyncio
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from fakes.strata import KEY, MODEL, FakeStrata
from local_ai_orchestrator import loopback
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.services import strata
from local_ai_orchestrator.services.base import OutcomeUnknown, UnloadResult
from local_ai_orchestrator.services.strata import StrataService

pytestmark = pytest.mark.realtime


@pytest.fixture
def server():
    with FakeStrata() as fake:
        yield fake


@pytest.fixture
def threads_end(monkeypatch):
    """``await threads_end(1)`` fails if a request still keeps its thread after a second."""
    pool = ThreadPoolExecutor()
    monkeypatch.setattr(loopback, "_THREADS", pool)

    async def within(seconds):
        await asyncio.wait_for(asyncio.to_thread(pool.shutdown), seconds)

    return within


@pytest.fixture
def connect(server, tmp_path):
    key = tmp_path / "api.key"
    key.write_text(KEY + "\n")

    def service(**changes):
        settings = {"base_url": server.url, "model": MODEL, "api_key_file": key, "control_allowed": True}
        return StrataService("llm", **(settings | changes))

    return service


async def test_unload_and_load(server, connect):
    s = connect()
    assert (await s.inspect()).to_dict() == {"reachable": True, "loaded": True, "busy": False}
    assert await s.unload() is UnloadResult.UNLOADED
    assert not (await s.inspect()).holds_gpu
    assert await s.unload() is UnloadResult.NOT_LOADED
    await s.load()
    await s.load()
    assert (await s.inspect()).loaded


@pytest.mark.parametrize("answer", [None, "false", 0])
async def test_health_has_to_say_clearly_whether_the_model_is_there(server, connect, answer):
    """ "Not loaded" is believed after an unload without an answer, so it must not be a guess."""
    server.health["loaded"] = answer
    state = await connect().inspect()
    assert (state.reachable, state.loaded) == (False, False)
    assert "does not say" in state.detail


async def test_busy_server_is_left_alone(server, connect):
    server.busy = True
    s = connect()
    assert (await s.inspect()).busy
    assert await s.unload() is UnloadResult.BUSY
    assert server.loaded


async def test_server_that_loads_its_model_does_not_say_so(server, connect):
    server.loaded = False
    s = connect()
    with server.loading():
        assert (await s.inspect()).to_dict() == {"reachable": True, "loaded": False, "busy": False}
        assert await s.unload() is UnloadResult.BUSY
    assert await s.unload() is UnloadResult.UNLOADED


async def test_looking_never_changes_anything(server, connect):
    s = connect(control_allowed=False)
    await s.inspect()
    assert server.posts() == []
    for action in (s.unload, s.load):
        with pytest.raises(OrchestratorError) as error:
            await action()
        assert error.value.code is ErrorCode.SERVICE_CONTROL_DISABLED
    assert server.posts() == []


@pytest.mark.parametrize("health", [{"model": "another-model"}, {"service": "something-else"}])
async def test_somebody_else_on_the_port_is_not_our_service(server, connect, health):
    server.health |= health
    s = connect()
    state = await s.inspect()
    assert not state.reachable
    assert not state.holds_gpu
    assert state.detail
    for action in (s.unload, s.load):
        with pytest.raises(OrchestratorError) as error:
            await action()
        assert error.value.code is ErrorCode.SERVICE_UNREACHABLE
        assert state.detail in error.value.message
    assert server.posts() == []


async def test_without_a_key_only_health_is_asked(server, connect):
    state = await connect(api_key_file=None).inspect()
    assert state.loaded
    assert server.requests == [("GET", "/health")]


async def test_load_does_not_wait_for_the_chat_requests_in_front_of_it(server, connect, threads_end):
    server.loaded = False
    with server.chat():
        assert await connect().unload() is UnloadResult.BUSY
        await asyncio.wait_for(connect().load(), 3)
        assert server.posts()[-1] == "/load", "without it nobody might have loaded the model"
        await threads_end(3)  # and do not delay the exit of the daemon until the chat is over


async def test_load_that_is_answered_during_the_last_look(server, connect, monkeypatch):
    monkeypatch.setattr(strata, "_LOAD_POLL_S", 0.01)
    server.loaded, server.load_delay_s = False, 0.2
    s = connect()
    look = s.inspect

    async def slow_look():
        state = await look()
        await asyncio.sleep(0.4)
        return state

    s.inspect = slow_look
    await s.load()


async def test_threads_that_hang_elsewhere_do_not_hold_up_a_request(server, connect):
    """On a broken disk, for example. Everything else in the program shares one pool of threads."""
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
    disk_is_back = threading.Event()
    hanging = asyncio.create_task(asyncio.to_thread(disk_is_back.wait))
    await asyncio.sleep(0.05)
    try:
        assert await connect().unload() is UnloadResult.UNLOADED
    finally:
        disk_is_back.set()
        await hanging


async def test_giving_up_on_a_load(server, connect, threads_end):
    server.loaded, server.load_delay_s = False, 2
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(connect().load(), 0.3)
    await threads_end(1)


async def test_failed_load_carries_the_servers_reason(server, connect):
    server.loaded, server.failing_loads = False, 1
    with pytest.raises(OrchestratorError, match="out of memory") as error:
        await connect().load()
    assert error.value.code is ErrorCode.SERVICE_ERROR
    assert error.value.retryable


@pytest.mark.parametrize(
    ("content", "obstacle"),
    [(None, "is not set"), ("", "cannot be read"), ("wrong-key-123", "does not accept"), (KEY, "")],
)
async def test_key_that_will_not_do_is_known_before_it_is_needed(
    server, connect, tmp_path, content, obstacle
):
    file = tmp_path / "other.key"
    if content:
        file.write_text(content)
    state = await connect(api_key_file=None if content is None else file).inspect()
    assert (state.reachable, state.loaded) == (True, True)
    assert obstacle in state.obstacle
    assert ("obstacle" in state.to_dict()) == bool(obstacle)


async def test_key_is_not_repeated_if_the_server_does(server, connect):
    server.unload = lambda: (500, {"error": {"message": f"cannot handle Bearer {KEY}"}})
    with pytest.raises(OrchestratorError, match="cannot handle") as error:
        await connect().unload()
    assert KEY not in str(error.value.to_dict())


async def test_success_without_a_model_is_none(server, connect):
    server.loaded = False
    server.load = lambda: (200, {"status": "loaded"})
    with pytest.raises(OrchestratorError, match="not loaded"):
        await connect().load()


async def test_wrong_key_is_explained_and_not_shown(server, connect, tmp_path):
    (tmp_path / "wrong.key").write_text("wrong-key-123")
    s = connect(api_key_file=tmp_path / "wrong.key")
    assert (await s.inspect()).loaded, "health needs no key"
    with pytest.raises(OrchestratorError) as error:
        await s.unload()
    assert "api_key_file" in error.value.hint
    assert "wrong-key" not in str(error.value.to_dict())
    with pytest.raises(OrchestratorError, match="cannot be read"):
        await connect(api_key_file=tmp_path / "missing.key").unload()


async def test_server_that_is_down(connect):
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        s = connect(base_url=f"http://127.0.0.1:{unused.getsockname()[1]}")
        state = await s.inspect()
        assert (state.reachable, state.silent) == (False, False)
        with pytest.raises(OrchestratorError) as error:
            await s.unload()
        assert error.value.code is ErrorCode.SERVICE_UNREACHABLE
        assert not isinstance(error.value, OutcomeUnknown), "nobody has heard it"


async def test_server_that_is_there_but_does_not_answer(connect, monkeypatch):
    monkeypatch.setattr(strata, "_READ_TIMEOUT_S", 0.2)
    with socket.create_server(("127.0.0.1", 0)) as deaf:
        state = await connect(base_url=f"http://127.0.0.1:{deaf.getsockname()[1]}").inspect()
    assert (state.reachable, state.silent) == (False, True)


async def test_requests_cannot_leave_the_machine():
    with pytest.raises(ValueError, match="loopback"):
        await loopback.call_json(80, "GET", "/", host="192.0.2.1", timeout_s=1)


async def test_unload_without_an_answer_may_still_happen(server, connect):
    server.unload_delay_s = 1.5
    with pytest.raises(OutcomeUnknown) as error:
        await connect(unload_timeout_s=0.2).unload()
    assert error.value.code is ErrorCode.SERVICE_UNREACHABLE
    assert (await connect().inspect()).loaded, "the engine is still ending"
    await asyncio.sleep(1.5)
    assert not (await connect().inspect()).loaded


async def test_only_an_unload_that_has_begun_is_uncertain(server, connect, tmp_path):
    server.stuck_unloads = 1
    with pytest.raises(OutcomeUnknown, match="still releasing"):
        await connect().unload()
    (tmp_path / "wrong.key").write_text("wrong-key-123")
    with pytest.raises(OrchestratorError, match="HTTP 401") as error:
        await connect(api_key_file=tmp_path / "wrong.key").unload()
    assert not isinstance(error.value, OutcomeUnknown)


async def test_answer_in_drips_does_not_prolong_the_time_limit():
    """The limit of a socket starts again with every byte."""
    with socket.create_server(("127.0.0.1", 0)) as server:

        def drip():
            connection, _ = server.accept()
            with connection:
                for _ in range(60):
                    try:
                        connection.sendall(b"H")
                    except OSError:
                        return
                    time.sleep(0.05)

        threading.Thread(target=drip, daemon=True).start()
        before = time.monotonic()
        with pytest.raises(loopback.Unreachable, match="no complete answer"):
            await loopback.call_json(server.getsockname()[1], "GET", "/health", timeout_s=0.3)
        assert time.monotonic() - before < 1.5


async def test_confirmation_that_cannot_be_read_is_not_a_refusal(server, connect):
    server.garbled_answers = 1
    with pytest.raises(OutcomeUnknown, match="HTTP 200, without a readable answer"):
        await connect().unload()
    assert not server.loaded


async def test_time_limit_also_ends_the_thread_that_reads_the_answer(threads_end):
    """``http.client`` forgets its socket once it knows that the server is going to hang up."""
    done = threading.Event()
    with socket.create_server(("127.0.0.1", 0)) as server:

        def stop_in_the_middle():
            connection, _ = server.accept()
            with connection:
                connection.recv(65_536)
                time.sleep(1.5)
                connection.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{")
                done.wait(5)

        threading.Thread(target=stop_in_the_middle, daemon=True).start()
        with pytest.raises(loopback.Unreachable, match="no complete answer"):
            await loopback.call_json(server.getsockname()[1], "GET", "/health", timeout_s=2)
        await threads_end(1)
        done.set()
