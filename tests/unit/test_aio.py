import asyncio
import contextlib
import re
import sys

import pytest

from local_ai_orchestrator.aio import CancelToken, Deadline, Line, Turn, bounded, poll_until
from local_ai_orchestrator.errors import ErrorCode, JobCancelled, OrchestratorError


def too_slow():
    return OrchestratorError(ErrorCode.JOB_TIMEOUT, "too slow")


async def after(seconds, value="done"):
    await asyncio.sleep(seconds)
    if isinstance(value, Exception):
        raise value
    return value


async def test_returns_the_result():
    assert await bounded(after(5), timeout_s=10, on_timeout=too_slow, cancel=CancelToken()) == "done"


async def test_stops_the_work_at_the_timeout():
    stopped = []

    async def work():
        try:
            await asyncio.sleep(100)
        finally:
            stopped.append(asyncio.get_running_loop().time())

    with pytest.raises(OrchestratorError, match="too slow"):
        await bounded(work(), timeout_s=10, on_timeout=too_slow)
    assert stopped == [10]


async def test_cancellation_interrupts_the_wait():
    cancel = CancelToken()
    asyncio.get_running_loop().call_later(3, cancel.cancel, "enough")
    with pytest.raises(JobCancelled, match="enough"):
        await bounded(after(100), timeout_s=1000, on_timeout=too_slow, cancel=cancel)
    assert asyncio.get_running_loop().time() == 3


async def test_finished_work_beats_a_simultaneous_cancellation():
    cancel = CancelToken()
    cancel.cancel("too late")

    async def instantly():
        return "done"

    assert await bounded(instantly(), timeout_s=1, on_timeout=too_slow, cancel=cancel) == "done"


async def dies_after(seconds):
    await asyncio.sleep(seconds)
    return OrchestratorError(ErrorCode.BACKEND_CRASHED, "killed by signal 9")


async def test_death_of_the_backend_ends_the_wait():
    with pytest.raises(OrchestratorError, match="signal 9"):
        await bounded(after(100), timeout_s=1000, on_timeout=too_slow, interrupted_by=dies_after(2))
    assert asyncio.get_running_loop().time() == 2


async def test_cause_of_death_beats_the_broken_connection():
    broken = after(1, ConnectionResetError("reset"))
    with pytest.raises(OrchestratorError, match="signal 9"):
        await bounded(broken, timeout_s=10, on_timeout=too_slow, interrupted_by=dies_after(1.2))


async def test_ordinary_failure_is_not_blamed_on_a_crash():
    async def never():
        await asyncio.Future()

    failing = after(1, ValueError("bad input"))
    with pytest.raises(ValueError, match="bad input"):
        await bounded(failing, timeout_s=10, on_timeout=too_slow, interrupted_by=never())


async def test_work_that_ignores_cancellation_cannot_block_the_caller():
    release = asyncio.Event()

    async def stubborn():
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                continue

    with pytest.raises(OrchestratorError, match="too slow"):
        await bounded(stubborn(), timeout_s=10, on_timeout=too_slow, stop_grace_s=5)
    assert asyncio.get_running_loop().time() == 15
    release.set()
    await asyncio.sleep(0)


async def test_poll_tries_once_more_at_the_deadline():
    times = []

    async def probe():
        times.append(asyncio.get_running_loop().time())

    assert await poll_until(probe, deadline=Deadline(10), interval_s=4) is None
    assert times == [0, 4, 8, 10]


async def test_poll_with_no_time_left_still_looks_once():
    async def probe():
        return "there"

    assert await poll_until(probe, deadline=Deadline(0), interval_s=1) == "there"


async def test_poll_can_be_cancelled_between_two_looks():
    cancel = CancelToken()
    asyncio.get_running_loop().call_later(5, cancel.cancel, "stop")

    async def probe():
        return None

    with pytest.raises(JobCancelled):
        await poll_until(probe, deadline=Deadline(100), interval_s=50, cancel=cancel)
    assert asyncio.get_running_loop().time() == 5


async def test_first_reason_for_a_cancellation_is_kept():
    cancel = CancelToken()
    cancel.cancel("first")
    cancel.cancel("second")
    assert cancel.reason == "first"


async def _waits_for_something_cancelled():
    future = asyncio.get_running_loop().create_future()
    future.cancel()
    await future


async def _cancels_itself():
    asyncio.current_task().cancel()
    await asyncio.sleep(1)


async def _exits():
    sys.exit(3)


class PanicException(BaseException):
    """What extension modules written in Rust raise."""


async def _panics():
    raise PanicException("index out of bounds")


@pytest.mark.parametrize(
    ("deed", "words"),
    [
        (_waits_for_something_cancelled, "cancelled from within"),
        (_cancels_itself, "cancelled from within"),
        (_exits, "SystemExit: 3"),
        (_panics, "PanicException: index out of bounds"),
    ],
)
async def test_what_a_backend_does_to_itself_is_an_ordinary_failure(deed, words):
    """Neither may look like a request to stop everything, or end the whole program."""
    with pytest.raises(RuntimeError, match=re.escape(words)):
        await bounded(deed(), timeout_s=10, on_timeout=too_slow)
    with pytest.raises(RuntimeError, match=re.escape(words)):
        await bounded(after(100), timeout_s=200, on_timeout=too_slow, interrupted_by=deed())


async def test_being_cancelled_is_passed_on_to_the_work():
    ended = []

    async def work():
        try:
            await asyncio.sleep(100)
        finally:
            ended.append(True)

    task = asyncio.create_task(bounded(work(), timeout_s=200, on_timeout=too_slow))
    await asyncio.sleep(1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ended


async def test_next_turn_waits_for_work_that_did_not_want_to_stop():
    turn, order = Turn(), []
    loop = asyncio.get_running_loop()

    async def stubborn():
        while loop.time() < 200:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(200 - loop.time())
        order.append("the first one has really ended")

    async def use(seconds):
        async with turn.taken(timeout_s=seconds, on_timeout=too_slow):
            order.append("the next one")

    async with turn.taken(timeout_s=1, on_timeout=too_slow):
        with pytest.raises(OrchestratorError, match="too slow"):
            await bounded(stubborn(), timeout_s=10, on_timeout=too_slow, abandoned=turn.abandoned)
    assert not turn.is_free
    with pytest.raises(OrchestratorError, match="too slow"):
        await use(100)
    await use(1000)
    assert turn.is_free
    await use(0)
    assert order == ["the first one has really ended", "the next one", "the next one"]
    assert not turn.abandoned


async def test_turn_is_only_free_if_nobody_else_wants_it():
    turn, seen = Turn(), []
    assert turn.is_free

    async def use():
        async with turn.taken(timeout_s=100, on_timeout=too_slow):
            seen.append(turn.is_free)
            await asyncio.sleep(10)
        seen.append(turn.is_free)

    await asyncio.gather(use(), use())
    assert seen == [False, False, False, True], "the second one is about to take it when the first one leaves"


# -- the line, in which somebody may let the next one go first --------------------------------


class Queue:
    """Everybody stays for ten seconds, and the first one lets others go first after that."""

    def __init__(self):
        self.line, self.log = Line(), []

    async def stay(self, name, *, generous=False, can_begin=True, patience=1000):
        with self.line.place(lambda: can_begin) as our_turn:
            await bounded(our_turn.wait(), timeout_s=patience, on_timeout=too_slow)
            self.log.append(f"{name} comes")
            await asyncio.sleep(10)
            while generous and self.line.next_can_begin:
                await self.line.let_the_next_one_go_first()
                self.log.append(f"back to {name}")
            self.log.append(f"{name} goes")

    def join(self, name, **how):
        return asyncio.create_task(self.stay(name, **how))


async def test_first_come_first_served():
    q = Queue()
    await asyncio.gather(*(q.join(name) for name in "abc"))
    assert q.log == ["a comes", "a goes", "b comes", "b goes", "c comes", "c goes"]
    assert asyncio.get_running_loop().time() == 30


async def test_others_go_first_one_at_a_time_and_the_turn_comes_back():
    q = Queue()
    await asyncio.gather(q.join("a", generous=True), q.join("b"), q.join("c"))
    assert q.log == ["a comes", "b comes", "b goes", "back to a", "c comes", "c goes", "back to a", "a goes"]


async def test_whoever_cannot_begin_is_not_let_in_and_nobody_passes_him():
    q = Queue()
    await asyncio.gather(q.join("a", generous=True), q.join("b", can_begin=False), q.join("c"))
    assert q.log == ["a comes", "a goes", "b comes", "b goes", "c comes", "c goes"]


async def test_nobody_is_let_in_where_nobody_waits():
    line = Line()
    with line.place() as our_turn:
        assert our_turn.is_set()
        await line.let_the_next_one_go_first()
        assert not line.next_can_begin


async def test_whoever_loses_patience_leaves_the_line():
    q = Queue()
    a, b, c = q.join("a"), q.join("b", patience=5), q.join("c")
    with pytest.raises(OrchestratorError, match="too slow"):
        await b
    await asyncio.gather(a, c)
    assert q.log == ["a comes", "a goes", "c comes", "c goes"]


@pytest.mark.parametrize("generous", [False, True])
async def test_turn_is_not_lost_with_somebody_who_leaves_when_it_comes(generous):
    """At the very same moment: the turn has been given, but nobody has noticed it yet."""
    q = Queue()
    a, b, c = q.join("a", generous=generous), q.join("b", patience=10), q.join("c")
    with pytest.raises(OrchestratorError, match="too slow"):
        await b
    await asyncio.gather(a, c)
    assert "b comes" not in q.log
    assert "c goes" in q.log


@pytest.mark.parametrize("generous", [False, True])
async def test_turn_is_not_lost_with_a_task_that_is_cancelled(generous):
    q = Queue()
    a, b, c = q.join("a", generous=generous), q.join("b"), q.join("c")
    await asyncio.sleep(0)
    asyncio.get_running_loop().call_at(10, b.cancel)
    await asyncio.gather(a, c)
    assert b.cancelled()
    assert q.log[-1] == ("a goes" if generous else "c goes")


async def test_two_at_a_time_does_not_happen_even_if_a_task_is_cancelled():
    q = Queue()
    a, b = q.join("a", generous=True), q.join("b")
    await asyncio.sleep(15)
    a.cancel()
    await asyncio.sleep(1)
    a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await a
    assert asyncio.get_running_loop().time() == 20
    assert q.log == ["a comes", "b comes", "b goes"]
    await b
    with q.line.place() as our_turn:
        assert our_turn.is_set()
