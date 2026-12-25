"""Small asyncio helpers for work that must be bounded, cancellable and never leaked."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Any

from local_ai_orchestrator.errors import ErrorCode, JobCancelled, OrchestratorError
from local_ai_orchestrator.logs import Log

log = Log(__name__)
_OBITUARY_WAIT_S = 0.5
_DISK_S = 60.0


class Deadline:
    """A point in monotonic time that several steps can share as one budget."""

    def __init__(self, seconds: float) -> None:
        self.budget_s = seconds
        self._loop = asyncio.get_running_loop()
        self._at = self._loop.time() + seconds

    def remaining(self) -> float:
        return max(0.0, self._at - self._loop.time())

    @property
    def expired(self) -> bool:
        return self.remaining() <= 0.0


class CancelToken:
    """Cooperative cancellation.

    Tasks are not cancelled from outside, because that would also interrupt the
    clean-up that puts the LLM back. The token is checked at safe points instead.
    """

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self.reason = ""

    def cancel(self, reason: str) -> None:
        if not self._event.is_set():
            self.reason = reason
            self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise JobCancelled(self.reason)

    async def wait(self) -> None:
        await self._event.wait()

    async def sleep(self, seconds: float) -> None:
        """Sleep, but wake up and raise as soon as the token is cancelled."""
        self.raise_if_cancelled()
        try:
            await asyncio.wait_for(self._event.wait(), seconds)
        except TimeoutError:
            return
        self.raise_if_cancelled()


class Turn:
    """One user at a time, and the next one only when all the work of the last has ended, even
    what ``bounded`` had to give up on."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._wanted_by = 0
        self.abandoned: set[asyncio.Task[Any]] = set()

    @property
    def is_free(self) -> bool:
        """Whoever asks for it now gets it at once."""
        return not self._wanted_by and not self._lock.locked()

    @asynccontextmanager
    async def taken(
        self,
        *,
        timeout_s: float,
        on_timeout: Callable[[], OrchestratorError],
        cancel: CancelToken | None = None,
    ) -> AsyncIterator[None]:
        self._wanted_by += 1
        try:
            await bounded(self._lock.acquire(), timeout_s=timeout_s, on_timeout=on_timeout, cancel=cancel)
            try:
                yield
            finally:
                if self.abandoned:
                    ended = asyncio.gather(*self.abandoned, return_exceptions=True)
                    ended.add_done_callback(lambda _: self._lock.release())
                else:
                    self._lock.release()
        finally:
            self._wanted_by -= 1


@dataclass(eq=False)
class _Place:
    can_begin: Callable[[], bool]
    reached: asyncio.Event = field(default_factory=asyncio.Event)
    left: asyncio.Event = field(default_factory=asyncio.Event)


class Line:
    """First come, first served. Whoever has the turn may let the next one go first, and has it
    back as soon as that one has left."""

    def __init__(self) -> None:
        self._waiting: deque[_Place] = deque()
        self._inside = 0

    @contextmanager
    def place(self, can_begin: Callable[[], bool] = lambda: False) -> Iterator[asyncio.Event]:
        """The event is set when it is our turn. The end of the block gives up the turn, or the
        place in the line, so nothing is lost if somebody loses patience at the last moment.

        ``can_begin`` tells whether we could make use of it at once if somebody let us go first."""
        place = _Place(can_begin)
        self._waiting.append(place)
        self._move_up()
        try:
            yield place.reached
        finally:
            if place.reached.is_set():
                self._inside -= 1
                place.left.set()
                self._move_up()
            else:
                self._waiting.remove(place)

    def _move_up(self) -> None:
        if self._waiting and not self._inside:
            self._let_in(self._waiting.popleft())

    def _let_in(self, place: _Place) -> None:
        self._inside += 1
        place.reached.set()

    @property
    def next_can_begin(self) -> bool:
        return bool(self._waiting) and self._waiting[0].can_begin()

    async def let_the_next_one_go_first(self) -> None:
        """Only for the one who has the turn. Returns when the other one has left again.

        That is waited for even if the task is cancelled, because two at a time is what must not
        happen. The limits of the other one are what ends this."""
        if not self.next_can_begin:
            return
        guest = self._waiting.popleft()
        self._let_in(guest)
        is_cancelled = False
        while not guest.left.is_set():
            try:
                await guest.left.wait()
            except asyncio.CancelledError:
                is_cancelled = True
        if is_cancelled:
            raise asyncio.CancelledError


async def bounded[T](
    work: Coroutine[Any, Any, T],
    *,
    timeout_s: float,
    on_timeout: Callable[[], OrchestratorError],
    cancel: CancelToken | None = None,
    interrupted_by: Coroutine[Any, Any, OrchestratorError] | None = None,
    stop_grace_s: float = 5.0,
    abandoned: set[asyncio.Task[Any]] | None = None,
) -> T:
    """Run ``work`` until it finishes, times out, is cancelled, or ``interrupted_by`` returns
    the reason why it can never finish.

    A result that arrives together with a cancellation wins: the work is done, so
    throwing it away would only waste it. Work that does not react to being stopped is left
    to itself after ``stop_grace_s``, and is in ``abandoned`` until it ends.
    """
    task = asyncio.create_task(_contained(work))
    cancelled = asyncio.create_task(cancel.wait()) if cancel is not None else None
    interrupted = asyncio.create_task(_contained(interrupted_by)) if interrupted_by is not None else None
    watchers = {w for w in (cancelled, interrupted) if w is not None}
    try:
        await asyncio.wait({task, *watchers}, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            if interrupted is not None and (task.cancelled() or task.exception() is not None):
                # A dying server first breaks the request it was working on. How it died
                # says more than "connection reset", so give that a moment to arrive.
                await asyncio.wait({interrupted}, timeout=_OBITUARY_WAIT_S)
                if interrupted.done():
                    raise _result(interrupted)
            return _result(task)
        if interrupted is not None and interrupted.done():
            raise _result(interrupted)
        if cancel is not None and cancel.cancelled:
            raise JobCancelled(cancel.reason)
        raise on_timeout()
    finally:
        for watcher in watchers:
            watcher.cancel()
        if not task.done():
            await _stop(task, stop_grace_s, set() if abandoned is None else abandoned)


async def on_disk[T](
    work: Callable[[], T],
    failure: str,
    *,
    timeout_s: float | None = None,
    cancel: CancelToken | None = None,
) -> T:
    """For whatever touches the files of a job, or a path that a client has named. A disk can hang,
    and the LLM may be away at that moment, if only for somebody else's job."""
    limit = _DISK_S if timeout_s is None else timeout_s

    def too_slow() -> OrchestratorError:
        return OrchestratorError(ErrorCode.DISK_TIMEOUT, f"{failure} within {limit:g} s", retryable=True)

    return await bounded(asyncio.to_thread(work), timeout_s=limit, on_timeout=too_slow, cancel=cancel)


async def _contained[T](work: Coroutine[Any, Any, T]) -> T:
    """``SystemExit`` and its like pass every ``except Exception`` between here and the return of
    the LLM, and end the event loop as well. From a backend they are ordinary failures."""
    try:
        return await work
    except (Exception, asyncio.CancelledError, GeneratorExit, KeyboardInterrupt):
        raise
    except BaseException as exc:  # noqa: BLE001 - sys.exit(), or a panic in an extension module
        raise RuntimeError(f"it raised {type(exc).__name__}: {exc}") from None


def _result[T](task: asyncio.Task[T]) -> T:
    """Nobody here cancels a task and then asks for its result, so it has done that to itself.
    Passed on as it is, that would look like a request to stop everything."""
    if task.cancelled():
        raise RuntimeError("it was cancelled from within")
    return task.result()


async def _stop(task: asyncio.Task[Any], grace_s: float, abandoned: set[asyncio.Task[Any]]) -> None:
    task.cancel()
    await asyncio.wait({task}, timeout=grace_s)
    if not task.done():
        # It ignores cancellation. The caller's own clean-up (stopping the backend)
        # is what really ends it; here it only must not block that clean-up.
        log.error("aio.task_ignored_cancellation", grace_s=grace_s)
        abandoned.add(task)
        task.add_done_callback(abandoned.discard)
        task.add_done_callback(_consume)
        return
    _consume(task)


def _consume(task: asyncio.Task[Any]) -> None:
    if not task.cancelled() and (exc := task.exception()) is not None:
        log.warning("aio.error_after_stop", error=f"{type(exc).__name__}: {exc}")


async def poll_until[T](
    probe: Callable[[], Awaitable[T | None]],
    *,
    deadline: Deadline,
    interval_s: float,
    cancel: CancelToken | None = None,
) -> T | None:
    """Call ``probe`` until it returns something, or return ``None`` when time is up.

    The probe always runs at least once, and once more right at the deadline.
    """
    while True:
        if cancel is not None:
            cancel.raise_if_cancelled()
        value = await probe()
        if value is not None:
            return value
        if deadline.expired:
            return None
        pause = min(interval_s, deadline.remaining())
        if cancel is not None:
            await cancel.sleep(pause)
        else:
            await asyncio.sleep(pause)
