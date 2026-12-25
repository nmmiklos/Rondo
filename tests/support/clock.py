"""An event loop in which waiting costs nothing.

Whenever nothing is left to do right now, time jumps to the next timer. A test of a
ten-minute timeout takes milliseconds, and always the same path.
"""

import asyncio
import selectors


class _NeverSleeps(selectors.DefaultSelector):
    def __init__(self) -> None:
        super().__init__()
        self.now = 0.0

    def select(self, timeout=None):
        events = super().select(0)
        if events:
            return events
        if timeout is None:
            raise RuntimeError("deadlock: every task is waiting and no timer is set")
        self.now += max(0.0, timeout)
        return []


class VirtualClockLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        self._sleepless = _NeverSleeps()
        super().__init__(self._sleepless)

    def time(self) -> float:
        return self._sleepless.now

    def run_in_executor(self, executor, func, *args):
        """Threads live in real time, so their work is done on the spot instead."""
        future = self.create_future()
        try:
            future.set_result(func(*args))
        except BaseException as exc:
            future.set_exception(exc)
        return future
