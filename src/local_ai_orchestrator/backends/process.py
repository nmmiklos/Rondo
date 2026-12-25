"""Child processes that can always be found again, and nothing else can be hit by mistake.

Every process gets an environment variable with the job that owns it. Children inherit
it. Clean-up looks for exactly this marker, so it reaches grandchildren and survivors of
a crashed orchestrator, but never a process that somebody else started.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import signal
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.logs import Log

log = Log(__name__)
OWNER_VARIABLE = "LOCAL_AI_ORCHESTRATOR_OWNER"
_LAUNCHER = Path(__file__).with_name("launcher.py")
_INHERITED = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TMPDIR", "XDG_RUNTIME_DIR")
_POLL_S = 0.1
_TAIL_BYTES = 4096
_COLOURS = re.compile(r"\x1b\[[0-9;]*m")
LAST_WORDS = "; last output: "
MOST_LAST_WORDS = 500
_OVER: set[str] = set()


class SupervisedProcess:
    """One backend process. ``argv`` comes from validated configuration, never from a client."""

    def __init__(
        self,
        argv: Sequence[str],
        *,
        owner: str,
        log_file: Path,
        env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
    ) -> None:
        if not argv or not Path(argv[0]).is_absolute():
            raise ValueError("argv must start with the absolute path of a program")
        self._argv = list(argv)
        self._owner = owner
        self._log_file = log_file
        self._env = dict(env or {})
        self._cwd = cwd
        self._process: asyncio.subprocess.Process | None = None

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process else None

    async def start(self) -> None:
        if self._owner in _OVER:
            raise OrchestratorError(
                ErrorCode.BACKEND_START_FAILED, f"{self._argv[0]} was not started, because its job is over"
            )
        # Only a few harmless variables are inherited: whatever secrets are in the
        # orchestrator's environment are none of the backend's business.
        environment = {k: v for k in _INHERITED if (v := os.environ.get(k)) is not None}
        environment |= self._env | {OWNER_VARIABLE: self._owner}
        output = os.open(
            self._log_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600
        )
        try:
            self._process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-IS",
                str(_LAUNCHER),
                str(os.getpid()),
                *self._argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=output,
                stderr=output,
                env=environment,
                cwd=self._cwd,
                start_new_session=True,  # Ctrl-C in the orchestrator's terminal is not meant for it
            )
        except OSError as exc:
            raise OrchestratorError(
                ErrorCode.BACKEND_START_FAILED, f"{self._argv[0]} could not be started: {exc}"
            ) from None
        finally:
            os.close(output)
        log.info("process.started", owner=self._owner, pid=self._process.pid, program=self._argv[0])

    async def wait(self) -> int:
        if self._process is None:
            raise RuntimeError("the process has not been started")
        return await self._process.wait()

    async def exit_description(self) -> str:
        """Wait for the end, then say how it ended and what it said last."""
        code = await self.wait()
        how = f"killed by signal {-code} ({signal.strsignal(-code)})" if code < 0 else f"exit status {code}"
        last_words = self.tail()
        return how + LAST_WORDS + last_words if last_words else how

    def tail(self) -> str:
        try:
            with self._log_file.open("rb") as file:
                file.seek(max(0, self._log_file.stat().st_size - _TAIL_BYTES))
                text = file.read(_TAIL_BYTES).decode("utf-8", errors="replace")
        except OSError:
            return ""
        lines = _COLOURS.sub("", text).splitlines()
        return " | ".join(line.strip() for line in lines if line.strip())[-MOST_LAST_WORDS:]

    async def stop(self, grace_s: float = 10.0) -> None:
        await stop_owned(self._owner, grace_s=grace_s)
        if self._process is not None:
            await self._process.wait()


def no_more_processes(owner: str) -> None:
    """For a job that is over while some of its work goes on, because it ignored being stopped.
    That could still start a process, which nobody would look for any more."""
    _OVER.add(owner)


def owned_processes(owner: str) -> list[int]:
    marker = f"{OWNER_VARIABLE}={owner}".encode()
    found = []
    for entry in Path("/proc").glob("[0-9]*"):
        pid = int(entry.name)
        if pid != os.getpid() and _has_marker(pid, marker):
            found.append(pid)
    return found


def _has_marker(pid: int, marker: bytes) -> bool:
    try:
        return marker in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        return False  # another user's process, or one that is already gone


async def stop_owned(owner: str, *, grace_s: float) -> int:
    """End every process marked with ``owner``: SIGTERM first, SIGKILL after ``grace_s``."""
    marker = f"{OWNER_VARIABLE}={owner}".encode()
    loop = asyncio.get_running_loop()
    kill_at = loop.time() + grace_s
    stopped: set[int] = set()
    while pids := owned_processes(owner):
        for pid in pids:
            force = loop.time() >= kill_at
            if pid in stopped and not force:
                continue
            with contextlib.suppress(ProcessLookupError, PermissionError):
                handle = os.pidfd_open(pid)
                try:
                    # The number may belong to a new process by now. The handle cannot change
                    # its meaning any more, so checking once more makes this exact.
                    if _has_marker(pid, marker):
                        signal.pidfd_send_signal(handle, signal.SIGKILL if force else signal.SIGTERM)
                        stopped.add(pid)
                        log.info("process.signalled", owner=owner, pid=pid, forced=force)
                finally:
                    os.close(handle)
        await asyncio.sleep(_POLL_S)
    return len(stopped)
