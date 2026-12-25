"""May the LLM load its model right now?

A lazy-loading LLM server reloads its model on the next request, whoever sends it. If
that happens while another backend owns the GPU, one of the two runs out of memory.
Strata can ask a command first (``before_load``); this is that command.

It fails open. A missing directory, unreadable state or a crashed orchestrator all mean
"go ahead": a broken orchestrator must never keep the assistant from loading.
Standard library only, so it starts in a few hundredths of a second.

While it waits, it holds a lock that tells the orchestrator so. Somebody is waiting for an
answer then, and jobs that are still in the queue have to wait instead.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from pathlib import Path

from local_ai_orchestrator.locks import FileLock, is_locked, read_json

LOCK_SUFFIX = ".lock"
STATE_SUFFIX = ".json"
PREFIX = "gpu-"
EXCLUSIVE = "exclusive"
"""The only phase in which the gate is closed."""
WAITING = "waiting"
RESTORING = "restoring"


@dataclass(frozen=True)
class GateDecision:
    is_open: bool
    reason: str


def lock_file(runtime_dir: Path, gpu_id: str) -> Path:
    return runtime_dir / f"{PREFIX}{gpu_id}{LOCK_SUFFIX}"


def state_file(runtime_dir: Path, gpu_id: str) -> Path:
    return runtime_dir / f"{PREFIX}{gpu_id}{STATE_SUFFIX}"


def waiting_file(runtime_dir: Path) -> Path:
    """Not one of the names that ``check`` looks for."""
    return runtime_dir / f"gate-waiting{LOCK_SUFFIX}"


def somebody_is_waiting(runtime_dir: Path) -> bool:
    try:
        return is_locked(waiting_file(runtime_dir))
    except OSError:
        return True  # nobody can tell, and to be wrong about it costs less this way round


def check(runtime_dir: Path, gpu_id: str | None = None) -> GateDecision:
    try:
        locks = (
            [lock_file(runtime_dir, gpu_id)]
            if gpu_id
            else sorted(runtime_dir.glob(f"{PREFIX}*{LOCK_SUFFIX}"))
        )
        for lock in locks:
            if not is_locked(lock):
                continue
            state = read_json(lock.with_suffix(STATE_SUFFIX)) or {}
            if state.get("simulated"):
                continue
            if state.get("phase") == EXCLUSIVE:
                return GateDecision(
                    False,
                    f"the GPU is reserved for {state.get('job_id', 'a job')}; load the model afterwards",
                )
    except OSError as exc:
        return GateDecision(True, f"open: the lease state cannot be read ({exc})")
    return GateDecision(True, "open")


def wait(runtime_dir: Path, gpu_id: str | None, seconds: float, interval: float = 0.25) -> GateDecision:
    """Like ``check``, but give a running job up to ``seconds`` to finish."""
    deadline = time.monotonic() + seconds
    sign = FileLock(waiting_file(runtime_dir))
    try:
        while True:
            decision = check(runtime_dir, gpu_id)
            if decision.is_open or not time.monotonic() < deadline:  # nothing is less than "nan"
                return decision
            if not sign.held:  # one is enough, so there is no harm if another gate has it
                with contextlib.suppress(OSError):
                    sign.try_acquire()
            time.sleep(interval)
    finally:
        sign.release()
