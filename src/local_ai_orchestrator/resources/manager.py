"""Decides who may use the GPU, and says exactly why when somebody may not.

The GPU lease is exclusive on two levels: a fair queue inside this process, and a
kernel file lock against any other process that follows the same convention. Its holder
may let the next job in the queue go first, which then uses the same lease. The manager
only ever measures and waits. It never ends a process and never touches a hardware setting.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from local_ai_orchestrator import gate
from local_ai_orchestrator.aio import CancelToken, Deadline, Line, bounded, poll_until
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError, describe_exception
from local_ai_orchestrator.locks import FileLock, is_locked, read_json, write_json_atomic
from local_ai_orchestrator.logs import Log
from local_ai_orchestrator.resources.probe import GpuProbe, GpuProcess, GpuSnapshot, HostMemoryProbe

log = Log(__name__)
_LONGEST_MEASUREMENT_S = 10.0
_THREADS = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gpu")
"""A driver that hangs keeps the thread that reads from it. It must not get the event loop, which has
an LLM to bring back, nor all the threads that others need."""


@dataclass(frozen=True)
class Requirements:
    """What one job needs. ``vram_mib == 0`` means CPU only: the GPU and the LLM stay untouched."""

    vram_mib: int = 0
    ram_mib: int = 0
    with_less: str = ""
    """What to change if this computer can never have that much. It is the hint of that refusal."""

    @property
    def needs_gpu(self) -> bool:
        return self.vram_mib > 0

    def to_dict(self) -> dict[str, Any]:
        return {"needs_gpu": self.needs_gpu, "vram_mib": self.vram_mib, "ram_mib": self.ram_mib}


class GpuLease:
    """Proof of exclusive use. Other processes can read who holds it and in which phase, and
    the gate reads there whether the LLM may load its model meanwhile."""

    def __init__(
        self, gpu_id: str, job_id: str, lock: FileLock, state_path: Path, *, simulated: bool
    ) -> None:
        self.gpu_id = gpu_id
        self.job_id = job_id
        self.phase = gate.WAITING
        self._lock = lock
        self._state_path = state_path
        self._simulated = simulated
        self._since = time.time()

    def close_gate(self) -> None:
        """Raises if that does not work, because a job must not begin with an open gate."""
        if not self._lock.held:
            raise OrchestratorError(ErrorCode.INTERNAL, f"the lock of {self.gpu_id} had to be given up")
        try:
            self._publish(gate.EXCLUSIVE)
        except OSError as exc:
            raise describe_exception(exc) from None

    def open_gate(self, phase: str) -> None:
        """Never raises, and the gate is open afterwards in any case: a gate that stays shut
        would block exactly the reload that is about to happen."""
        try:
            self._publish(phase)
        except OSError as exc:
            log.warning("gpu.lease_state_not_written", gpu_id=self.gpu_id, error=str(exc))
            if not self._withdraw():
                self._lock.release()

    @contextmanager
    def lent_to(self, job_id: str) -> Iterator[None]:
        """The gate stays as it is, and whoever has borrowed the lease may move it like its owner."""
        owner, self.job_id = self.job_id, job_id
        try:
            yield
        finally:
            self.job_id = owner

    def release(self) -> None:
        if self._lock.held:  # otherwise the file may belong to the next holder by now
            self._withdraw()
            self._lock.release()

    def _publish(self, phase: str) -> None:
        self.phase = phase
        write_json_atomic(
            self._state_path,
            {
                "pid": os.getpid(),
                "job_id": self.job_id,
                "phase": phase,
                "since": self._since,
                "simulated": self._simulated,
            },
        )

    def _withdraw(self) -> bool:
        """A lock without a state file does not close the gate."""
        try:
            self._state_path.unlink(missing_ok=True)
        except OSError as exc:
            log.warning("gpu.lease_state_not_removed", gpu_id=self.gpu_id, error=str(exc))
            return False
        return True


class ResourceManager:
    def __init__(
        self,
        gpu: GpuProbe,
        memory: HostMemoryProbe,
        runtime_dir: Path,
        *,
        safety_margin_mib: int = 512,
        min_available_ram_mib: int = 2048,
        cpu_slots: int = 1,
        poll_interval_s: float = 0.25,
    ) -> None:
        self.gpu = gpu
        self.safety_margin_mib = safety_margin_mib
        self.min_available_ram_mib = min_available_ram_mib
        self._memory = memory
        self._runtime_dir = runtime_dir
        self._poll_interval_s = poll_interval_s
        self._gpu_line = Line()
        self._cpu_slots = asyncio.Semaphore(cpu_slots)
        self._cpu_slots_total = cpu_slots
        self._cpu_holders: set[str] = set()
        self._lease: GpuLease | None = None

    # -- what is there ------------------------------------------------------------------

    async def measure(self, *, details: bool = False) -> GpuSnapshot:
        """What is in use right now. ``details`` adds who uses it, and the sensors."""

        async def read() -> GpuSnapshot:
            reading = partial(self.gpu.snapshot, details=details)
            return await asyncio.get_running_loop().run_in_executor(_THREADS, reading)

        def too_slow() -> OrchestratorError:
            message = f"measuring {self.gpu.gpu_id} took longer than {_LONGEST_MEASUREMENT_S:g} s"
            return OrchestratorError(ErrorCode.GPU_PROBE_FAILED, message, retryable=True)

        return await bounded(read(), timeout_s=_LONGEST_MEASUREMENT_S, on_timeout=too_slow)

    @property
    def lease(self) -> GpuLease | None:
        return self._lease

    async def describe(self) -> dict[str, Any]:
        """Available versus allocated versus reserved, for people and for clients."""
        gpu = await self.measure(details=True)
        memory = self._memory.read()
        lease = self._lease
        return {
            "gpu": {
                **gpu.to_dict(),
                "safety_margin_mib": self.safety_margin_mib,
                "available_for_jobs_mib": 0 if lease else max(0, gpu.free_mib - self.safety_margin_mib),
                "lease": {"job_id": lease.job_id, "phase": lease.phase} if lease else self._foreign_lease(),
            },
            "host": {
                "ram_total_mib": memory.total_mib,
                "ram_available_mib": memory.available_mib,
                "ram_kept_free_mib": self.min_available_ram_mib,
                "cpu_slots_total": self._cpu_slots_total,
                "cpu_slots_used": len(self._cpu_holders),
            },
        }

    def _foreign_lease(self) -> dict[str, Any] | None:
        if not is_locked(gate.lock_file(self._runtime_dir, self.gpu.gpu_id)):
            return None
        return {
            "other_process": True,
            **(read_json(gate.state_file(self._runtime_dir, self.gpu.gpu_id)) or {}),
        }

    # -- taking turns -------------------------------------------------------------------

    @asynccontextmanager
    async def reserve(
        self,
        job_id: str,
        needs: Requirements,
        *,
        timeout_s: float,
        cancel: CancelToken | None = None,
        can_begin: Callable[[], bool] = lambda: False,
    ) -> AsyncIterator[GpuLease | None]:
        """Hold what ``needs`` asks for: the exclusive GPU lease, or a CPU slot (yields ``None``).
        ``can_begin`` as in ``exclusive_gpu``."""
        if needs.needs_gpu:
            async with self.exclusive_gpu(
                job_id, timeout_s=timeout_s, cancel=cancel, can_begin=can_begin
            ) as lease:
                yield lease
            return
        await bounded(
            self._cpu_slots.acquire(),
            timeout_s=timeout_s,
            cancel=cancel,
            on_timeout=lambda: OrchestratorError(
                ErrorCode.RESOURCE_WAIT_TIMEOUT,
                f"no CPU slot became free within {timeout_s:g} s",
                details={"cpu_slots": self._cpu_slots_total, "held_by": sorted(self._cpu_holders)},
                retryable=True,
            ),
        )
        self._cpu_holders.add(job_id)
        try:
            yield None
        finally:
            self._cpu_holders.discard(job_id)
            self._cpu_slots.release()

    @asynccontextmanager
    async def exclusive_gpu(
        self,
        job_id: str,
        *,
        timeout_s: float,
        cancel: CancelToken | None = None,
        to_restore: bool = False,
        can_begin: Callable[[], bool] = lambda: False,
    ) -> AsyncIterator[GpuLease]:
        """The gate stays open until the holder closes it. With ``to_restore`` the lease is wanted
        for bringing the LLM back, and no trouble with the files is a reason not to go on.

        Whoever holds the lease may lend it to the next one in the line, see ``lend_to_the_next``,
        if ``can_begin`` says that this one could make use of it at once."""
        deadline = Deadline(timeout_s)
        with self._gpu_line.place(can_begin) as our_turn:
            await bounded(
                our_turn.wait(),
                timeout_s=timeout_s,
                cancel=cancel,
                on_timeout=lambda: self._lease_timeout(timeout_s),
            )
            if self._lease is not None:
                with self._lease.lent_to(job_id):
                    log.info("gpu.lease_borrowed", gpu_id=self.gpu.gpu_id, job_id=job_id)
                    yield self._lease
                return
            lock = FileLock(gate.lock_file(self._runtime_dir, self.gpu.gpu_id))

            async def attempt() -> bool | None:
                try:
                    return lock.try_acquire() or None
                except OSError as exc:
                    if not to_restore:
                        raise
                    log.error("gpu.lock_unusable", gpu_id=self.gpu.gpu_id, error=str(exc))
                    return True

            if not await poll_until(
                attempt, deadline=deadline, interval_s=self._poll_interval_s, cancel=cancel
            ):
                raise self._lease_timeout(timeout_s)
            lease = GpuLease(
                self.gpu.gpu_id,
                job_id,
                lock,
                gate.state_file(self._runtime_dir, self.gpu.gpu_id),
                simulated=self.gpu.simulated,
            )
            try:
                lease.open_gate(gate.RESTORING if to_restore else gate.WAITING)
                self._lease = lease
                log.info("gpu.lease_acquired", gpu_id=self.gpu.gpu_id, job_id=job_id)
                yield lease
            finally:
                self._lease = None
                lease.release()
                log.info("gpu.lease_released", gpu_id=self.gpu.gpu_id, job_id=job_id)

    @property
    def next_can_begin(self) -> bool:
        """Whether there is somebody to lend the lease to."""
        return self._gpu_line.next_can_begin

    async def lend_to_the_next(self) -> None:
        """For the holder of the lease. Returns when the other one has done what it wanted."""
        await self._gpu_line.let_the_next_one_go_first()

    @property
    def somebody_waits_at_the_gate(self) -> bool:
        """The LLM server has been asked something and would like to load its model."""
        return gate.somebody_is_waiting(self._runtime_dir)

    def _lease_timeout(self, timeout_s: float) -> OrchestratorError:
        holder: dict[str, Any] | None = (
            {"job_id": self._lease.job_id, "phase": self._lease.phase}
            if self._lease
            else self._foreign_lease()
        )
        return OrchestratorError(
            ErrorCode.RESOURCE_WAIT_TIMEOUT,
            f"the GPU did not become free within {timeout_s:g} s",
            details={"gpu_id": self.gpu.gpu_id, "held_by": holder},
            hint="Another job is still running. Try again later, or cancel it.",
            retryable=True,
        )

    # -- is there room ------------------------------------------------------------------

    def fits(self, vram_mib: int, snapshot: GpuSnapshot) -> bool:
        return snapshot.free_mib >= vram_mib + self.safety_margin_mib

    async def wait_until(
        self,
        is_enough: Callable[[GpuSnapshot], bool],
        *,
        timeout_s: float,
        cancel: CancelToken | None = None,
    ) -> GpuSnapshot:
        """The last measurement, whether it was enough or time was up. Memory of a process that
        just ended comes back with a delay."""
        deadline = Deadline(timeout_s)
        pause = asyncio.sleep if cancel is None else cancel.sleep
        while not is_enough(now := await self.measure()) and not deadline.expired:
            await pause(min(self._poll_interval_s, deadline.remaining()))
        return now

    async def wait_for_vram(
        self, vram_mib: int, *, timeout_s: float, cancel: CancelToken | None = None
    ) -> GpuSnapshot:
        now = await self.wait_until(partial(self.fits, vram_mib), timeout_s=timeout_s, cancel=cancel)
        if not self.fits(vram_mib, now):
            raise await self.vram_shortage(vram_mib, now, waited_s=timeout_s)
        return now

    async def vram_shortage(
        self,
        vram_mib: int,
        now: GpuSnapshot,
        *,
        waited_s: float = 0.0,
        expected_free_mib: int | None = None,
    ) -> OrchestratorError:
        free = now.free_mib if expected_free_mib is None else expected_free_mib
        users: tuple[GpuProcess, ...] = ()
        with contextlib.suppress(Exception):  # the numbers are enough to say no
            users = (await self.measure(details=True)).processes
        whom = "the programs listed under largest_users" if users else "programs that use the graphics card"
        return OrchestratorError(
            ErrorCode.INSUFFICIENT_VRAM,
            f"{vram_mib} MiB of VRAM plus a {self.safety_margin_mib} MiB margin are needed, {free} MiB "
            + ("are free" if expected_free_mib is None else "would be free at most"),
            details={
                "required_mib": vram_mib,
                "safety_margin_mib": self.safety_margin_mib,
                "free_mib": now.free_mib,
                "expected_free_mib": expected_free_mib,
                "total_mib": now.total_mib,
                "waited_s": waited_s,
                "largest_users": [p.to_dict() for p in sorted(users, key=lambda p: -p.vram_mib)[:5]],
            },
            hint=f"Close {whom} if you want the job to run. "
            + ("" if users else "The driver does not say which ones do. ")
            + "The orchestrator never ends processes it did not start.",
            retryable=True,
        )

    def check_ram(self, ram_mib: int, *, at_best: bool = False, with_less: str = "") -> None:
        """``at_best`` asks whether it can ever fit. How much unloading the LLM gives back is
        not known in advance, so before that nothing more can be said."""
        memory = self._memory.read()
        available = memory.total_mib if at_best else memory.available_mib
        if available < ram_mib + self.min_available_ram_mib:
            raise OrchestratorError(
                ErrorCode.INSUFFICIENT_RAM,
                f"{ram_mib} MiB of RAM plus {self.min_available_ram_mib} MiB to spare are needed, "
                + (f"this computer has {available} MiB" if at_best else f"{available} MiB are available"),
                details={
                    "required_mib": ram_mib,
                    "kept_free_mib": self.min_available_ram_mib,
                    "available_mib": memory.available_mib,
                    "total_mib": memory.total_mib,
                },
                hint=(with_less if at_best else "") or None,
                retryable=not at_best,
            )
