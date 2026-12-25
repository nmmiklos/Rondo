"""Accepts jobs, runs each in its own task and tells clients how it is going.

There is no queue to look after: GPU jobs line up at the resource manager's lease, which
is first come, first served, and CPU jobs at its slots.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from local_ai_orchestrator.aio import CancelToken, Deadline
from local_ai_orchestrator.backends.base import Backend
from local_ai_orchestrator.backends.registry import BackendRegistry
from local_ai_orchestrator.capabilities import Capability, Params, parse_capability, parse_params
from local_ai_orchestrator.conductor import Conductor, Outcome
from local_ai_orchestrator.errors import ErrorCode, JobCancelled, OrchestratorError, describe_exception
from local_ai_orchestrator.logs import Log
from local_ai_orchestrator.models import Job, JobState, LlmState, new_job_id
from local_ai_orchestrator.store import JobStore

log = Log(__name__)


@dataclass
class _Active:
    """A job that somebody may be waiting for. Without a task it is one of the previous run."""

    job: Job
    cancel: CancelToken = field(default_factory=CancelToken)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None


class Scheduler:
    def __init__(
        self,
        *,
        store: JobStore,
        registry: BackendRegistry,
        conductor: Conductor,
        max_jobs: int,
    ) -> None:
        self._store = store
        self._registry = registry
        self._conductor = conductor
        self._max_jobs = max_jobs
        self._active: dict[str, _Active] = {}
        self._unsaved: dict[str, Job] = {}
        self._closing = False

    def adopt_interrupted_jobs(self) -> None:
        """Whoever still asks about a job of the previous run hears that it is being cleaned up,
        and gets the final answer only when the LLM is back, like after any other job."""
        try:
            interrupted = self._store.unfinished()
        except sqlite3.Error as exc:
            log.error("jobs.unreadable", error=str(exc))
            return
        for job in interrupted:
            self._update(self._active.setdefault(job.id, _Active(job)), stage="recovering", message="")

    def close_interrupted_jobs(self, llm: Mapping[str, LlmState]) -> None:
        """They are not started again: something that crashed the orchestrator once should not
        get a second chance unasked. If the result was already there, only the clean-up was
        interrupted, and that is done by now."""
        for active in [a for a in self._active.values() if a.task is None]:
            job = active.job
            # A journal is only gone if an earlier start has dealt with it.
            otherwise = LlmState.RESTORED if job.llm is LlmState.UNLOADED else job.llm
            outcome = Outcome(
                JobState.SUCCEEDED,
                llm=llm.get(job.id, otherwise),
                artifacts=job.artifacts,
                output=job.output,
                warnings=job.warnings,
            )
            if job.artifacts or job.output:
                outcome.warnings.append("the orchestrator was interrupted while it cleaned up after this job")
            else:
                outcome.state = JobState.FAILED
                outcome.error = OrchestratorError(
                    ErrorCode.INTERRUPTED,
                    "the orchestrator stopped before this job had a result",
                    retryable=True,
                )
            self._finish(active, outcome)

    def check(
        self, capability_name: str, raw_params: Any, backend_name: str | None = None
    ) -> tuple[Capability, Backend, Params]:
        """Whether this could be a job, and which one. Does not look at its files."""
        capability = parse_capability(capability_name)
        backend = self._registry.choose(capability, backend_name)
        return capability, backend, parse_params(capability, raw_params)

    def require_room(self) -> None:
        if self._closing:
            raise OrchestratorError(
                ErrorCode.SHUTTING_DOWN, "the orchestrator is shutting down", retryable=True
            )
        # Those that have their result already only wait for the LLM.
        count = sum(not (active.job.artifacts or active.job.output) for active in self._active.values())
        if count >= self._max_jobs:
            raise OrchestratorError(
                ErrorCode.QUEUE_FULL, f"{count} jobs are already waiting or running", retryable=True
            )

    def submit(self, capability_name: str, raw_params: Any, backend_name: str | None = None) -> Job:
        self.require_room()
        capability, backend, params = self.check(capability_name, raw_params, backend_name)
        job = Job(
            id=new_job_id(),
            capability=capability,
            backend=backend.name,
            params=params.model_dump(mode="json"),
            simulated=backend.simulated,
        )
        try:
            self._store.insert(job)
        except sqlite3.Error as exc:
            raise OrchestratorError(
                ErrorCode.INTERNAL,
                f"the job could not be stored, so it was not started: {exc}",
                hint="Check the free space on the disk.",
                retryable=True,
            ) from None
        active = self._active[job.id] = _Active(job)
        active.task = asyncio.create_task(self._run(active, backend, params), name=job.id)
        log.info("job.accepted", job_id=job.id, capability=capability.value, backend=backend.name)
        return job

    async def _run(self, active: _Active, backend: Backend, params: Params) -> None:
        job = active.job
        try:
            outcome = await self._conductor.run(
                job, backend, params, active.cancel, partial(self._update, active)
            )
        except JobCancelled as exc:
            outcome = Outcome(JobState.CANCELLED, error=exc)
        except asyncio.CancelledError:
            if self._closing:
                raise
            error = OrchestratorError(ErrorCode.INTERNAL, "the task of this job was cancelled from within")
            outcome = Outcome(JobState.FAILED, error=error)
        except Exception as exc:
            outcome = Outcome(JobState.FAILED, error=describe_exception(exc))
            if outcome.error is not None and outcome.error.code is ErrorCode.INTERNAL:
                log.exception("job.internal_error", job_id=job.id)
        self._finish(active, outcome)

    def _finish(self, active: _Active, outcome: Outcome) -> None:
        job = active.job
        self._active.pop(job.id, None)
        self._update(
            active,
            state=outcome.state,
            stage="finished",
            message="",
            progress=None,
            llm=outcome.llm,
            artifacts=outcome.artifacts,
            output=outcome.output,
            warnings=outcome.warnings,
            error=outcome.error.to_dict() if outcome.error else None,
            finished_at=time.time(),
        )
        log.info(
            "job.finished",
            job_id=job.id,
            state=job.state.value,
            llm=job.llm.value,
            error=outcome.error.code.value if outcome.error else None,
            seconds=round((job.finished_at or 0) - job.created_at, 1),
        )

    def _update(self, active: _Active, **changes: Any) -> None:
        """Never raises: it is also called while the LLM is being put back."""
        job = active.job
        for name, value in changes.items():
            setattr(job, name, value)
        job.revision += 1
        if not changes.keys() <= {"progress", "message"}:
            self._save(job)
        changed, active.changed = active.changed, asyncio.Event()
        changed.set()

    def _save(self, job: Job) -> None:
        """What cannot be saved now is kept in memory, answers questions from there, and is
        tried again together with the next one."""
        self._unsaved[job.id] = job
        for waiting in list(self._unsaved.values()):
            try:
                self._store.update(waiting)
            except Exception as exc:  # noqa: BLE001 - the history is never worth more than the LLM
                log.error("job.not_saved", job_id=waiting.id, error=f"{type(exc).__name__}: {exc}")
            else:
                del self._unsaved[waiting.id]

    # -- questions ----------------------------------------------------------------------

    def get(self, job_id: str) -> Job:
        active = self._active.get(job_id)
        job = active.job if active else self._unsaved.get(job_id) or self._store.get(job_id)
        if job is None:
            raise OrchestratorError(ErrorCode.UNKNOWN_JOB, f"there is no job {job_id!r}")
        return job

    def recent(self, limit: int) -> list[Job]:
        current = self._unsaved | {id: active.job for id, active in self._active.items()}
        return [current.get(job.id, job) for job in self._store.recent(limit)]

    def is_active(self, job_id: str) -> bool:
        return job_id in self._active

    def active(self) -> list[Job]:
        return [a.job for a in self._active.values()]

    async def wait(self, job_id: str, *, timeout_s: float, revision: int | None = None) -> Job:
        """Until the job has ended, or with ``revision`` until it differs from that, or time is up."""
        deadline = Deadline(timeout_s)
        while (active := self._active.get(job_id)) is not None and not deadline.expired:
            if revision is not None and active.job.revision != revision:
                break
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(active.changed.wait(), deadline.remaining())
        return self.get(job_id)

    def cancel(self, job_id: str, reason: str = "cancelled on request") -> Job:
        """Ask for it. The job ends once everything it changed has been put back."""
        job = self.get(job_id)
        if (active := self._active.get(job_id)) is not None:
            log.info("job.cancel_requested", job_id=job_id, reason=reason)
            active.cancel.cancel(reason)
        return job

    async def close(self, grace_s: float) -> bool:
        """Cancel everything and wait for the clean-up. ``False`` if it did not finish in time."""
        self._closing = True
        tasks = [a.task for a in self._active.values() if a.task is not None]
        for active in self._active.values():
            active.cancel.cancel("the orchestrator is shutting down")
        if not tasks:
            return True
        _, unfinished = await asyncio.wait(tasks, timeout=grace_s)
        return not unfinished
