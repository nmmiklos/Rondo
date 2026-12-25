"""Takes one job through the machine and leaves everything as it was.

    plan -> free the GPU -> start the backend -> run -> check the output
         -> stop the backend -> let others go first -> put the LLM back

Each arrow is journalled before it is taken. Whatever goes wrong on the way, the backend is
stopped and the LLM put back. If even that fails, the unfinished journal entry is handed to
the recovery manager.

Others go first because loading the LLM takes longer than most jobs. They run while the
LLM is away anyway, each like any other job and with a journal of its own. Bringing the LLM
back stays the duty of the job that has unloaded it, so no duty is ever handed over.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from local_ai_orchestrator import gate
from local_ai_orchestrator.aio import CancelToken, Deadline, bounded, on_disk, poll_until
from local_ai_orchestrator.artifacts import TIDYING_S, ArtifactStore, check_output
from local_ai_orchestrator.backends.base import Backend, JobRun, crashed
from local_ai_orchestrator.backends.process import no_more_processes, stop_owned
from local_ai_orchestrator.capabilities import Params
from local_ai_orchestrator.config import RetriesConfig, TimeoutsConfig
from local_ai_orchestrator.errors import ErrorCode, JobCancelled, OrchestratorError, describe_exception
from local_ai_orchestrator.inputs import InputFiles
from local_ai_orchestrator.journal import AWAY_FOR, FREE_VRAM, KEPT, Journal, Transition, TransitionState
from local_ai_orchestrator.logs import Log
from local_ai_orchestrator.models import Artifact, Job, JobState, LlmState
from local_ai_orchestrator.recovery import RecoveryManager
from local_ai_orchestrator.resources.manager import GpuLease, Requirements, ResourceManager
from local_ai_orchestrator.resources.probe import GpuSnapshot
from local_ai_orchestrator.services.base import UnloadResult
from local_ai_orchestrator.supervisor import ServiceSupervisor
from local_ai_orchestrator.wire import plain

log = Log(__name__)
S = TransitionState
Update = Callable[..., None]
"""``update(stage="executing")`` sets fields of the job and tells everyone who is waiting."""

_READY_POLL_S = 0.1
_RELOAD_WATCH_S = 2.0
_KILL_WAIT_S = 10.0
_MAX_MESSAGE = 300
_VRAM_NOISE_MIB = 256  # what a desktop allocates and frees all the time
_WORTH_ANOTHER_START = (ErrorCode.BACKEND_START_FAILED, ErrorCode.BACKEND_CRASHED)
_DONE = "done; the LLM comes back after the other jobs that are waiting"
_NOT_BACK = "the LLM could not be loaded again; further attempts follow in the background"


@dataclass(frozen=True)
class BackendTimeouts:
    start_s: float
    job_s: float


@dataclass(frozen=True)
class Plan:
    needs: Requirements
    release: tuple[str, ...]
    reason: str
    gpu: GpuSnapshot | None = None
    expected_free_mib: int | None = None
    ask: tuple[str, ...] = ()
    """These say that they are not loaded, and are told to unload nevertheless: a server that is
    loading its model at this moment does not say so before it is asked for something."""
    away: tuple[str, ...] = ()
    """None of these belongs on the GPU while the job runs."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "requirements": self.needs.to_dict(),
            "services_to_unload": list(self.release),
            "services_to_ask": list(self.ask),
            "reason": self.reason,
            FREE_VRAM: self.gpu.free_mib if self.gpu else None,
            "expected_free_vram_mib": self.expected_free_mib,
        }


@dataclass
class Outcome:
    state: JobState
    llm: LlmState = LlmState.UNTOUCHED
    artifacts: list[Artifact] = field(default_factory=list)
    output: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: OrchestratorError | None = None

    @property
    def went_well(self) -> bool:
        return self.state is JobState.SUCCEEDED and not self.warnings


class _Absence:
    """The LLM is away for more than one job."""

    def __init__(self, owner: str) -> None:
        self.owner = owner
        """The job that has unloaded it, lets the others go first, and loads it again."""
        self.last_job_went_well = True
        self.is_over = asyncio.Event()
        self.llm = LlmState.UNLOADED


class Conductor:
    def __init__(
        self,
        *,
        resources: ResourceManager,
        supervisor: ServiceSupervisor,
        journal: Journal,
        artifacts: ArtifactStore,
        inputs: InputFiles,
        timeouts: TimeoutsConfig,
        retries: RetriesConfig,
        recovery: RecoveryManager,
        backend_timeouts: Mapping[str, BackendTimeouts],
    ) -> None:
        self.resources = resources
        self.supervisor = supervisor
        self.artifacts = artifacts
        self.timeouts = timeouts
        self.retries = retries
        self.recovery = recovery
        self._inputs = inputs
        self._journal = journal
        self._backend_timeouts = backend_timeouts
        self.absence: _Absence | None = None
        """Set while a job lets others go first. Whoever gets the GPU then is one of those."""

    def timeouts_for(self, backend: Backend) -> BackendTimeouts:
        default = BackendTimeouts(self.timeouts.backend_start_s, self.timeouts.job_s)
        return self._backend_timeouts.get(backend.name, default)

    async def plan(self, needs: Requirements) -> Plan:
        """Decide what has to move, without moving anything. Every reason to refuse a job
        that can be known in advance is found here, while the LLM is still untouched."""
        self.resources.check_ram(needs.ram_mib, at_best=True, with_less=needs.with_less)
        if not needs.needs_gpu:
            self.resources.check_ram(needs.ram_mib)
            return Plan(needs, (), "runs on the CPU; the GPU and the LLM stay as they are")
        gpu = await self.resources.measure()
        margin = self.resources.safety_margin_mib
        if needs.vram_mib + margin > gpu.total_mib:
            raise OrchestratorError(
                ErrorCode.INSUFFICIENT_VRAM,
                f"{needs.vram_mib} MiB of VRAM plus a {margin} MiB margin never fit into {gpu.total_mib} MiB",
                details={"required_mib": needs.vram_mib, "total_mib": gpu.total_mib},
                hint=needs.with_less or None,
            )
        states = await self.supervisor.inspect()
        allowed = [name for name, service in self.supervisor.services.items() if service.control_allowed]
        if silent := [f"{name}: {states[name].detail}" for name in allowed if states[name].silent]:
            raise OrchestratorError(
                ErrorCode.SERVICE_UNREACHABLE,
                f"nobody can tell whether an LLM is using the GPU or about to: {'; '.join(silent)}",
                hint="Try again in a minute. If that does not help, the LLM server needs a look.",
                retryable=True,
            )
        holders = tuple(name for name, state in states.items() if state.holds_gpu)
        others = tuple(name for name in states if name not in holders)
        can_be_asked = (name for name in others if name in allowed and states[name].reachable)
        ask = tuple(name for name in can_be_asked if not states[name].obstacle)
        is_loading = any(s.busy and not s.loaded for s in states.values())
        if self.resources.fits(needs.vram_mib, gpu) and not is_loading:
            self.resources.check_ram(needs.ram_mib)
            why = "enough VRAM is free; nothing has to be unloaded"
            return Plan(needs, (), why, gpu, gpu.free_mib, ask, away=others)
        if not holders:
            shortage = await self.resources.vram_shortage(needs.vram_mib, gpu)
            if any(state.reachable for state in states.values()):
                shortage.hint = f"If an LLM is loading its model right now, try again soon. {shortage.hint}"
            raise shortage
        services = [self.supervisor.services[name] for name in holders]
        if locked := [s.name for s in services if not s.control_allowed]:
            raise OrchestratorError(
                ErrorCode.SERVICE_CONTROL_DISABLED,
                f"the job needs the VRAM of {', '.join(locked)}, but unloading that is not allowed",
                details={"services": locked, "required_mib": needs.vram_mib, "free_mib": gpu.free_mib},
                hint='The owner can allow it with mode = "live" and allow_control = true for that service.',
            )
        if obstacles := {name: states[name].obstacle for name in holders if states[name].obstacle}:
            raise OrchestratorError(
                ErrorCode.SERVICE_ERROR,
                "the job needs VRAM that could not be freed: "
                + "; ".join(
                    f"{name} would refuse to unload, because {why}" for name, why in obstacles.items()
                ),
                details={"required_mib": needs.vram_mib, "free_mib": gpu.free_mib},
            )
        expected: int | None = None
        if all(s.expected_vram_mib for s in services):
            expected = min(gpu.total_mib, gpu.free_mib + sum(s.expected_vram_mib for s in services))
            if expected < needs.vram_mib + margin:
                raise await self.resources.vram_shortage(needs.vram_mib, gpu, expected_free_mib=expected)
        why = f"{', '.join(holders)} must be unloaded to make room"
        return Plan(needs, holders, why, gpu, expected, ask, away=tuple(states))

    async def run(
        self, job: Job, backend: Backend, params: Params, cancel: CancelToken, update: Update
    ) -> Outcome:
        """Raises only while nothing has been touched yet. Afterwards the outcome tells everything."""
        try:
            return await self._run_reserved(job, backend, params, cancel, update)
        finally:
            await self._discard(job.id)  # not earlier: on a disk that hangs the GPU would wait as well

    async def _run_reserved(
        self, job: Job, backend: Backend, params: Params, cancel: CancelToken, update: Update
    ) -> Outcome:
        needs = backend.requirements(job.capability, params)
        patience = Deadline(self.timeouts.resource_wait_s)

        def still_busy() -> OrchestratorError:
            return OrchestratorError(
                ErrorCode.RESOURCE_WAIT_TIMEOUT,
                f"{backend.name} was still busy with another job after {patience.budget_s:g} s",
                retryable=True,
            )

        async with self.resources.reserve(
            job.id,
            needs,
            timeout_s=patience.budget_s,
            cancel=cancel,
            can_begin=lambda: backend.turn.is_free,
        ) as lease:
            absence = self.absence if lease is not None else None
            if lease is not None:
                await self.recovery.require_clear()  # first of all, because the recovery needs this lease
            run: _Run | None = None
            try:
                async with backend.turn.taken(
                    timeout_s=patience.remaining(), on_timeout=still_busy, cancel=cancel
                ):
                    run = await self._prepare(job, backend, params, cancel, update, lease, absence)
                    await run.go()
                if absence is None:  # not earlier, because the others may need the same backend
                    await run.let_others_go_first()
            finally:
                if run is not None:
                    await self._finish(run)
            if absence is not None:
                absence.last_job_went_well = run.outcome.went_well
        if absence is not None:
            await self._until_the_llm_is_back(absence, run.outcome, update)
        return run.outcome

    async def _prepare(
        self,
        job: Job,
        backend: Backend,
        params: Params,
        cancel: CancelToken,
        update: Update,
        lease: GpuLease | None,
        absence: _Absence | None,
    ) -> _Run:
        """Raises if the job cannot be done. Nothing has been touched until this returns."""
        cancel.raise_if_cancelled()
        update(state=JobState.RUNNING, started_at=time.time(), stage=S.PLANNED.value)
        if lease is not None:
            lease.close_gate()  # not a moment earlier: up to here the LLM may load its model
        plan = await self.plan(backend.requirements(job.capability, params))
        opening = partial(self.artifacts.open_staging, job.id)
        staging = await on_disk(opening, "no directory for the output could be made", cancel=cancel)
        work = JobRun(
            job_id=job.id,
            capability=job.capability,
            params=await self._with_copies(params, staging, cancel),
            staging_dir=staging,
            cancel=cancel,
            report=partial(_report, update),
        )
        transition = self._journal.begin(
            job.id,
            capability=job.capability.value,
            backend=backend.name,
            plan=plan.to_dict(),
            models=self.supervisor.models_of((*plan.release, *plan.ask)),
            **({} if absence is None else {AWAY_FOR: absence.owner}),
        )
        llm = LlmState.UNTOUCHED if absence is None else LlmState.UNLOADED
        update(llm=llm)  # not earlier: after a crash the journal is what tells that it is back
        return _Run(self, job, backend, work, update, lease, plan, transition, llm)

    async def _finish(self, run: _Run) -> None:
        try:
            await run.put_services_back()
        finally:
            if not run.transition.is_finished:
                self.recovery.adopt(run.transition)

    async def _until_the_llm_is_back(self, absence: _Absence, outcome: Outcome, update: Update) -> None:
        """Whoever has asked for this job is going to talk to the LLM next."""
        is_next = f"{outcome.state.value}; the LLM is being loaded again"
        update(message=_DONE if outcome.went_well else is_next)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(absence.is_over.wait(), self.timeouts.resource_wait_s)
        # If this job has tried that itself, it is not the last word, and is said again if it stays true.
        outcome.warnings = [warning for warning in outcome.warnings if warning != _NOT_BACK]
        outcome.llm = absence.llm
        if not absence.is_over.is_set():
            outcome.warnings.append("the LLM is still away for other jobs")
        elif absence.llm is LlmState.RESTORE_FAILED:
            outcome.warnings.append(_NOT_BACK)

    async def _with_copies(self, params: Params, staging: Path, cancel: CancelToken) -> Params:
        if not params.input_files:
            return params
        copying = partial(self._inputs.copy, params, staging)
        return await on_disk(copying, "the input files could not be read", cancel=cancel)

    async def _discard(self, job_id: str) -> None:
        discarding = partial(self.artifacts.discard, job_id)
        try:
            await on_disk(discarding, "leftovers could not be removed", timeout_s=TIDYING_S)
        except Exception as exc:  # noqa: BLE001 - no reason to lose the result; the next start removes them
            log.error("job.leftovers", job_id=job_id, error=describe_exception(exc).message)


def _report(update: Update, fraction: float | None, message: str) -> None:
    """Whatever a backend passes here has to fit into the answers that clients get."""
    try:
        progress = None if fraction is None else min(1.0, max(0.0, float(fraction)))
    except (TypeError, ValueError):
        progress = None
    update(progress=progress, message=plain(str(message))[:_MAX_MESSAGE])


class _Run:
    def __init__(
        self,
        conductor: Conductor,
        job: Job,
        backend: Backend,
        work: JobRun,
        update: Update,
        lease: GpuLease | None,
        plan: Plan,
        transition: Transition,
        llm: LlmState,
    ) -> None:
        self._c = conductor
        self._job = job
        self._backend = backend
        self._work = work
        self._cancel = work.cancel
        self._update = update
        self._lease = lease
        self._plan = plan
        self.transition = transition
        self.outcome = Outcome(JobState.SUCCEEDED, llm)
        self._services_announced = False
        self._away: Deadline | None = None
        """Runs from the moment in which the first LLM was unloaded."""
        self._absence: _Absence | None = None
        self._backend_started = False
        self._free_mib: int | None = None
        """What was measured last."""
        self._free_before_backend: int | None = None
        self._reload_watch: asyncio.Task[None] | None = None
        self._loaded_meanwhile = False

    async def go(self) -> None:
        """Up to the point where the GPU is free again. ``put_services_back`` has to follow."""
        outcome = self.outcome
        try:
            await self._free_the_gpu()
            await self._start_backend()
            await self._do_the_job()
        except JobCancelled as exc:
            outcome.state, outcome.error = JobState.CANCELLED, exc
        except Exception as exc:
            outcome.state, outcome.error = JobState.FAILED, describe_exception(exc)
            if outcome.error.code is ErrorCode.INTERNAL:
                log.exception("job.internal_error", job_id=self._job.id)
        finally:
            await self._stop_backend()

    # -- the way there ------------------------------------------------------------------

    async def _free_the_gpu(self) -> None:
        if names := (*self._plan.ask, *self._plan.release):  # what is loaded can answer until its turn
            assert self._lease is not None
            waiting = list(names)
            models = self._c.supervisor.models_of(names)
            self._record(S.RELEASING_SERVICES, services=waiting, models=models)
            self._services_announced = True
            deadline = Deadline(self._c.timeouts.llm_idle_wait_s)
            try:
                while waiting:
                    name = waiting.pop(0)
                    result = await self._c.supervisor.release(
                        name, self.transition, self._lease, deadline=deadline, cancel=self._cancel
                    )
                    if result is UnloadResult.UNLOADED:
                        self._away = self._away or Deadline(self._c.timeouts.llm_away_s)
                        self._update(llm=LlmState.UNLOADED)
            finally:
                for name in waiting:  # their turn never came, so there is nothing to put back
                    self.transition.note("service not asked", service=name, result=KEPT)
            self._record(S.SERVICES_RELEASED)
        if self._plan.away:
            self._reload_watch = asyncio.create_task(self._watch_for_reload(self._plan.away))
        if self._plan.needs.needs_gpu:
            measured = await self._c.resources.wait_for_vram(
                self._plan.needs.vram_mib, timeout_s=self._c.timeouts.vram_release_s, cancel=self._cancel
            )
            self._free_before_backend = self._free_mib = measured.free_mib
        self._c.resources.check_ram(self._plan.needs.ram_mib)

    async def _start_backend(self) -> None:
        limit = self._c.timeouts_for(self._backend).start_s
        deadline = Deadline(limit)  # shared by all attempts: the LLM is away the whole time
        attempts = self._c.retries.backend_start_attempts
        for attempt in range(1, attempts + 1):
            self._cancel.raise_if_cancelled()
            self._record(S.STARTING_BACKEND, backend=self._backend.name, attempt=attempt, **self._free_vram())
            self._backend_started = True
            try:
                await self._start_once(deadline, limit)
            except OrchestratorError as exc:
                if exc.code not in _WORTH_ANOTHER_START or attempt == attempts or deadline.expired:
                    raise
                await self._stop_backend()
                if self._backend.turn.abandoned:
                    raise  # it is still at this attempt, and would ruin the next one
                self.transition.note("the backend did not start, trying again", error=exc.message)
            else:
                self._record(S.BACKEND_READY)
                return

    async def _start_once(self, deadline: Deadline, limit: float) -> None:
        def too_slow() -> OrchestratorError:
            return OrchestratorError(
                ErrorCode.BACKEND_START_TIMEOUT, f"{self._backend.name} was not ready within {limit:g} s"
            )

        async def ready() -> bool | None:
            return await self._backend.is_ready() or None

        await bounded(
            self._backend.start(self._work),
            timeout_s=deadline.remaining(),
            on_timeout=too_slow,
            cancel=self._cancel,
            abandoned=self._backend.turn.abandoned,
        )
        found = await bounded(
            poll_until(ready, deadline=deadline, interval_s=_READY_POLL_S),
            timeout_s=deadline.remaining() + 1,
            on_timeout=too_slow,
            cancel=self._cancel,
            interrupted_by=self._crash(),
            abandoned=self._backend.turn.abandoned,
        )
        if not found:
            raise too_slow()

    async def _do_the_job(self) -> None:
        limit = self._c.timeouts_for(self._backend).job_s
        self._record(S.EXECUTING)
        result = await bounded(
            self._backend.execute(self._work),
            timeout_s=limit,
            on_timeout=lambda: OrchestratorError(
                ErrorCode.JOB_TIMEOUT, f"{self._backend.name} did not finish within {limit:g} s"
            ),
            cancel=self._cancel,
            interrupted_by=self._crash(),
            abandoned=self._backend.turn.abandoned,
        )
        if not result.drafts and not result.output:
            raise OrchestratorError(ErrorCode.INVALID_ARTIFACT, f"{self._backend.name} returned nothing")
        output = check_output(result.output)
        checking = partial(self._c.artifacts.check, self._job, result.drafts)
        artifacts = await on_disk(checking, "the output could not be checked")
        if artifacts:
            await on_disk(partial(self._c.artifacts.publish, self._job), "the output could not be published")
        self.outcome.artifacts, self.outcome.output = artifacts, output
        # From here on the job has succeeded, even if nothing more can be written down.
        self._update(stage=S.EXECUTED.value, artifacts=artifacts, output=output)
        self.transition.record_if_possible(S.EXECUTED, artifacts=[a.path for a in artifacts])

    async def _crash(self) -> OrchestratorError:
        return crashed(self._backend.name, await self._backend.unexpected_exit())

    async def _watch_for_reload(self, names: tuple[str, ...]) -> None:
        """A chat message makes the LLM server load its model, and then both want the same
        memory. That cannot be prevented from here (the gate does), but it can be named."""
        while True:
            await asyncio.sleep(_RELOAD_WATCH_S)
            states = await self._c.supervisor.inspect()
            if back := [name for name in names if states[name].loaded]:
                self._loaded_meanwhile = True
                self.transition.note("service was loaded by another request", services=back)
                self._warn(
                    f"{', '.join(back)} was asked something during the job and loaded its model, so "
                    "both competed for VRAM. The load gate in docs/strata-integration.md prevents this, "
                    "but only until its --wait is over."
                )
                return

    # -- the way back -------------------------------------------------------------------

    async def _stop_backend(self) -> None:
        if not self._backend_started:
            return
        self._mention(S.STOPPING_BACKEND)
        limit = self._c.timeouts.backend_stop_s
        try:
            await bounded(
                self._backend.stop(),
                timeout_s=limit,
                on_timeout=lambda: OrchestratorError(
                    ErrorCode.BACKEND_FAILED, f"it was still running after {limit:g} s"
                ),
                abandoned=self._backend.turn.abandoned,
            )
        except Exception as exc:  # noqa: BLE001 - the LLM must come back even if this went wrong
            self._warn(f"{self._backend.name} did not stop cleanly: {describe_exception(exc).message}")
        await self._end_survivors()
        if self._free_before_backend is not None:
            await self._see_vram_released(self._free_before_backend - _VRAM_NOISE_MIB)
        self._mention(S.BACKEND_STOPPED, **self._free_vram())
        self._backend_started = False

    async def _see_vram_released(self, wanted: int) -> None:
        def is_over(gpu: GpuSnapshot) -> bool:  # what the LLM has taken again does not become free
            return gpu.free_mib >= wanted or self._loaded_meanwhile

        timeout_s = self._c.timeouts.vram_release_s
        self._free_mib = None
        try:
            measured = await self._c.resources.wait_until(is_over, timeout_s=timeout_s)
        except Exception as exc:  # noqa: BLE001 - as above
            self._warn(f"the VRAM could not be measured: {describe_exception(exc).message}")
            return
        self._free_mib = measured.free_mib
        if not is_over(measured):
            self._warn(f"some VRAM was still in use {timeout_s:g} s after {self._backend.name} stopped")

    async def _end_survivors(self) -> None:
        """A process that ``stop`` left behind, or had no time to kill, would share the GPU
        with the LLM and with the next job. The marker makes sure that it is one of ours."""
        name = self._backend.name
        if self._backend.turn.abandoned:
            no_more_processes(self._job.id)
        try:
            count = await bounded(
                stop_owned(self._job.id, grace_s=0),
                timeout_s=_KILL_WAIT_S,
                on_timeout=lambda: OrchestratorError(ErrorCode.BACKEND_FAILED, "not even SIGKILL ends it"),
            )
        except Exception as exc:  # noqa: BLE001 - as above
            self._warn(f"a process of {name} is still running: {describe_exception(exc).message}")
        else:
            if count:
                self._warn(f"{name} left {count} process(es) running, which were killed")

    async def let_others_go_first(self) -> None:
        """Jobs that wait for the GPU can have it now. To load the LLM in between would only mean
        that the next one unloads it again. Never raises, because this job has succeeded."""
        if self._away is None or not self.outcome.went_well:
            return
        self._stop_watching()  # each of them does that for itself
        absence = self._absence = self._c.absence = _Absence(self._job.id)
        try:
            while self._c.resources.next_can_begin and await self._llm_can_stay_away():
                self.transition.note("the LLM stays away for the next job")
                self._update(message=_DONE)
                absence.last_job_went_well = False  # unless that job says something else
                await self._c.resources.lend_to_the_next()
                if not absence.last_job_went_well:
                    return
        except Exception:
            log.exception("job.others_could_not_go_first", job_id=self._job.id)
        finally:
            self._c.absence = None

    async def _llm_can_stay_away(self) -> bool:
        assert self._away is not None
        states = await self._c.supervisor.inspect()
        services = [states[name] for name in self.transition.released_services]
        return (
            all(service.reachable and not service.holds_gpu for service in services)
            and not self._away.expired
            and not self._cancel.cancelled
            and not self._c.resources.somebody_waits_at_the_gate
        )

    async def put_services_back(self) -> None:
        try:
            await self._put_services_back()
            if self._absence is not None:  # one of the others may have tried that in vain
                await self._c.recovery.look_again()
        finally:
            if self._absence is not None:
                self._absence.llm = self.outcome.llm
                self._absence.is_over.set()

    async def _put_services_back(self) -> None:
        outcome = self.outcome
        self._stop_watching()
        if self._services_announced:
            names = self.transition.released_services
            self._mention(S.RESTORING_SERVICES, services=names)
            assert self._lease is not None
            if names:  # otherwise it is not ours to open: the LLM may be away for another job
                self._lease.open_gate(gate.RESTORING)
            report = await self._c.supervisor.restore(names, self.transition)
            await self._measure_for_the_journal()
            if report.failed:
                outcome.llm = LlmState.RESTORE_FAILED
                errors = {name: error.message for name, error in report.failed.items()}
                self.transition.record_if_possible(S.RESTORE_FAILED, errors=errors, **self._free_vram())
                self._warn(_NOT_BACK)
                return
            if report.loaded or self._away is not None:
                outcome.llm = LlmState.RESTORED
        self.transition.record_if_possible(
            S.COMPLETED, outcome=outcome.state.value, llm=outcome.llm.value, **self._free_vram()
        )

    def _stop_watching(self) -> None:
        if self._reload_watch is not None:
            self._reload_watch.cancel()

    # -- bookkeeping --------------------------------------------------------------------

    def _free_vram(self) -> dict[str, int]:
        """For the journal. A driver that keeps a little from every job does not make any of them
        fail for a long time, but it shows when these numbers are compared from job to job."""
        return {} if self._free_mib is None else {FREE_VRAM: self._free_mib}

    async def _measure_for_the_journal(self) -> None:
        """Nothing depends on it, so it only happens when nothing is left to do."""
        self._free_mib = None
        try:
            self._free_mib = (await self._c.resources.measure()).free_mib
        except Exception as exc:  # noqa: BLE001 - see above
            log.warning("job.vram_not_measured", job_id=self._job.id, error=str(exc))

    def _record(self, state: TransitionState, **data: Any) -> None:
        self.transition.record(state, **data)
        self._update(stage=state.value)

    def _mention(self, state: TransitionState, **data: Any) -> None:
        """For the way back, where nothing that is only said may keep anything from being done."""
        try:
            self.transition.record_if_possible(state, **data)
            self._update(stage=state.value, progress=None, message="")
        except Exception:
            log.exception("job.step_not_mentioned", job_id=self._job.id, state=state.value)

    def _warn(self, message: str) -> None:
        log.warning("job.warning", job_id=self._job.id, message=message)
        self.outcome.warnings.append(message)
