"""Puts the parts together and answers the questions clients may ask."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from functools import partial
from pathlib import Path
from typing import Any

from local_ai_orchestrator import __version__
from local_ai_orchestrator.aio import CancelToken, Deadline, bounded, on_disk
from local_ai_orchestrator.artifacts import TIDYING_S, ArtifactStore
from local_ai_orchestrator.backends.base import Backend, BackendContext
from local_ai_orchestrator.backends.registry import BackendRegistry, create
from local_ai_orchestrator.capabilities import PARAMS, Capability, Params
from local_ai_orchestrator.conductor import BackendTimeouts, Conductor
from local_ai_orchestrator.config import Config
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.inputs import InputFiles
from local_ai_orchestrator.journal import Journal
from local_ai_orchestrator.logs import Log
from local_ai_orchestrator.models import Job
from local_ai_orchestrator.paths import Paths, default_data_dir
from local_ai_orchestrator.recovery import RecoveryManager
from local_ai_orchestrator.resources.manager import ResourceManager
from local_ai_orchestrator.resources.probe import (
    AmdGpuProbe,
    GpuProbe,
    HostMemoryProbe,
    MockGpu,
    MockHostMemory,
    NvidiaGpuProbe,
    ProcMeminfo,
    TorchGpuProbe,
)
from local_ai_orchestrator.scheduler import Scheduler
from local_ai_orchestrator.services.base import ManagedService
from local_ai_orchestrator.services.mock import MockLlmService
from local_ai_orchestrator.services.strata import StrataService
from local_ai_orchestrator.store import JobStore
from local_ai_orchestrator.supervisor import ServiceSupervisor

log = Log(__name__)
_KEPT_LOGS = 50
_GPU_START_S = 90.0  # longer than any probe takes to give up by itself
_GPU_END_S = 5.0  # the same


@contextmanager
def _housekeeping() -> Iterator[None]:
    try:
        yield
    except Exception:
        log.exception("start.housekeeping_failed")


def paths_for(config: Config) -> Paths:
    """A simulation gets directories of its own, so that its journal, its jobs and its locks
    can never be taken for real ones."""
    chosen = Paths(config.paths.state_dir, config.paths.runtime_dir, config.paths.artifact_dir)
    if config.simulated:
        return Paths(*(d / "dry-run" for d in (chosen.state_dir, chosen.runtime_dir, chosen.artifact_dir)))
    return chosen


def _gpu_for(config: Config) -> GpuProbe:
    if config.simulated:
        return MockGpu(config.gpu.mock_total_mib, config.gpu.mock_baseline_mib)
    if config.gpu.probe == "nvidia":
        return NvidiaGpuProbe(config.gpu.pci_address)
    if config.gpu.probe == "torch":
        return TorchGpuProbe(config.gpu.python or default_data_dir() / "comfyui/venv/bin/python")
    return AmdGpuProbe(config.gpu.pci_address)


async def find_gpu(config: Config, cancel: CancelToken) -> GpuProbe:
    """The first answer of a driver can take a minute, or never come. Whoever has an event loop that
    listens to signals asks here, and gives the probe to the orchestrator."""

    asking = asyncio.to_thread(partial(_gpu_for, config))
    too_slow = partial(_no_answer_within, _GPU_START_S)
    return await bounded(asking, timeout_s=_GPU_START_S, on_timeout=too_slow, cancel=cancel)


def _no_answer_within(seconds: float) -> OrchestratorError:
    return OrchestratorError(
        ErrorCode.GPU_PROBE_FAILED, f"the graphics card did not answer within {seconds:g} s"
    )


def _services_for(config: Config, gpu: GpuProbe) -> list[ManagedService]:
    services: list[ManagedService] = []
    for entry in config.services:
        if isinstance(gpu, MockGpu):
            services.append(
                MockLlmService(
                    entry.name,
                    gpu,
                    vram_mib=entry.expected_vram_mib or 15_000,
                    model=entry.model,
                    control_allowed=config.dry_run or entry.allow_control,
                    loaded=not services,  # they would not fit side by side on the real card either
                    load_delay_s=0.3,
                )
            )
        else:
            assert entry.base_url and entry.model  # the configuration has checked this
            services.append(
                StrataService(
                    entry.name,
                    base_url=entry.base_url,
                    model=entry.model,
                    api_key_file=entry.api_key_file,
                    expected_vram_mib=entry.expected_vram_mib,
                    control_allowed=entry.allow_control,
                    unload_timeout_s=config.timeouts.llm_unload_s,
                    load_timeout_s=config.timeouts.llm_load_s,
                )
            )
    return services


def _open_store(path: Path) -> tuple[JobStore, str]:
    """A history that cannot be used must not keep the orchestrator from starting: it may have
    an LLM to bring back. It works without one then, and says so in its status."""
    try:
        return JobStore(path), ""
    except (sqlite3.Error, OrchestratorError) as exc:
        problem = f"the job history is not saved, because {path} cannot be used: {exc}"
        log.error("store.unusable", error=problem)
        return JobStore(":memory:"), problem


class Orchestrator:
    def __init__(
        self,
        config: Config,
        *,
        gpu: GpuProbe | None = None,
        memory: HostMemoryProbe | None = None,
        services: Iterable[ManagedService] | None = None,
        backends: Iterable[Backend] | None = None,
    ) -> None:
        """The keyword arguments replace what the configuration would create. All but the first are
        for tests."""
        self.config = config
        self.paths = paths_for(config)
        self.paths.create()
        self.gpu = gpu or _gpu_for(config)
        self._started_at = time.monotonic()
        limits, timeouts, retries = config.limits, config.timeouts, config.retries

        self.resources = ResourceManager(
            self.gpu,
            memory or (MockHostMemory() if self.gpu.simulated else ProcMeminfo()),
            self.paths.runtime_dir,
            safety_margin_mib=config.gpu.safety_margin_mib,
            min_available_ram_mib=limits.min_available_ram_mib,
            cpu_slots=limits.cpu_slots,
        )
        self.supervisor = ServiceSupervisor(
            _services_for(config, self.gpu) if services is None else services,
            load_attempts=retries.llm_load_attempts,
            load_backoff_s=retries.llm_load_backoff_s,
            longest_unload_s=timeouts.llm_unload_s,
            longest_load_s=timeouts.llm_load_s,
        )
        enabled = [b for b in config.backends if b.enabled]
        context = BackendContext(gpu=self.gpu, log_dir=self.paths.log_dir)
        self.registry = BackendRegistry(
            (create(b, context) for b in enabled) if backends is None else backends,
            simulated_only=config.dry_run,
        )
        self.journal = Journal(self.paths.journal_dir)
        self.artifacts = ArtifactStore(
            self.paths.artifact_dir, self.paths.staging_dir, max_bytes=limits.max_artifact_mib * 1024 * 1024
        )
        self.recovery = RecoveryManager(
            journal=self.journal,
            supervisor=self.supervisor,
            resources=self.resources,
            registry=self.registry,
            retry_delays_s=retries.recovery_delays_s,
            stop_timeout_s=timeouts.backend_stop_s,
            lease_timeout_s=timeouts.llm_load_s,
        )
        self._inputs = InputFiles(
            (self.paths.artifact_dir, *config.paths.input_dirs), limits.max_artifact_mib * 1024 * 1024
        )
        self.conductor = Conductor(
            resources=self.resources,
            supervisor=self.supervisor,
            journal=self.journal,
            artifacts=self.artifacts,
            inputs=self._inputs,
            timeouts=timeouts,
            retries=retries,
            recovery=self.recovery,
            backend_timeouts={
                b.name: BackendTimeouts(
                    b.start_timeout_s or timeouts.backend_start_s, b.job_timeout_s or timeouts.job_s
                )
                for b in enabled
            },
        )
        self._store, self._history_problem = _open_store(self.paths.database)
        self.scheduler = Scheduler(
            store=self._store,
            registry=self.registry,
            conductor=self.conductor,
            max_jobs=limits.max_queued_jobs,
        )

    async def start(self) -> None:
        """Clean up after the last run. Only one process may do this: the caller holds the
        daemon lock, otherwise it would "recover" jobs that are still running elsewhere.

        The LLM comes first and needs nothing but the journal. All the rest is housekeeping,
        and no trouble with it is a reason not to start.
        """
        self.scheduler.adopt_interrupted_jobs()
        llm = await self.recovery.recover_at_start()
        self.scheduler.close_interrupted_jobs(llm)
        keep = self.config.limits.keep_jobs
        for tidy_up in (
            self._discard_old_logs,
            partial(self.journal.prune, keep),
            partial(self._store.prune, keep),
        ):
            with _housekeeping():
                tidy_up()
        with _housekeeping():  # CPU jobs did not have to wait for us, so some files are in use
            old_files = partial(self.artifacts.discard_leftovers, self.scheduler.is_active)
            await on_disk(old_files, "old files could not be removed", timeout_s=TIDYING_S)

    def _discard_old_logs(self) -> None:
        logs = sorted(self.paths.log_dir.glob("*.log"), key=lambda p: p.name)
        for old in logs[:-_KEPT_LOGS]:
            old.unlink(missing_ok=True)

    async def close(self, grace: Deadline | None = None) -> bool:
        """Cancel the jobs and bring the LLM back. ``False`` if that did not work in time; the
        journal then tells the next start what is left to do."""
        grace = grace or Deadline(self.config.timeouts.shutdown_grace_s)
        jobs_ended = await self.scheduler.close(grace.remaining())
        llm_is_back = await self.recovery.close(grace.remaining())
        if jobs_ended:
            self._store.close()
        with suppress(OrchestratorError):  # what is left of it ends with this process
            too_slow = partial(_no_answer_within, _GPU_END_S)
            await bounded(asyncio.to_thread(self.gpu.close), timeout_s=_GPU_END_S, on_timeout=too_slow)
        return jobs_ended and llm_is_back

    # -- what clients may ask -------------------------------------------------------------

    async def status(self) -> dict[str, Any]:
        states = await self.supervisor.inspect()
        services = self.supervisor.services
        active = self.scheduler.active()
        problem = {"history_problem": self._history_problem} if self._history_problem else {}
        return {
            "version": __version__,
            "mode": self.config.mode,
            "pid": os.getpid(),
            "uptime_s": round(time.monotonic() - self._started_at, 1),
            **problem,
            "recovery": self.recovery.describe(),
            "services": {
                name: {
                    "model": services[name].model,
                    "simulated": services[name].simulated,
                    "control_allowed": services[name].control_allowed,
                    **state.to_dict(),
                }
                for name, state in states.items()
            },
            "jobs": [job.public(brief=True) for job in active],
        }

    def list_backends(self) -> dict[str, Any]:
        usable = self.registry.usable()
        return {
            "backends": [self.registry.info(b).to_dict() for b in self.registry],
            "usable_capabilities": {
                capability.value: {
                    "backends": [b.name for b in backends],
                    "params_schema": PARAMS[capability].model_json_schema(),
                }
                for capability, backends in usable.items()
            },
        }

    async def inspect_resources(self) -> dict[str, Any]:
        return await self.resources.describe()

    async def _check(
        self, capability: str, params: dict[str, Any], backend: str | None
    ) -> tuple[Capability, Backend, Params]:
        """All of this counts only when the job begins, but a mistake should be noticed at once."""
        wanted, chosen, checked = self.scheduler.check(capability, params, backend)
        chosen.requirements(wanted, checked)
        if checked.input_files:
            await on_disk(partial(self._inputs.check, checked), "the input files could not be checked")
        return wanted, chosen, checked

    async def submit_job(self, capability: str, params: dict[str, Any], backend: str | None) -> Job:
        self.scheduler.require_room()  # first, because to look at files can take long
        await self._check(capability, params, backend)
        return self.scheduler.submit(capability, params, backend)

    async def plan_job(self, capability: str, params: dict[str, Any], backend: str | None) -> dict[str, Any]:
        """What ``submit_job`` would decide right now, and nothing it would do."""
        wanted, chosen, checked = await self._check(capability, params, backend)
        plan = await self.conductor.plan(chosen.requirements(wanted, checked))
        limits = self.conductor.timeouts_for(chosen)
        return {
            "backend": chosen.name,
            "simulated": chosen.simulated,
            **plan.to_dict(),
            "recovery": self.recovery.describe()["state"],  # GPU jobs are refused unless it is "ok"
            "backend_start_timeout_s": limits.start_s,
            "job_timeout_s": limits.job_s,
        }

    def recover(self, *, dismiss: bool) -> dict[str, Any]:
        if dismiss:
            self.recovery.dismiss()
        elif self.recovery.describe()["pending"]:
            self.recovery.retry_now()
        return self.recovery.describe()

    def transitions(self, limit: int) -> dict[str, Any]:
        newest = sorted(self.journal, key=lambda t: t.entries[0].at, reverse=True)[:limit]
        return {"transitions": [t.to_dict(entries=False) for t in newest]}

    def transition(self, transition_id: str) -> dict[str, Any]:
        found = self.journal.load(transition_id)
        if found is None:
            raise OrchestratorError(ErrorCode.UNKNOWN_JOB, f"there is no journal for {transition_id!r}")
        return found.to_dict()
