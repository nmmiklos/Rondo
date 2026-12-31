"""The contract between the orchestrator and a backend.

The orchestrator decides when a backend may run and guarantees that ``stop`` is called.
The backend knows how to run. It never talks to the LLM service, the scheduler or the
resource manager, which is why a new one needs no change in any of them.
"""

from __future__ import annotations

import asyncio
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict

from local_ai_orchestrator.aio import CancelToken, Turn
from local_ai_orchestrator.artifacts import Draft
from local_ai_orchestrator.backends.process import LAST_WORDS
from local_ai_orchestrator.capabilities import Capability, Params
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.resources.manager import Requirements
from local_ai_orchestrator.resources.probe import GpuProbe


class Availability(StrEnum):
    AVAILABLE = "available"
    """Works, and has been exercised for real."""
    UNTRIED = "untried"
    """Should work here, but nobody has seen that yet; the reason says what is new to it."""
    SIMULATED = "simulated"
    """Runs, but produces test data instead of real output."""
    PLANNED = "planned"
    """An interface without an implementation."""
    UNAVAILABLE = "unavailable"
    """Implemented, but it cannot run here or now; the reason says why."""

    @property
    def is_usable(self) -> bool:
        return self in (Availability.AVAILABLE, Availability.UNTRIED, Availability.SIMULATED)


@dataclass(frozen=True)
class BackendInfo:
    name: str
    kind: str
    capabilities: frozenset[Capability]
    availability: Availability
    summary: str
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "capabilities": sorted(self.capabilities),
            "availability": self.availability.value,
            "summary": self.summary,
        }
        if self.reason:
            out["reason"] = self.reason
        return out


@dataclass(frozen=True)
class BackendContext:
    """What the orchestrator provides to every backend."""

    gpu: GpuProbe
    log_dir: Path


@dataclass(frozen=True)
class JobRun:
    """One job, from the backend's point of view."""

    job_id: str
    """Also the ownership marker for every process the backend starts."""
    capability: Capability
    params: Params
    staging_dir: Path
    """The only place where output may be written."""
    cancel: CancelToken
    report: Callable[[float | None, str], None]
    """``report(0.4, "step 2 of 4")``; the fraction may be ``None``."""


@dataclass(frozen=True)
class Result:
    drafts: tuple[Draft, ...] = ()
    output: dict[str, Any] = field(default_factory=dict)
    """Small structured results that are not files, such as a transcript."""


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Backend(ABC):
    """There is one object per configured backend, and it gets one job at a time, so it may keep
    the state of that job in itself."""

    kind: ClassVar[str]
    capabilities: ClassVar[frozenset[Capability]]
    options_model: ClassVar[type[Options]] = Options
    summary: ClassVar[str]
    simulated: ClassVar[bool] = False

    def __init__(self, name: str, options: Any, context: BackendContext) -> None:
        self.name = name
        self.options = options
        self.context = context
        self.turn = Turn()
        """The orchestrator's: whoever calls ``start`` and the like has to hold it."""

    def availability(self) -> tuple[Availability, str]:
        """Cheap and free of side effects. Say why whenever the answer is not a plain yes."""
        return (Availability.SIMULATED if self.simulated else Availability.AVAILABLE), ""

    @abstractmethod
    def requirements(self, capability: Capability, params: Params) -> Requirements:
        """The peak need of this job. No VRAM means that the LLM can stay where it is.

        Also the place to refuse parameters that this backend cannot honour: it is asked before
        the job is accepted, and again before anything is touched."""

    @abstractmethod
    async def start(self, run: JobRun) -> None:
        """Begin starting up. May return before the backend is ready."""

    async def is_ready(self) -> bool:
        return True

    @abstractmethod
    async def execute(self, run: JobRun) -> Result:
        """Do the job. Runs under a timeout and is cancelled like any coroutine."""

    async def unexpected_exit(self) -> str:
        """Return a description once the backend has died on its own; until then, wait."""
        return await asyncio.Future()

    @abstractmethod
    async def stop(self) -> None:
        """Release everything, above all VRAM. Called after every start, also after a failed
        or a cancelled one, and possibly twice. Must work however broken the backend is."""

    async def clean_up_after_crash(self, job_id: str) -> None:  # noqa: B027 - optional on purpose
        """The orchestrator died while ``job_id`` was running and has just been started again.

        Processes started through ``SupervisedProcess`` are already gone at this point. Only
        a backend that lives outside, for example as a shared server, has something to do.
        If it fails, every further attempt to bring the LLM back calls it again. It is never
        called while another job uses this backend.
        """


_OUT_OF_MEMORY = re.compile(
    r"out of memory|OutOfMemory|bad_alloc|cannot allocate memory|VRAM grow failed",  # the last is ComfyUI's
    re.IGNORECASE,
)


def out_of_memory(name: str, how: str) -> OrchestratorError:
    how, details = _without_last_words(how)
    return OrchestratorError(
        ErrorCode.BACKEND_OUT_OF_MEMORY,
        f"{name} ran out of memory: {how}",
        details=details,
        hint="Close other programs that use the GPU. A smaller picture also needs less, but a shorter song "
        "hardly does.",
    )


def crashed(name: str, how: str) -> OrchestratorError:
    """``how`` usually ends with the last output, which tells an allocation failure apart."""
    if _OUT_OF_MEMORY.search(how):
        return out_of_memory(name, how)
    how, details = _without_last_words(how)
    return OrchestratorError(
        ErrorCode.BACKEND_CRASHED, f"{name} ended unexpectedly: {how}", details=details, retryable=True
    )


def failed(name: str, how: str, said: str) -> OrchestratorError:
    """For a backend that is alive and reports a failure in its own words."""
    if _OUT_OF_MEMORY.search(f"{how} {said}"):
        return out_of_memory(name, how + LAST_WORDS + said)
    return OrchestratorError(ErrorCode.BACKEND_FAILED, f"{name} {how}", details={"last_output": said})


def _without_last_words(how: str) -> tuple[str, dict[str, Any]]:
    """Many programs print the prompt. Whoever asked for the job may see that again, but messages
    also go to the journal and to the log, where prompts do not belong."""
    how, _, last_words = how.partition(LAST_WORDS)
    return how, {"last_output": last_words} if last_words else {}
