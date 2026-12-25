"""The complete list of what a client can ask the daemon, with every argument validated.

There is deliberately nothing here that takes a command, a program or a service name.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_ai_orchestrator.capabilities import Name, explain
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.orchestrator import Orchestrator

MAX_WAIT_S = 60.0
JobId = Annotated[str, Field(pattern=r"^job-\d{8}-\d{6}-[0-9a-f]{6}$")]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Nothing(_Request):
    pass


class JobRequest(_Request):
    capability: str = Field(max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)
    backend: Name | None = None


class JobRef(_Request):
    job_id: JobId


class WaitJob(JobRef):
    revision: int | None = None
    """Return as soon as the job differs from this revision. Without it: only when it has ended."""
    timeout_s: float = Field(MAX_WAIT_S, ge=0, le=MAX_WAIT_S)


class Page(_Request):
    limit: int = Field(20, ge=1, le=100)


class TransitionRef(_Request):
    transition_id: JobId


class Recover(_Request):
    dismiss: bool = False


class Api:
    def __init__(self, orchestrator: Orchestrator) -> None:
        self._o = orchestrator
        self._methods: dict[str, tuple[type[_Request], Callable[[Any], Awaitable[dict[str, Any]]]]] = {
            "get_status": (Nothing, self._get_status),
            "list_backends": (Nothing, self._list_backends),
            "inspect_resources": (Nothing, self._inspect_resources),
            "plan_job": (JobRequest, self._plan_job),
            "submit_job": (JobRequest, self._submit_job),
            "get_job": (JobRef, self._get_job),
            "wait_job": (WaitJob, self._wait_job),
            "cancel_job": (JobRef, self._cancel_job),
            "list_jobs": (Page, self._list_jobs),
            "list_transitions": (Page, self._list_transitions),
            "get_transition": (TransitionRef, self._get_transition),
            "recover": (Recover, self._recover),
        }

    async def call(self, method: str, params: Any) -> dict[str, Any]:
        if method not in self._methods:
            raise OrchestratorError(
                ErrorCode.INVALID_REQUEST,
                f"unknown method {method!r}",
                details={"known": sorted(self._methods)},
            )
        model, handler = self._methods[method]
        try:
            request = model.model_validate(params)
        except ValidationError as exc:
            raise OrchestratorError(ErrorCode.INVALID_REQUEST, f"{method}: {explain(exc)}") from None
        return await handler(request)

    async def _get_status(self, _: Nothing) -> dict[str, Any]:
        return await self._o.status()

    async def _list_backends(self, _: Nothing) -> dict[str, Any]:
        return self._o.list_backends()

    async def _inspect_resources(self, _: Nothing) -> dict[str, Any]:
        return await self._o.inspect_resources()

    async def _plan_job(self, r: JobRequest) -> dict[str, Any]:
        return await self._o.plan_job(r.capability, r.params, r.backend)

    async def _submit_job(self, r: JobRequest) -> dict[str, Any]:
        return (await self._o.submit_job(r.capability, r.params, r.backend)).public()

    async def _get_job(self, r: JobRef) -> dict[str, Any]:
        return self._o.scheduler.get(r.job_id).public()

    async def _wait_job(self, r: WaitJob) -> dict[str, Any]:
        job = await self._o.scheduler.wait(r.job_id, timeout_s=r.timeout_s, revision=r.revision)
        return job.public()

    async def _cancel_job(self, r: JobRef) -> dict[str, Any]:
        return self._o.scheduler.cancel(r.job_id).public()

    async def _list_jobs(self, r: Page) -> dict[str, Any]:
        return {"jobs": [job.public(brief=True) for job in self._o.scheduler.recent(r.limit)]}

    async def _list_transitions(self, r: Page) -> dict[str, Any]:
        return self._o.transitions(r.limit)

    async def _get_transition(self, r: TransitionRef) -> dict[str, Any]:
        return self._o.transition(r.transition_id)

    async def _recover(self, r: Recover) -> dict[str, Any]:
        return self._o.recover(dismiss=r.dismiss)
