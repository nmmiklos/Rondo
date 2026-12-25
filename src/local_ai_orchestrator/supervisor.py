"""Takes LLM services off the GPU and puts them back.

Shared by the normal path and by crash recovery, so there is one implementation of
"put it back".
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from local_ai_orchestrator import gate
from local_ai_orchestrator.aio import CancelToken, Deadline, bounded, poll_until
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError, describe_exception
from local_ai_orchestrator.journal import KEPT, LOADED, NOT_LOADED, UNLOADED, Transition
from local_ai_orchestrator.logs import Log
from local_ai_orchestrator.resources.manager import GpuLease
from local_ai_orchestrator.services.base import (
    ManagedService,
    OutcomeUnknown,
    ServiceState,
    UnloadResult,
)

log = Log(__name__)
_BUSY_POLL_S = 0.5
_WATCH_POLL_S = 1.0
_LONGEST_LOOK_S = 15.0
_SPARE_S = 30.0  # services keep to their own limits; this is for one that does not


@dataclass
class RestoreReport:
    loaded: list[str] = field(default_factory=list)
    failed: dict[str, OrchestratorError] = field(default_factory=dict)


class ServiceSupervisor:
    def __init__(
        self,
        services: Iterable[ManagedService],
        *,
        load_attempts: int,
        load_backoff_s: float,
        longest_unload_s: float,
        longest_load_s: float,
    ) -> None:
        self.services: Mapping[str, ManagedService] = {s.name: s for s in services}
        self._load_attempts = load_attempts
        self._load_backoff_s = load_backoff_s
        self._longest_unload_s = longest_unload_s
        self._longest_load_s = longest_load_s

    def models_of(self, names: Iterable[str]) -> dict[str, str | None]:
        return {name: self.services[name].model for name in names}

    async def inspect(self) -> dict[str, ServiceState]:
        states = await asyncio.gather(*(self._state(s) for s in self.services.values()))
        return dict(zip(self.services, states, strict=True))

    @staticmethod
    async def _state(service: ManagedService) -> ServiceState:
        try:
            return await bounded(
                service.inspect(),
                timeout_s=_LONGEST_LOOK_S,
                on_timeout=lambda: OrchestratorError(ErrorCode.SERVICE_ERROR, "it does not say how it is"),
            )
        except Exception as exc:  # noqa: BLE001 - "unknown" is an answer, too
            return ServiceState(False, detail=describe_exception(exc).message, silent=True)

    async def release(
        self,
        name: str,
        transition: Transition,
        lease: GpuLease,
        *,
        deadline: Deadline,
        cancel: CancelToken,
    ) -> UnloadResult:
        """Unload as soon as the service is idle. An answer in progress is never cut off.

        How it ended is written down in any case, because a service without such a note may
        still be unloading: see ``restore``.
        """
        try:
            result = await self._unload_when_idle(self.services[name], lease, deadline, cancel)
        except Exception as exc:
            error = describe_exception(exc).message
            if isinstance(exc, OrchestratorError) and not isinstance(exc, OutcomeUnknown):
                transition.note("service not unloaded", service=name, result=KEPT, error=error)
            else:
                transition.note("no answer to the unload, so it may still happen", service=name, error=error)
            raise
        known = UNLOADED if result is UnloadResult.UNLOADED else NOT_LOADED
        transition.note("service released", service=name, result=known)
        return result

    async def _unload_when_idle(
        self, service: ManagedService, lease: GpuLease, deadline: Deadline, cancel: CancelToken
    ) -> UnloadResult:
        async def attempt() -> UnloadResult | None:
            lease.close_gate()
            result = await bounded(
                service.unload(),
                timeout_s=self._longest_unload_s + _SPARE_S,
                on_timeout=lambda: OutcomeUnknown(
                    ErrorCode.SERVICE_ERROR, f"{service.name} did not say whether it has unloaded"
                ),
            )
            if result is not UnloadResult.BUSY:
                return result
            # The request in front of us may have to load the model first, and then its server
            # asks the gate for permission. It must get through, or both wait for each other.
            lease.open_gate(gate.WAITING)
            return None

        result = await poll_until(attempt, deadline=deadline, interval_s=_BUSY_POLL_S, cancel=cancel)
        if result is None:
            raise OrchestratorError(
                ErrorCode.LLM_BUSY,
                f"{service.name} was still answering a request after {deadline.budget_s:g} s",
                details={"service": service.name},
                hint="Somebody else is using the LLM. Try again when it is idle.",
                retryable=True,
            )
        return result

    async def restore(self, names: Iterable[str], transition: Transition) -> RestoreReport:
        """Bring every service back. Reports failures instead of raising them, because one
        service that does not come back is no reason to give up on the next."""
        report = RestoreReport()
        for name in names:
            service = self.services.get(name)
            if service is None:
                report.failed[name] = OrchestratorError(
                    ErrorCode.SERVICE_ERROR, f"{name} is no longer in the configuration"
                )
                continue
            if await self._is_there(service, transition):
                # Good enough, even if the owner has chosen another model since then.
                transition.note(
                    "service was already loaded", service=name, model=service.model, result=LOADED
                )
                continue
            before = transition.model_of(name)
            if before is not None and before != service.model:
                error: OrchestratorError | None = OrchestratorError(
                    ErrorCode.SERVICE_ERROR,
                    f"{name} had {before} loaded and is configured for {service.model} now",
                )
            else:
                error = await self._load(service)
            if error is None:
                report.loaded.append(name)
                transition.note("service restored", service=name, result=LOADED)
            else:
                report.failed[name] = error
                transition.note("service not restored", service=name, error=error.message)
        return report

    async def _is_there(self, service: ManagedService, transition: Transition) -> bool:
        """A model that was told to go, without an answer, may be on its way out while it is
        still reported as loaded, and then even a request to load it is answered with "it is".
        Until an unload can no longer happen, only a server that says "not loaded" is believed."""
        if service.simulated or service.name not in transition.unanswered_services:
            return (await self._state(service)).loaded
        transition.note("watching whether the unload still happens", service=service.name)

        async def gone() -> bool | None:
            now = await self._state(service)
            return (now.reachable and not now.loaded) or None

        limit = Deadline(self._longest_unload_s)
        if await poll_until(gone, deadline=limit, interval_s=_WATCH_POLL_S):
            transition.note("the unload has happened", service=service.name, result=UNLOADED)
            return False
        return (await self._state(service)).loaded

    async def wait_for_late_unloads(self) -> None:
        """For when nobody knows any more which service was told to unload. Until that has ended,
        "loaded" proves nothing, and one that is gone says nothing about the others."""

        async def all_are_gone() -> bool | None:
            states = await self.inspect()
            return all(state.reachable and not state.loaded for state in states.values()) or None

        if any(not service.simulated for service in self.services.values()):
            limit = Deadline(self._longest_unload_s)
            await poll_until(all_are_gone, deadline=limit, interval_s=_WATCH_POLL_S)

    async def _load(self, service: ManagedService) -> OrchestratorError | None:
        error: OrchestratorError | None = None
        for attempt in range(1, self._load_attempts + 1):
            if attempt > 1:
                await asyncio.sleep(self._load_backoff_s * 2 ** (attempt - 2))
            try:
                await bounded(
                    service.load(),
                    timeout_s=self._longest_load_s + _SPARE_S,
                    on_timeout=lambda: OrchestratorError(
                        ErrorCode.SERVICE_ERROR, f"{service.name} did not finish loading"
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - whatever went wrong, the next attempt may work
                error = describe_exception(exc)
                log.warning("service.load_failed", service=service.name, attempt=attempt, error=error.message)
            else:
                return None
        return error
