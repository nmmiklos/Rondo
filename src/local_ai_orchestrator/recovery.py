"""Finishes what a crash, a kill or a failed restore left half done.

It reads the journal, ends processes that carry the marker of the interrupted job, and
loads the services that job had unloaded. Nothing else is started, stopped or killed.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from local_ai_orchestrator.aio import bounded
from local_ai_orchestrator.backends.base import Backend
from local_ai_orchestrator.backends.process import stop_owned
from local_ai_orchestrator.backends.registry import BackendRegistry
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError, describe_exception
from local_ai_orchestrator.journal import Journal, Transition, TransitionState
from local_ai_orchestrator.logs import Log
from local_ai_orchestrator.models import LlmState
from local_ai_orchestrator.resources.manager import ResourceManager
from local_ai_orchestrator.services.base import ServiceState
from local_ai_orchestrator.supervisor import ServiceSupervisor

log = Log(__name__)
S = TransitionState


class RecoveryManager:
    def __init__(
        self,
        *,
        journal: Journal,
        supervisor: ServiceSupervisor,
        resources: ResourceManager,
        registry: BackendRegistry,
        retry_delays_s: Sequence[float],
        stop_timeout_s: float,
        lease_timeout_s: float,
    ) -> None:
        self._journal = journal
        self._supervisor = supervisor
        self._resources = resources
        self._registry = registry
        self._retry_delays_s = tuple(retry_delays_s)
        self._stop_timeout_s = stop_timeout_s
        self._lease_timeout_s = lease_timeout_s
        self._pending: dict[str, Transition] = {}
        """Everybody who finishes one of these holds the GPU lease, so they cannot get in each
        other's way."""
        self._crashed: set[str] = set()
        """The transitions whose backend may still have something to clean up."""
        self._delays: Iterator[float] = iter(())
        self._adopted = asyncio.Event()
        self._retries: asyncio.Task[None] | None = None
        self._attempt: asyncio.Task[None] | None = None
        self._closed = False
        self.is_starting = True
        """Until the journal has been worked through once, no job may run."""

    async def recover_at_start(self) -> dict[str, LlmState]:
        """Finish every interrupted transition, and tell what became of the LLM in each case.

        What is left of all of them goes first: one may have begun while the LLM was away for
        another one, and would be in the way of that LLM on the GPU. Nobody asks which one that
        was, because a journal can be damaged and a clock can be set back."""
        results: dict[str, LlmState] = {}
        away_for: dict[str, str] = {}
        interrupted: list[Transition] = []
        try:
            for transition in self._journal:
                if (owner := transition.is_away_for) is not None:
                    away_for[transition.id] = owner
                if not transition.is_finished:
                    interrupted.append(transition)
                elif owner is None and (llm := transition.llm) is not None and llm in LlmState:
                    results[transition.id] = LlmState(llm)
            ready: list[Transition] = []
            for transition in interrupted:
                try:
                    await self._take_over(transition)
                    ready.append(transition)
                except Exception:  # noqa: BLE001 - one of them must not cost the others their LLM
                    results[transition.id] = self._postpone(transition)
            for transition in sorted(ready, key=_when_to_restore):
                try:
                    results[transition.id] = await self._recover(transition)
                except Exception:  # noqa: BLE001 - as above
                    results[transition.id] = self._postpone(transition)
        finally:
            self.is_starting = False
        return results | {job: results[owner] for job, owner in away_for.items() if owner in results}

    def _postpone(self, transition: Transition) -> LlmState:
        """After a bug. ``status`` shows it, and the attempts in the background try all of it again."""
        log.exception("recovery.failed", transition=transition.id)
        self.adopt(transition)
        return LlmState.RESTORE_FAILED

    async def _take_over(self, transition: Transition) -> None:
        found = transition.state.value
        log.warning("recovery.interrupted_transition", transition=transition.id, state=found)
        transition.record_if_possible(S.RECOVERING, found=found)
        if transition.is_from_another_boot:
            return
        self._crashed.add(transition.id)
        await self._clear_away(transition)
        if transition.lost_track:
            await self._supervisor.wait_for_late_unloads()

    async def _recover(self, transition: Transition) -> LlmState:
        concerns_the_llm = bool(transition.released_services) or transition.lost_track
        if transition.is_from_another_boot:
            if concerns_the_llm:
                # Loading a model unasked right after login helps nobody.
                transition.note(
                    "the machine was restarted; the LLM service loads its model on the next request"
                )
            llm = LlmState.UNLOADED if concerns_the_llm else LlmState.UNTOUCHED
            self._complete(transition, "interrupted", llm)
            return llm
        if not concerns_the_llm:
            self._complete(transition, "interrupted", LlmState.UNTOUCHED)
            return LlmState.UNTOUCHED
        if await self._restore(transition):
            return LlmState.RESTORED
        self.adopt(transition)
        return LlmState.RESTORE_FAILED

    def _complete(self, transition: Transition, outcome: str, llm: LlmState, **data: Any) -> None:
        """Damaged and not writable either, it would be found unfinished at every start."""
        is_saved = transition.record_if_possible(S.COMPLETED, outcome=outcome, llm=llm.value, **data)
        if transition.damage and not is_saved:
            with contextlib.suppress(OSError):
                self._journal.set_aside(transition)

    def adopt(self, transition: Transition) -> None:
        """Keep trying to finish ``transition`` in the background."""
        if transition.state not in (S.RECOVERING, S.RESTORING_SERVICES, S.RESTORE_FAILED):
            transition.record_if_possible(S.RECOVERING, found=transition.state.value)
        self._pending[transition.id] = transition
        log.error("recovery.needs_attention", transition=transition.id, services=transition.released_services)
        self._delays = iter(self._retry_delays_s)  # a new emergency gets the full schedule
        self._adopted.set()
        if not self._closed and (self._retries is None or self._retries.done()):
            self._retries = asyncio.create_task(self._retry_in_background())

    async def _retry_in_background(self) -> None:
        while self._pending and (delay := next(self._delays, None)) is not None:
            self._adopted.clear()
            try:
                await asyncio.wait_for(self._adopted.wait(), delay)
            except TimeoutError:
                await asyncio.wait({self.retry_now()})
        if self._pending:
            log.error("recovery.gave_up", pending=sorted(self._pending))

    def retry_now(self) -> asyncio.Task[None]:
        """The attempt that is running, or a new one. It has a task of its own, because loading a
        model can take minutes, and whoever asked for it may not have the patience."""
        if self._attempt is None or self._attempt.done():
            self._attempt = asyncio.create_task(self._retry())
        return self._attempt

    async def _retry(self) -> None:
        for transition in list(self._pending.values()):
            try:
                await self._clear_away(transition)
                if await self._restore(transition):
                    self._pending.pop(transition.id, None)
            except Exception:  # as in recover_at_start
                log.exception("recovery.failed", transition=transition.id)

    @property
    def _is_trying(self) -> bool:
        return self._attempt is not None and not self._attempt.done()

    def dismiss(self) -> None:
        """The owner says that the missing LLM is not wanted back, for example because another
        one is in use now. That has to be on disk, or the next start would forget it."""
        if self._is_trying:
            raise OrchestratorError(
                ErrorCode.RECOVERY_PENDING,
                "an attempt is running right now; wait for its end",
                retryable=True,
            )
        for transition in list(self._pending.values()):
            try:
                if transition.damage:
                    self._journal.set_aside(transition)
                else:
                    transition.record(S.COMPLETED, outcome="dismissed", llm=LlmState.RESTORE_FAILED.value)
            except OSError as exc:
                raise OrchestratorError(
                    ErrorCode.RECOVERY_PENDING,
                    f"the decision about {transition.id} could not be written down: {exc}",
                    hint=f"Check free space and permissions of {transition.path.parent}.",
                    retryable=True,
                ) from None
            del self._pending[transition.id]

    async def _restore(self, transition: Transition) -> bool:
        """Never raises, so that no trouble with one transition ends the work on the others."""
        try:
            async with self._resources.exclusive_gpu(
                transition.id, timeout_s=self._lease_timeout_s, to_restore=True
            ):
                if transition.is_finished:  # a job found the LLM loaded while we were waiting
                    return True
                if not transition.lost_track:
                    return await self._load_again(transition)
                if await self._came_back_by_itself(transition):
                    return True
                transition.note("the journal does not tell any more which services were unloaded")
                return False
        except Exception as exc:  # noqa: BLE001 - see above
            transition.note("the restore could not be attempted", error=describe_exception(exc).message)
            return False

    async def _load_again(self, transition: Transition) -> bool:
        names = transition.released_services
        if transition.state is not S.RESTORING_SERVICES:
            transition.record_if_possible(S.RESTORING_SERVICES, services=names)
        report = await self._supervisor.restore(names, transition)
        if report.failed:
            errors = {name: error.message for name, error in report.failed.items()}
            transition.record_if_possible(S.RESTORE_FAILED, errors=errors)
            return False
        self._complete(transition, "recovered", LlmState.RESTORED)
        return True

    async def _clear_away(self, transition: Transition) -> None:
        """What is left of the job, so that the LLM has room."""
        await self._end_processes(transition)
        await self._clean_up_after_crash(transition)

    async def _end_processes(self, transition: Transition) -> None:
        if not transition.backend_was_started:
            return
        try:
            count = await bounded(
                stop_owned(transition.id, grace_s=self._stop_timeout_s / 2),
                timeout_s=self._stop_timeout_s,
                on_timeout=lambda: OrchestratorError(
                    ErrorCode.BACKEND_FAILED, "a leftover process does not end, not even after SIGKILL"
                ),
            )
            if count:
                transition.note("leftover processes ended", count=count)
        except Exception as exc:  # noqa: BLE001 - still worth trying to load the LLM
            transition.note("clean-up incomplete", error=describe_exception(exc).message)

    async def _clean_up_after_crash(self, transition: Transition) -> None:
        """Until it has worked once. A journal that does not name the backend any more concerns
        all of them."""
        if transition.id not in self._crashed or not transition.backend_was_started:
            return
        name = transition.backend
        candidates = [backend for backend in self._registry if name in (None, backend.name)]
        if all([await self._clean_up(backend, transition) for backend in candidates]):
            self._crashed.discard(transition.id)

    async def _clean_up(self, backend: Backend, transition: Transition) -> bool:
        """What the backend does here may concern all of its jobs, so nobody else may be using it."""

        def too_slow() -> OrchestratorError:
            return OrchestratorError(ErrorCode.BACKEND_FAILED, f"{backend.name} did not clean up in time")

        try:
            async with backend.turn.taken(timeout_s=self._stop_timeout_s, on_timeout=too_slow):
                await bounded(
                    backend.clean_up_after_crash(transition.id),
                    timeout_s=self._stop_timeout_s,
                    on_timeout=too_slow,
                    abandoned=backend.turn.abandoned,
                )
        except Exception as exc:  # noqa: BLE001 - as above
            transition.note("clean-up incomplete", error=describe_exception(exc).message)
            return False
        return True

    async def require_clear(self) -> None:
        """Refuse GPU jobs while an LLM is still missing, unless it has come back by itself."""
        if self.is_starting:
            raise OrchestratorError(
                ErrorCode.RECOVERY_PENDING,
                "the orchestrator has just started and is still cleaning up after an interruption",
                hint="Try again in a minute.",
                retryable=True,
            )
        await self.look_again()
        if self._pending:
            raise OrchestratorError(
                ErrorCode.RECOVERY_PENDING,
                "an earlier job could not bring the LLM back, so no new GPU job is started",
                details=self.describe(),
                hint="Run `ai-orchestrator recover` for another attempt, or `ai-orchestrator recover "
                "--dismiss` if that LLM is not wanted any more.",
                retryable=True,
            )

    async def look_again(self) -> None:
        """What is missing may be there by now. Whoever calls this holds the GPU lease."""
        for transition in list(self._pending.values()):
            if await self._came_back_by_itself(transition):
                self._pending.pop(transition.id, None)

    async def _came_back_by_itself(self, transition: Transition) -> bool:
        """Somebody has sent the LLM a message, which loads its model, or another job has loaded it."""
        states: Mapping[str, ServiceState] = await self._supervisor.inspect()
        names = list(states) if transition.lost_track else transition.released_services
        there = bool(names) and all(name in states and states[name].loaded for name in names)
        if transition.is_finished:  # dismissed in the meantime
            return True
        if not there or transition.unanswered_services:  # it might still be on its way out
            return False
        if transition.state is not S.RESTORING_SERVICES:
            transition.record_if_possible(S.RESTORING_SERVICES, services=names)
        models = self._supervisor.models_of(names)  # the owner may have chosen another one since
        self._complete(transition, "recovered", LlmState.RESTORED, by="somebody else", models=models)
        return True

    def describe(self) -> dict[str, Any]:
        if self.is_starting:
            state = "starting"
        elif self._is_trying:
            state = "retrying"
        else:
            state = "attention" if self._pending else "ok"
        return {"state": state, "pending": [t.to_dict(entries=False) for t in self._pending.values()]}

    async def close(self, grace_s: float) -> bool:
        """An attempt that is running may end, because it is about to bring the LLM back.
        ``False`` if one is still missing then. The next start goes on with that."""
        self._closed = True
        if self._retries is not None:
            self._retries.cancel()
        if self._attempt is not None:
            await asyncio.wait({self._attempt}, timeout=grace_s)
            self._attempt.cancel()
        return not self._pending


def _when_to_restore(transition: Transition) -> tuple[bool, bool]:
    """First those that got no answer to their unload. While the LLM is away, one look tells that it
    is over, but once it is loaded, only waiting does. Last those that do not know any more what they
    have unloaded, because the others may load just that."""
    return transition.lost_track, not transition.unanswered_services
