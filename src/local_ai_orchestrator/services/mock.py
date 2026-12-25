"""A pretend LLM that takes its memory from the pretend GPU."""

from __future__ import annotations

import asyncio

from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.resources.probe import MockGpu, MockOutOfMemory
from local_ai_orchestrator.services.base import ManagedService, ServiceState, UnloadResult


class MockLlmService(ManagedService):
    def __init__(
        self,
        name: str,
        gpu: MockGpu,
        *,
        vram_mib: int = 15_000,
        model: str | None = "mock-llm",
        control_allowed: bool = True,
        loaded: bool = True,
        load_delay_s: float = 0.0,
    ) -> None:
        super().__init__(
            name, model=model, expected_vram_mib=vram_mib, control_allowed=control_allowed, simulated=True
        )
        self._gpu = gpu
        self._load_delay_s = load_delay_s
        self.loaded = False
        self.calls: list[str] = []
        # Faults, for tests: how often the next calls misbehave.
        self.reachable = True
        self.silent = False  # if not reachable: it is there, but does not answer
        self.busy_answers = 0
        self.failing_unloads = 0
        self.failing_loads = 0
        self._loading_for_a_chat: asyncio.Event | None = None
        if loaded:
            self.load_now()

    def load_now(self) -> None:
        self._gpu.allocate(self.name, self.expected_vram_mib)
        self.loaded = True

    def unload_now(self) -> None:
        self._gpu.release(self.name)
        self.loaded = False

    def load_for_a_chat(self, seconds: float) -> None:
        """Somebody's message makes the server load its model. Like Strata, it does not mention that
        until it is done, but it refuses to unload."""
        is_done = self._loading_for_a_chat = asyncio.Event()

        def end() -> None:
            self._loading_for_a_chat = None
            is_done.set()
            self.load_now()

        asyncio.get_running_loop().call_later(seconds, end)

    async def inspect(self) -> ServiceState:
        if not self.reachable:
            return ServiceState(False, detail="simulated outage", silent=self.silent)
        return ServiceState(True, loaded=self.loaded, busy=self.busy_answers > 0)

    async def unload(self) -> UnloadResult:
        self.calls.append("unload")
        self._require_reachable()
        if self.failing_unloads:
            self.failing_unloads -= 1
            raise OrchestratorError(ErrorCode.SERVICE_ERROR, f"{self.name}: simulated unload failure")
        if self._loading_for_a_chat:
            return UnloadResult.BUSY
        if self.busy_answers:
            self.busy_answers -= 1
            return UnloadResult.BUSY
        if not self.loaded:
            return UnloadResult.NOT_LOADED
        self.unload_now()
        return UnloadResult.UNLOADED

    async def load(self) -> None:
        self.calls.append("load")
        self._require_reachable()
        if self._loading_for_a_chat:
            await self._loading_for_a_chat.wait()
        if self.loaded:
            return
        await asyncio.sleep(self._load_delay_s)
        if self.failing_loads:
            self.failing_loads -= 1
            raise OrchestratorError(
                ErrorCode.SERVICE_ERROR, f"{self.name}: simulated load failure", retryable=True
            )
        try:
            self.load_now()
        except MockOutOfMemory as exc:
            raise OrchestratorError(ErrorCode.SERVICE_ERROR, f"{self.name}: {exc}", retryable=True) from None

    def _require_reachable(self) -> None:
        if not self.reachable:
            raise OrchestratorError(
                ErrorCode.SERVICE_UNREACHABLE, f"{self.name}: simulated outage", retryable=True
            )
