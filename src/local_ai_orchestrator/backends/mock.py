"""Backends that need no model and no GPU, for dry runs, demonstrations and tests.

They go through exactly the same steps as real ones and can be told to misbehave.
"""

from __future__ import annotations

import asyncio
import sys
from typing import Any, ClassVar, Literal

from pydantic import Field

from local_ai_orchestrator import loopback
from local_ai_orchestrator.artifacts import Draft
from local_ai_orchestrator.backends import testdata
from local_ai_orchestrator.backends.base import (
    Backend,
    BackendContext,
    JobRun,
    Options,
    Result,
    out_of_memory,
)
from local_ai_orchestrator.backends.process import SupervisedProcess
from local_ai_orchestrator.capabilities import Capability, ImageGenerate, Params, SpeechSynthesize
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.resources.manager import Requirements
from local_ai_orchestrator.resources.probe import MockGpu, MockOutOfMemory

Fault = Literal[
    "none",
    "start_fails",
    "start_fails_once",
    "never_ready",
    "out_of_memory",
    "crash",
    "hang",
    "ignores_cancel",
    "invalid_artifact",
    "stop_fails",
    "leaks_vram",
]


class MockOptions(Options):
    vram_mib: int = Field(12_000, ge=0)
    ram_mib: int = Field(0, ge=0)
    start_delay_s: float = Field(0.2, ge=0)
    job_delay_s: float = Field(0.5, ge=0)
    fault: Fault = "none"
    """Lets anyone watch a failure and the recovery from it."""


class _Mock(Backend):
    options_model = MockOptions
    simulated = True
    options: MockOptions

    def __init__(self, name: str, options: Any, context: BackendContext) -> None:
        super().__init__(name, options, context)
        self._gpu = context.gpu if isinstance(context.gpu, MockGpu) else None
        self._ready = False
        self._died: asyncio.Future[str] | None = None
        self.calls: list[str] = []
        self.starts = 0

    def requirements(self, capability: Capability, params: Params) -> Requirements:
        return Requirements(vram_mib=self.options.vram_mib, ram_mib=self.options.ram_mib)

    async def start(self, run: JobRun) -> None:
        self.calls.append("start")
        self.starts += 1
        self._died = asyncio.get_running_loop().create_future()
        await asyncio.sleep(self.options.start_delay_s)
        fault = self.options.fault
        if fault == "start_fails" or (fault == "start_fails_once" and self.starts == 1):
            raise OrchestratorError(ErrorCode.BACKEND_START_FAILED, f"{self.name}: simulated start failure")
        if self._gpu and self.options.vram_mib:
            try:
                self._gpu.allocate(self.name, self.options.vram_mib)
            except MockOutOfMemory as exc:
                raise out_of_memory(self.name, str(exc)) from None
        self._ready = fault != "never_ready"

    async def is_ready(self) -> bool:
        return self._ready

    async def unexpected_exit(self) -> str:
        assert self._died is not None
        return await asyncio.shield(self._died)

    async def execute(self, run: JobRun) -> Result:
        self.calls.append("execute")
        assert self._died is not None
        steps = 4
        for step in range(1, steps + 1):
            await asyncio.sleep(self.options.job_delay_s / steps)
            run.report(step / steps, f"step {step} of {steps}")
            if step == 2:
                await self._misbehave(run)
        return self._produce(run)

    async def _misbehave(self, run: JobRun) -> None:
        match self.options.fault:
            case "out_of_memory":
                raise out_of_memory(self.name, "simulated")
            case "crash":
                assert self._died is not None
                self._died.set_result("simulated crash")
                await asyncio.Future()
            case "hang":
                await asyncio.Future()
            case "ignores_cancel":
                while "stop" not in self.calls:
                    try:
                        await asyncio.sleep(1)
                    except asyncio.CancelledError:
                        run.report(None, "ignoring the cancellation")

    def _produce(self, run: JobRun) -> Result:
        raise NotImplementedError

    async def stop(self) -> None:
        self.calls.append("stop")
        self._ready = False
        if self._gpu and self.options.fault != "leaks_vram":
            self._gpu.release(self.name)
        if self.options.fault == "stop_fails":
            raise RuntimeError("simulated failure while stopping")


class MockImage(_Mock):
    kind = "mock-image"
    capabilities: ClassVar = frozenset({Capability.IMAGE_GENERATE})
    summary = "Test pattern instead of an image. Behaves like a GPU backend."

    def _produce(self, run: JobRun) -> Result:
        assert isinstance(run.params, ImageGenerate)
        path = run.staging_dir / "image.png"
        testdata.write_png(path, run.params.width, run.params.height, run.params.seed or 0)
        if self.options.fault == "invalid_artifact":
            path.write_bytes(path.read_bytes()[:-40])
        return Result((Draft(path, "image/png", {"width": run.params.width, "height": run.params.height}),))


class MockSpeechOptions(MockOptions):
    vram_mib: int = Field(0, ge=0)


class MockSpeech(_Mock):
    kind = "mock-speech"
    capabilities: ClassVar = frozenset({Capability.SPEECH_SYNTHESIZE})
    options_model = MockSpeechOptions
    summary = "A beep instead of speech. CPU only, so the LLM stays loaded."

    def _produce(self, run: JobRun) -> Result:
        assert isinstance(run.params, SpeechSynthesize)
        path = run.staging_dir / "speech.wav"
        testdata.write_wav(path, seconds=min(2.0, 0.2 + len(run.params.text) / 200))
        if self.options.fault == "invalid_artifact":
            path.write_bytes(path.read_bytes()[:100])
        return Result((Draft(path, "audio/wav"),))


class MockWorkerOptions(Options):
    vram_mib: int = Field(12_000, ge=0)
    fault: Literal["none", "exit_at_start", "crash", "hang", "ignores_sigterm"] = "none"
    stop_grace_s: float = Field(5.0, gt=0)


class MockWorker(Backend):
    """The one mock with a real process and a real port: a small stand-in for ComfyUI."""

    kind = "mock-worker"
    capabilities: ClassVar = frozenset({Capability.IMAGE_GENERATE})
    options_model = MockWorkerOptions
    summary = "Test pattern from a separate server process that is started for every job."
    simulated = True
    options: MockWorkerOptions

    def __init__(self, name: str, options: Any, context: BackendContext) -> None:
        super().__init__(name, options, context)
        self._gpu = context.gpu if isinstance(context.gpu, MockGpu) else None
        self._process: SupervisedProcess | None = None
        self._port = 0

    def requirements(self, capability: Capability, params: Params) -> Requirements:
        return Requirements(vram_mib=self.options.vram_mib)

    async def start(self, run: JobRun) -> None:
        self._port = loopback.free_port()
        self._process = SupervisedProcess(
            [
                sys.executable,
                "-Im",
                "local_ai_orchestrator.backends.mock_worker",
                str(self._port),
                self.options.fault,
            ],
            owner=run.job_id,
            log_file=self.context.log_dir / f"{run.job_id}.{self.name}.log",
        )
        await self._process.start()
        if self._gpu:
            self._gpu.allocate(self.name, self.options.vram_mib)

    async def is_ready(self) -> bool:
        try:
            status, _ = await loopback.call_json(self._port, "GET", "/health", timeout_s=2)
        except loopback.Unreachable:
            return False
        return status == 200

    async def unexpected_exit(self) -> str:
        assert self._process is not None
        return await self._process.exit_description()

    async def execute(self, run: JobRun) -> Result:
        assert isinstance(run.params, ImageGenerate)
        path = run.staging_dir / "image.png"
        body = {"path": str(path), **run.params.model_dump(include={"width", "height", "seed"})}
        try:
            status, reply = await loopback.call_json(self._port, "POST", "/run", body=body, timeout_s=3600)
        except loopback.Unreachable as exc:
            raise OrchestratorError(ErrorCode.BACKEND_FAILED, f"{self.name} did not answer: {exc}") from None
        if status != 200:
            raise OrchestratorError(ErrorCode.BACKEND_FAILED, f"{self.name} failed: {reply.get('error')}")
        return Result((Draft(path, "image/png", {"width": run.params.width, "height": run.params.height}),))

    async def stop(self) -> None:
        try:
            if self._process is not None:
                await self._process.stop(self.options.stop_grace_s)
        finally:
            self._process = None
            if self._gpu:  # memory goes with the process, however that ends
                self._gpu.release(self.name)
