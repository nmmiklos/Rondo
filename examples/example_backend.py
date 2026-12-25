"""A complete backend in one file. It runs a command line program once per job.

This is the simplest shape a real backend can have, and the right one for tools such as
``sd-cli`` or ``whisper-cli``: no server, no port, and all memory is free again as soon as
the program has ended. docs/adding-a-backend.md explains it step by step, and
tests/integration/test_examples.py runs it.
"""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

from pydantic import Field

from local_ai_orchestrator.aio import on_disk
from local_ai_orchestrator.artifacts import Draft
from local_ai_orchestrator.backends.base import (
    Availability,
    Backend,
    BackendContext,
    JobRun,
    Options,
    Result,
    crashed,
)
from local_ai_orchestrator.backends.process import SupervisedProcess
from local_ai_orchestrator.capabilities import Capability, ImageGenerate, Params
from local_ai_orchestrator.resources.manager import Requirements


class ProgramOptions(Options):
    """What the owner writes below ``options`` in the configuration."""

    program: Path
    vram_mib: int = Field(ge=1)
    default_steps: int = Field(4, ge=1, le=100)


class ProgramImage(Backend):
    kind = "program-image"
    capabilities: ClassVar = frozenset({Capability.IMAGE_GENERATE})
    options_model = ProgramOptions
    summary = "Images from a command line program that is started for every job."
    options: ProgramOptions

    def __init__(self, name: str, options: Any, context: BackendContext) -> None:
        super().__init__(name, options, context)
        self._process: SupervisedProcess | None = None

    def availability(self) -> tuple[Availability, str]:
        program = self.options.program
        if not program.is_absolute() or not os.access(program, os.X_OK) or not program.is_file():
            return Availability.UNAVAILABLE, f"{program} is not the absolute path of a program"
        return Availability.AVAILABLE, ""

    def requirements(self, capability: Capability, params: Params) -> Requirements:
        return Requirements(vram_mib=self.options.vram_mib)

    async def start(self, run: JobRun) -> None:
        """A program needs no preparation. A server would be started here."""

    async def execute(self, run: JobRun) -> Result:
        assert isinstance(run.params, ImageGenerate)
        p = run.params
        # Not as an argument: those are visible to every user of the machine, and a prompt
        # that starts with a dash would be taken for an option.
        prompt = run.staging_dir / "prompt.txt"
        writing = partial(prompt.write_text, p.prompt, encoding="utf-8")
        await on_disk(writing, "the prompt could not be written")  # a disk can hang, the LLM is away
        image = run.staging_dir / "image.png"
        self._process = SupervisedProcess(
            [
                str(self.options.program),
                f"--prompt-file={prompt}",
                f"--output={image}",
                f"--width={p.width}",
                f"--height={p.height}",
                f"--seed={p.seed}",
                f"--steps={p.steps or self.options.default_steps}",
            ],
            owner=run.job_id,
            log_file=self.context.log_dir / f"{run.job_id}.{self.name}.log",
        )
        await self._process.start()
        if await self._process.wait() != 0:
            raise crashed(self.name, await self._process.exit_description())
        return Result((Draft(image, "image/png", {"width": p.width, "height": p.height}),))

    async def stop(self) -> None:
        if self._process is not None:
            await self._process.stop()
            self._process = None
