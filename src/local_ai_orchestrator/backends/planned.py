"""Backends that are designed but do not exist yet.

They are listed, so a person or a model can see what is coming, and they refuse to run.
"""

from __future__ import annotations

from typing import ClassVar

from local_ai_orchestrator.backends.base import Availability, Backend, JobRun, Result
from local_ai_orchestrator.capabilities import Capability, Params
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.resources.manager import Requirements


class PlannedBackend(Backend):
    plan: ClassVar[str]

    def availability(self) -> tuple[Availability, str]:
        return Availability.PLANNED, f"not implemented yet, see {self.plan}"

    def _refuse(self) -> OrchestratorError:
        return OrchestratorError(
            ErrorCode.CAPABILITY_UNAVAILABLE, f"{self.name} is not implemented yet, see {self.plan}"
        )

    def requirements(self, capability: Capability, params: Params) -> Requirements:
        raise self._refuse()

    async def start(self, run: JobRun) -> None:
        raise self._refuse()

    async def execute(self, run: JobRun) -> Result:
        raise self._refuse()

    async def stop(self) -> None:
        """Nothing was started."""


class Speech(PlannedBackend):
    kind = "speech"
    capabilities: ClassVar = frozenset({Capability.SPEECH_SYNTHESIZE, Capability.SPEECH_TRANSCRIBE})
    summary = "Hungarian and English speech on the CPU."
    plan = "docs/backends/speech.md"


class Music(PlannedBackend):
    kind = "music"
    capabilities: ClassVar = frozenset({Capability.MUSIC_GENERATE})
    summary = "Original music, ambience and sound effects."
    plan = "docs/backends/music.md"
