"""What the orchestrator needs from an LLM service, whatever server it is.

Unload and load, never stop and start: a server that stays up keeps answering health
checks, and brings its own model back on the next chat message even if the orchestrator
is gone for good.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from local_ai_orchestrator.errors import OrchestratorError


@dataclass(frozen=True)
class ServiceState:
    reachable: bool
    loaded: bool = False
    busy: bool = False
    detail: str = ""
    obstacle: str = ""
    """Why it would refuse to unload, if that can be told in advance."""
    silent: bool = False
    """It is there, but does not say how it is. It may even be loading its model."""

    @property
    def holds_gpu(self) -> bool:
        """Busy without a model means that it is loading one at this moment."""
        return self.reachable and (self.loaded or self.busy)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"reachable": self.reachable, "loaded": self.loaded, "busy": self.busy}
        if self.detail:
            out["detail"] = self.detail
        if self.obstacle:
            out["obstacle"] = self.obstacle
        return out


class UnloadResult(StrEnum):
    UNLOADED = "unloaded"
    NOT_LOADED = "not_loaded"
    BUSY = "busy"


class OutcomeUnknown(OrchestratorError):
    """The request was sent, but not answered. The server may still do what it was asked to."""


class ManagedService(ABC):
    def __init__(
        self, name: str, *, model: str | None, expected_vram_mib: int, control_allowed: bool, simulated: bool
    ) -> None:
        self.name = name
        self.model = model
        self.expected_vram_mib = expected_vram_mib
        self.control_allowed = control_allowed
        self.simulated = simulated

    @abstractmethod
    async def inspect(self) -> ServiceState:
        """Read-only. A service that is down, or is not the configured one, is ``reachable=False``."""

    @abstractmethod
    async def unload(self) -> UnloadResult:
        """Free the GPU, unless a request is being answered. Must decide that atomically.

        Raise ``OutcomeUnknown`` if it may still happen, and any other error only if it will not.
        """

    @abstractmethod
    async def load(self) -> None:
        """Return once the service can answer requests. Does nothing if it already can."""
