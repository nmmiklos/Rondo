"""Which backends exist, what they can do, and which one gets a job."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from importlib.metadata import entry_points

from pydantic import ValidationError

from local_ai_orchestrator.backends.base import Availability, Backend, BackendContext, BackendInfo
from local_ai_orchestrator.backends.comfyui import ComfyUi
from local_ai_orchestrator.backends.mock import MockImage, MockSpeech, MockWorker
from local_ai_orchestrator.backends.music import Music
from local_ai_orchestrator.backends.planned import Speech
from local_ai_orchestrator.capabilities import Capability, explain
from local_ai_orchestrator.config import BackendConfig
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError, describe_exception

ENTRY_POINT_GROUP = "local_ai_orchestrator.backends"
BUILT_IN: dict[str, type[Backend]] = {
    cls.kind: cls for cls in (MockImage, MockSpeech, MockWorker, ComfyUi, Speech, Music)
}


def find_kind(kind: str) -> type[Backend]:
    """Built-in kinds first. Other installed packages are only looked at, and only then
    imported, when the configuration names one of theirs."""
    if kind in BUILT_IN:
        return BUILT_IN[kind]
    for entry in entry_points(group=ENTRY_POINT_GROUP, name=kind):
        found = entry.load()
        if isinstance(found, type) and issubclass(found, Backend):
            return found
        raise OrchestratorError(
            ErrorCode.INVALID_CONFIG, f"backend kind {kind!r}: {entry.value} is not a Backend"
        )
    known = sorted({*BUILT_IN, *(e.name for e in entry_points(group=ENTRY_POINT_GROUP))})
    raise OrchestratorError(
        ErrorCode.INVALID_CONFIG, f"unknown backend kind {kind!r}", details={"known": known}
    )


def create(config: BackendConfig, context: BackendContext) -> Backend:
    cls = find_kind(config.kind)
    try:
        options = cls.options_model.model_validate(config.options)
    except ValidationError as exc:
        raise OrchestratorError(
            ErrorCode.INVALID_CONFIG, f"options of backend {config.name!r}: {explain(exc)}"
        ) from None
    return cls(config.name, options, context)


class BackendRegistry:
    def __init__(self, backends: Iterable[Backend] = (), *, simulated_only: bool = False) -> None:
        self._backends: dict[str, Backend] = {}
        self._simulated_only = simulated_only
        for backend in backends:
            self.register(backend)

    def register(self, backend: Backend) -> None:
        if backend.name in self._backends:
            raise OrchestratorError(ErrorCode.INVALID_CONFIG, f"backend {backend.name!r} is registered twice")
        if not backend.capabilities:
            raise OrchestratorError(
                ErrorCode.INVALID_CONFIG, f"backend {backend.name!r} offers no capability"
            )
        self._backends[backend.name] = backend

    def __iter__(self) -> Iterator[Backend]:
        return iter(self._backends.values())

    def get(self, name: str) -> Backend | None:
        return self._backends.get(name)

    def info(self, backend: Backend) -> BackendInfo:
        try:
            availability, reason = backend.availability()
        except Exception as exc:  # noqa: BLE001 - one broken adapter must not hide the others
            availability, reason = Availability.UNAVAILABLE, describe_exception(exc).message
        if self._simulated_only and availability in (Availability.AVAILABLE, Availability.UNTRIED):
            availability, reason = Availability.UNAVAILABLE, "dry-run mode only runs simulated backends"
        return BackendInfo(
            name=backend.name,
            kind=backend.kind,
            capabilities=backend.capabilities,
            availability=availability,
            summary=backend.summary,
            reason=reason,
        )

    def usable(self) -> dict[Capability, list[Backend]]:
        """Every capability that works right now, best backend first: those that have proved it,
        then those that have not, then simulated ones, otherwise in the order of the configuration."""
        out: dict[Capability, list[Backend]] = {}
        for wanted in (Availability.AVAILABLE, Availability.UNTRIED, Availability.SIMULATED):
            for backend in self:
                if self.info(backend).availability is wanted:
                    for capability in sorted(backend.capabilities):
                        out.setdefault(capability, []).append(backend)
        return out

    def choose(self, capability: Capability, name: str | None = None) -> Backend:
        if name is None:
            if candidates := self.usable().get(capability):
                return candidates[0]
            others = [self.info(b).to_dict() for b in self if capability in b.capabilities]
            raise OrchestratorError(
                ErrorCode.CAPABILITY_UNAVAILABLE,
                f"nothing here can do {capability} at the moment",
                details={"usable_capabilities": sorted(self.usable()), "backends_for_it": others},
            )
        backend = self.get(name)
        if backend is None:
            raise OrchestratorError(
                ErrorCode.UNKNOWN_BACKEND,
                f"there is no backend {name!r}",
                details={"known": sorted(self._backends)},
            )
        info = self.info(backend)
        if capability not in backend.capabilities:
            raise OrchestratorError(
                ErrorCode.CAPABILITY_UNAVAILABLE,
                f"{name} cannot do {capability}",
                details={"capabilities": sorted(backend.capabilities)},
            )
        if not info.availability.is_usable:
            raise OrchestratorError(
                ErrorCode.CAPABILITY_UNAVAILABLE, f"{name} is {info.availability}: {info.reason}"
            )
        return backend
