"""One error type with stable codes.

Every failure a client can see is an ``OrchestratorError``. The code is part of the
API; the message is for people; ``details`` holds numbers and names a person needs
to act on; ``hint`` says what to do next.
"""

from __future__ import annotations

from enum import StrEnum
from traceback import TracebackException
from typing import Any

from local_ai_orchestrator.wire import plain


class ErrorCode(StrEnum):
    INVALID_REQUEST = "invalid_request"
    INVALID_CONFIG = "invalid_config"
    UNKNOWN_JOB = "unknown_job"
    UNKNOWN_BACKEND = "unknown_backend"
    CAPABILITY_UNAVAILABLE = "capability_unavailable"
    QUEUE_FULL = "queue_full"
    SHUTTING_DOWN = "shutting_down"
    ALREADY_RUNNING = "already_running"
    DAEMON_UNAVAILABLE = "daemon_unavailable"

    RESOURCE_WAIT_TIMEOUT = "resource_wait_timeout"
    INSUFFICIENT_VRAM = "insufficient_vram"
    INSUFFICIENT_RAM = "insufficient_ram"
    GPU_PROBE_FAILED = "gpu_probe_failed"

    LLM_BUSY = "llm_busy"
    SERVICE_CONTROL_DISABLED = "service_control_disabled"
    SERVICE_UNREACHABLE = "service_unreachable"
    SERVICE_ERROR = "service_error"
    RECOVERY_PENDING = "recovery_pending"

    BACKEND_START_FAILED = "backend_start_failed"
    BACKEND_START_TIMEOUT = "backend_start_timeout"
    BACKEND_CRASHED = "backend_crashed"
    BACKEND_OUT_OF_MEMORY = "backend_out_of_memory"
    BACKEND_FAILED = "backend_failed"
    JOB_TIMEOUT = "job_timeout"
    INVALID_ARTIFACT = "invalid_artifact"
    DISK_TIMEOUT = "disk_timeout"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"
    INTERNAL = "internal"


class OrchestratorError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        hint: str | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message: str = plain(message)
        self.details: dict[str, Any] = plain(details or {})
        self.hint: str | None = plain(hint)
        self.retryable = retryable

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code.value, "message": self.message, "retryable": self.retryable}
        if self.details:
            out["details"] = self.details
        if self.hint:
            out["hint"] = self.hint
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OrchestratorError:
        try:
            code = ErrorCode(data.get("code", ""))
        except ValueError:
            code = ErrorCode.INTERNAL
        return cls(
            code,
            str(data.get("message", "unknown error")),
            details=data.get("details") or {},
            hint=data.get("hint"),
            retryable=bool(data.get("retryable", False)),
        )


class JobCancelled(OrchestratorError):
    def __init__(self, reason: str = "cancelled on request") -> None:
        super().__init__(ErrorCode.CANCELLED, reason)


def describe_exception(exc: BaseException) -> OrchestratorError:
    """Turn anything into an ``OrchestratorError`` without leaking a traceback to clients."""
    if isinstance(exc, OrchestratorError):
        return exc
    if isinstance(exc, OSError):
        hint = "Check the free space and the permissions of the directories in use. The log has more."
    else:
        hint = "This is a bug in the orchestrator or a backend adapter. The log has the traceback."
    words = TracebackException(type(exc), exc, None)  # copes with exceptions that cannot be printed
    return OrchestratorError(ErrorCode.INTERNAL, f"unexpected {type(exc).__name__}: {words}", hint=hint)
