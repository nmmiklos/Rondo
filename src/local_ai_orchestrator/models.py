"""The job record: what is stored, and what clients get to see."""

from __future__ import annotations

import secrets
import time
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from local_ai_orchestrator.capabilities import Capability


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_final(self) -> bool:
        return self not in (JobState.QUEUED, JobState.RUNNING)


class LlmState(StrEnum):
    """What the job did to the resident LLM."""

    UNTOUCHED = "untouched"
    UNLOADED = "unloaded"
    RESTORED = "restored"
    RESTORE_FAILED = "restore_failed"


class Artifact(BaseModel):
    path: str
    media_type: str
    bytes: int
    sha256: str
    details: dict[str, Any] = Field(default_factory=dict)


class Job(BaseModel):
    id: str
    capability: Capability
    backend: str
    params: dict[str, Any]
    simulated: bool

    state: JobState = JobState.QUEUED
    stage: str = "queued"
    """The step of the workflow: the names are those of the recovery journal."""
    progress: float | None = None
    message: str = ""
    """What the backend says about its progress."""
    llm: LlmState = LlmState.UNTOUCHED
    created_at: float = Field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    artifacts: list[Artifact] = Field(default_factory=list)
    output: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: dict[str, Any] | None = None

    revision: int = 0
    """Goes up with every change, so a client can wait for the next one."""

    def public(self, *, brief: bool = False) -> dict[str, Any]:
        """``brief`` is for lists: without what can be long."""
        out: dict[str, Any] = {
            "job_id": self.id,
            "capability": self.capability.value,
            "backend": self.backend,
            "state": self.state.value,
            "stage": self.stage,
            "simulated": self.simulated,
            "llm": self.llm.value,
            "created_at": _iso(self.created_at),
            "revision": self.revision,
        }
        if not self.state.is_final:
            if self.progress is not None:
                out["progress"] = round(self.progress, 3)
            if self.message:
                out["message"] = self.message
        if self.started_at is not None:
            # Never negative, even if the clock was set back in between.
            out["waited_s"] = round(max(0.0, self.started_at - self.created_at), 1)
            out["ran_s"] = round(max(0.0, (self.finished_at or time.time()) - self.started_at), 1)
        if self.finished_at is not None:
            out["finished_at"] = _iso(self.finished_at)
        if not brief:
            out["params"] = self.params
        for key in ("artifacts", "output", "warnings", "error"):
            if (value := getattr(self, key)) and not (brief and key == "output"):
                out[key] = [a.model_dump() for a in value] if key == "artifacts" else value
        return out


def new_job_id() -> str:
    """Sortable, safe as a directory name, and short enough for a model to copy."""
    return f"job-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="seconds")
