"""Job records in SQLite, so results and history outlive the daemon.

The journal, not this database, decides what has to be recovered. Losing the newest
write in a power cut therefore costs a history entry, never the LLM.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from local_ai_orchestrator.capabilities import explain
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.logs import Log
from local_ai_orchestrator.models import Job, JobState

log = Log(__name__)
SCHEMA_VERSION = 1
_SCHEMA = """
CREATE TABLE jobs (
    id         TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    state      TEXT NOT NULL,
    record     TEXT NOT NULL
) STRICT;
CREATE INDEX jobs_by_time ON jobs (created_at, id);
"""


class JobStore:
    def __init__(self, path: Path | str) -> None:
        if isinstance(path, Path):
            with contextlib.suppress(OSError):  # then SQLite has the same problem, and can explain it
                os.close(os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600))
        self._db = sqlite3.connect(path, isolation_level=None)
        try:
            self._prepare(path)
        except BaseException:
            self._db.close()
            raise

    def _prepare(self, path: Path | str) -> None:
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = NORMAL")
        version: int = self._db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            self._db.executescript(f"BEGIN; {_SCHEMA} PRAGMA user_version = {SCHEMA_VERSION}; COMMIT;")
        elif version != SCHEMA_VERSION:
            raise OrchestratorError(
                ErrorCode.INVALID_CONFIG,
                f"{path} has schema version {version}, this program knows version {SCHEMA_VERSION}",
                hint="It was written by a different release. Use that one, or move the file away.",
            )

    def close(self) -> None:
        self._db.close()

    def insert(self, job: Job) -> None:
        self._db.execute(
            "INSERT INTO jobs (id, created_at, state, record) VALUES (?, ?, ?, ?)",
            (job.id, job.created_at, job.state.value, job.model_dump_json()),
        )

    def update(self, job: Job) -> None:
        self._db.execute(
            "UPDATE jobs SET state = ?, record = ? WHERE id = ?",
            (job.state.value, job.model_dump_json(), job.id),
        )

    def get(self, job_id: str) -> Job | None:
        found = self._many("SELECT record FROM jobs WHERE id = ?", (job_id,))
        return found[0] if found else None

    def recent(self, limit: int = 20) -> list[Job]:
        return self._many("SELECT record FROM jobs ORDER BY created_at DESC, id DESC LIMIT ?", (limit,))

    def unfinished(self) -> list[Job]:
        states = (JobState.QUEUED.value, JobState.RUNNING.value)
        return self._many("SELECT record FROM jobs WHERE state IN (?, ?) ORDER BY created_at, id", states)

    def prune(self, keep: int) -> None:
        """Forget the oldest finished jobs. Their artifacts stay: those belong to the user."""
        self._db.execute(
            "DELETE FROM jobs WHERE state NOT IN ('queued', 'running') AND id NOT IN "
            "(SELECT id FROM jobs ORDER BY created_at DESC, id DESC LIMIT ?)",
            (keep,),
        )

    def _many(self, query: str, values: Iterable[object]) -> list[Job]:
        jobs = []
        for (record,) in self._db.execute(query, tuple(values)):
            try:
                jobs.append(Job.model_validate_json(record))
            except ValidationError as exc:  # one bad record must not hide all the others
                log.error("job.unreadable", error=explain(exc))
        return jobs
