import os
import sqlite3

import pytest

from local_ai_orchestrator.errors import OrchestratorError
from local_ai_orchestrator.models import Job, JobState, new_job_id
from local_ai_orchestrator.store import JobStore


@pytest.fixture
def path(tmp_path):
    return tmp_path / "jobs.sqlite3"


@pytest.fixture
def store(path):
    s = JobStore(path)
    yield s
    s.close()


def make(number, state=JobState.SUCCEEDED):
    return Job(
        id=f"job-{number}",
        capability="image.generate",
        backend="b",
        params={"prompt": "árvíztűrő"},
        simulated=True,
        state=state,
        created_at=number,
    )


def test_jobs_outlive_the_process(path, store):
    job = make(1, JobState.RUNNING)
    store.insert(job)
    job.state, job.output = JobState.SUCCEEDED, {"text": "kész"}
    store.update(job)
    other = JobStore(path)
    assert other.get("job-1") == job
    assert other.get("job-2") is None
    other.close()


def test_newest_first_and_unfinished_in_order(store):
    for number, state in enumerate((JobState.RUNNING, JobState.FAILED, JobState.QUEUED)):
        store.insert(make(number, state))
    assert [j.id for j in store.recent(2)] == ["job-2", "job-1"]
    assert [j.id for j in store.unfinished()] == ["job-0", "job-2"]


def test_pruning_keeps_the_newest_and_everything_unfinished(store):
    store.insert(make(0, JobState.RUNNING))
    for number in range(1, 6):
        store.insert(make(number))
    store.prune(keep=2)
    assert [j.id for j in store.recent(10)] == ["job-5", "job-4", "job-0"]


def test_unknown_schema_is_left_alone(path, store):
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version = 99")
    db.close()
    with pytest.raises(OrchestratorError, match="version 99"):
        JobStore(path)


def test_identifiers_are_unique_and_sortable(monkeypatch):
    first, second = new_job_id(), new_job_id()
    assert first != second
    monkeypatch.setattr("local_ai_orchestrator.models.time.strftime", lambda _: "20991231-235959")
    assert new_job_id() > max(first, second)


def test_one_bad_record_does_not_hide_the_others(store):
    for number in range(3):
        store.insert(make(number, JobState.RUNNING))
    store._db.execute("UPDATE jobs SET record = '{}' WHERE id = 'job-1'")
    assert [j.id for j in store.recent()] == ["job-2", "job-0"]
    assert [j.id for j in store.unfinished()] == ["job-0", "job-2"]
    assert store.get("job-1") is None


def test_times_are_never_negative():
    """The clock was set back while the job was waiting, and again while it was running."""
    job = make(1000)
    job.started_at, job.finished_at = 900, 800
    public = job.public()
    assert (public["waited_s"], public["ran_s"]) == (0, 0)


def test_nobody_else_can_read_the_prompts(path):
    previous = os.umask(0)
    try:
        JobStore(path).close()
    finally:
        os.umask(previous)
    assert path.stat().st_mode & 0o777 == 0o600
