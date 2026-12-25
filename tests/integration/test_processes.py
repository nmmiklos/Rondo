"""Real child processes: they are always found again, and strangers are never touched."""

import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from local_ai_orchestrator.backends import process
from local_ai_orchestrator.backends.process import (
    OWNER_VARIABLE,
    SupervisedProcess,
    owned_processes,
    stop_owned,
)
from local_ai_orchestrator.errors import ErrorCode
from local_ai_orchestrator.models import JobState, LlmState

pytestmark = pytest.mark.realtime
SLEEP = [sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(60)"]
STUBBORN = [SLEEP[0], "-c", "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); " + SLEEP[2]]


@pytest.fixture
def owner(request):
    """Unique per test, so that tests can run side by side."""
    return f"test-{os.getpid()}-{request.node.name}"


async def started(argv, owner, tmp_path, **settings):
    process = SupervisedProcess(argv, owner=owner, log_file=tmp_path / "log", **settings)
    await process.start()
    while "ready" not in process.tail():
        await asyncio.sleep(0.01)
    return process


async def test_start_and_stop(tmp_path, owner):
    process = await started(SLEEP, owner, tmp_path)
    assert owned_processes(owner) == [process.pid]
    assert os.getsid(process.pid) == process.pid, "Ctrl-C in our terminal does not reach it"
    await process.stop()
    assert owned_processes(owner) == []
    assert await process.wait() == -signal.SIGTERM


async def test_process_that_ignores_sigterm_is_killed(tmp_path, owner):
    process = await started(STUBBORN, owner, tmp_path)
    before = time.monotonic()
    await process.stop(grace_s=0.3)
    assert await process.wait() == -signal.SIGKILL
    assert 0.3 <= time.monotonic() - before < 3


async def test_grandchildren_are_found_even_without_their_parent(tmp_path, owner):
    script = "import subprocess, sys; subprocess.Popen(['sleep', '60']); print('ready', flush=True)"
    process = await started([sys.executable, "-c", script], owner, tmp_path)
    await process.wait()
    (orphan,) = owned_processes(owner)
    assert Path(f"/proc/{orphan}/comm").read_text() == "sleep\n"
    assert await stop_owned(owner, grace_s=5) == 1
    assert owned_processes(owner) == []


async def test_processes_of_others_are_never_touched(tmp_path, owner):
    """Same program, similar marker, same user. Only the exact owner counts."""
    markers = [
        {},
        {OWNER_VARIABLE: owner + "-2"},
        {OWNER_VARIABLE: owner[:-1]},
        {"X": f"{OWNER_VARIABLE}={owner}"},
    ]
    strangers = [subprocess.Popen(["sleep", "60"], env={**os.environ, **marker}) for marker in markers]
    try:
        process = await started(SLEEP, owner, tmp_path)
        assert owned_processes(owner) == [process.pid]
        await process.stop()
        assert [s.poll() for s in strangers] == [None] * 4
    finally:
        for stranger in strangers:
            stranger.kill()
            stranger.wait()


async def test_number_that_changed_hands_is_not_signalled(owner, monkeypatch):
    """It is ours when the list is made, and somebody else's when the signal is about to be sent."""
    stranger = subprocess.Popen(SLEEP, env={**os.environ, OWNER_VARIABLE: owner}, stdout=subprocess.DEVNULL)
    really_marked, answers = process._has_marker, iter([True])

    def marked(pid, marker):
        return next(answers, False) if pid == stranger.pid else really_marked(pid, marker)

    monkeypatch.setattr(process, "_has_marker", marked)
    try:
        assert await stop_owned(owner, grace_s=0) == 0
        assert stranger.poll() is None
    finally:
        stranger.kill()
        stranger.wait()


def test_nothing_is_started_for_an_orchestrator_that_is_gone(tmp_path):
    """It may die between starting the launcher and the moment when the kernel watches over it."""
    command = [sys.executable, "-IS", str(process._LAUNCHER), "1", "/bin/touch", str(tmp_path / "started")]
    done = subprocess.run(command, capture_output=True, text=True, timeout=20)
    assert (done.returncode, done.stderr.strip()) == (1, "the orchestrator is already gone")
    assert not (tmp_path / "started").exists()


async def test_backend_dies_with_the_orchestrator(tmp_path, owner):
    script = f"""
import asyncio, sys
from pathlib import Path
from local_ai_orchestrator.backends.process import SupervisedProcess
async def main():
    process = SupervisedProcess({SLEEP!r}, owner={owner!r}, log_file=Path({str(tmp_path / "log")!r}))
    await process.start()
    while "ready" not in process.tail():
        await asyncio.sleep(0.01)
    print(process.pid, flush=True)
    await asyncio.sleep(60)
asyncio.run(main())
"""
    parent = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    pid = int(parent.stdout.readline())
    assert owned_processes(owner) == [pid]
    parent.kill()
    parent.communicate()
    for _ in range(200):
        if not owned_processes(owner):
            break
        await asyncio.sleep(0.01)
    assert owned_processes(owner) == []


async def test_secrets_of_the_orchestrator_are_not_inherited(tmp_path, owner, monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "secret")
    show = "import os; print(sorted(os.environ), 'ready', flush=True)"
    process = await started([sys.executable, "-c", show], owner, tmp_path, env={"EXTRA": "1"})
    await process.wait()
    assert "SOME_API_KEY" not in process.tail()
    assert "EXTRA" in process.tail()
    assert (tmp_path / "log").stat().st_mode & 0o777 == 0o600


async def test_description_of_a_death_contains_the_last_words(tmp_path, owner):
    script = "import sys; print('ready', flush=True); sys.exit('HIP out of memory')"
    process = await started([sys.executable, "-c", script], owner, tmp_path)
    assert await process.exit_description() == "exit status 1; last output: ready | HIP out of memory"


async def test_program_that_does_not_exist(tmp_path, owner):
    with pytest.raises(ValueError, match="absolute"):
        SupervisedProcess(["python"], owner=owner, log_file=tmp_path / "log")
    process = SupervisedProcess(["/no/such/program"], owner=owner, log_file=tmp_path / "log")
    await process.start()
    assert "No such file" in await process.exit_description()


# -- the same through a whole job ---------------------------------------------------------

FAST = {"retries": {"backend_start_attempts": 1}, "timeouts": {"job_s": 20}}


def worker(fault="none"):
    options = {"fault": fault, "stop_grace_s": 0.3}
    return [{"name": "worker", "kind": "mock-worker", "options": options, "job_timeout_s": 1}]


async def test_job_in_a_separate_process(world):
    w = await world(backends=worker(), **FAST)
    job = await w.run()
    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
    assert job.artifacts[0].details == {"width": 256, "height": 256}
    assert owned_processes(job.id) == []
    w.assert_as_before()


@pytest.mark.parametrize(
    ("fault", "code", "words"),
    [
        ("exit_at_start", ErrorCode.BACKEND_CRASHED, "simulated failure at start"),
        ("crash", ErrorCode.BACKEND_CRASHED, "killed by signal 9"),
        ("hang", ErrorCode.JOB_TIMEOUT, "did not finish"),
    ],
)
async def test_failures_of_a_separate_process(world, fault, code, words):
    w = await world(backends=worker(fault), retries={"backend_start_attempts": 1}, timeouts={"job_s": 1})
    job = await w.run()
    assert (job.state, job.llm) == (JobState.FAILED, LlmState.RESTORED)
    assert job.error["code"] == code
    assert words in str(job.error)
    assert owned_processes(job.id) == []
    w.assert_as_before()


async def test_last_words_are_for_the_client_and_not_for_the_journal(world, caplog):
    """Many programs print the prompt that they are working on."""
    w = await world(backends=worker("exit_at_start"), retries={"backend_start_attempts": 2})
    job = await w.run()
    assert job.error["details"] == {"last_output": "simulated failure at start | simulated failure at start"}
    journal = w.o.journal.load(job.id).path.read_text()
    assert "trying again" in journal
    assert "simulated failure" not in journal + caplog.text + str([r.__dict__ for r in caplog.records])


async def test_cancelled_worker_is_gone_before_the_llm_returns(world):
    w = await world(backends=worker("hang"), **FAST)
    job = w.submit()
    await w.reach(job, "executing")
    assert len(owned_processes(job.id)) == 1
    left_at_restore = []
    w.when("restoring_services", lambda: left_at_restore.extend(owned_processes(job.id)))
    w.o.scheduler.cancel(job.id)
    job = await w.finish(job)
    assert job.state is JobState.CANCELLED
    assert left_at_restore == []
    w.assert_as_before()


async def test_process_that_outlives_its_stop_is_killed_before_the_llm_returns(world):
    """The backend grants its process more time than the orchestrator grants the backend."""
    w = await world(
        backends=[
            {
                "name": "worker",
                "kind": "mock-worker",
                "options": {"fault": "ignores_sigterm", "stop_grace_s": 25},
            }
        ],
        timeouts={"backend_stop_s": 0.3},
    )
    job = w.submit()
    left_at_restore = []
    w.when("restoring_services", lambda: left_at_restore.append(owned_processes(job.id)))
    job = await w.finish(job)

    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
    assert left_at_restore == [[]]
    assert "left 1 process(es) running" in str(job.warnings)
    w.assert_as_before()
