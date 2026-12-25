"""Kill the orchestrator at every step of a job, start it again, and look at what is left.

Everything around it is as real as it can be without a GPU: separate processes, SIGKILL,
the HTTP adapter for Strata, the sysfs probe and files on disk. Only the server and the
sysfs tree are fakes.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from fakes.strata import KEY, MODEL, FakeStrata
from fakes.sysfs import FakeSysfs
from local_ai_orchestrator import gate
from local_ai_orchestrator.backends.process import owned_processes
from local_ai_orchestrator.errors import ErrorCode
from local_ai_orchestrator.models import JobState, LlmState
from support import one_job

pytestmark = pytest.mark.realtime
STATES = [
    "planned",
    "releasing_services",
    "services_released",
    "starting_backend",
    "backend_ready",
    "executing",
    "executed",
    "stopping_backend",
    "backend_stopped",
    "restoring_services",
    "completed",
]
NOT_ASKED_YET = ["planned", "releasing_services"]


class Machine:
    def __init__(self, root, server, sysfs):
        self.root, self.server, self.sysfs = root, server, sysfs
        (root / "api.key").write_text(KEY)
        self.config = root / "config.toml"
        self.config.write_text(f"""
mode = "live"
[paths]
state_dir = "{root}/state"
runtime_dir = "{root}/run"
artifact_dir = "{root}/out"
[gpu]
probe = "amd"
[timeouts]
llm_unload_s = 0.5
[retries]
llm_load_backoff_s = 0.05
recovery_delays_s = [0.05, 0.1, 0.2]
[[services]]
name = "llm"
kind = "strata"
base_url = "{server.url}"
model = "{MODEL}"
api_key_file = "{root}/api.key"
expected_vram_mib = 15000
allow_control = true
[[backends]]
name = "worker"
kind = "mock-worker"
""")

    def die_at(self, state, moment, *extra):
        command = [sys.executable, one_job.__file__, self.config, self.sysfs.root, state, moment, *extra]
        done = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert done.returncode == -9, f"it was supposed to be killed at {state}: {done.stderr}"

    def orchestrator(self):
        return one_job.build(self.config, self.sysfs.root)


@pytest.fixture
def machine(tmp_path):
    sysfs = FakeSysfs(tmp_path / "fake")
    with FakeStrata(sysfs=sysfs) as server:
        yield Machine(tmp_path, server, sysfs)


async def assert_repaired(machine, *had_a_result):
    """Tells for each job, in the order in which they were submitted, whether it ``had_a_result``."""
    o = machine.orchestrator()
    jobs = o.scheduler.recent(10)[::-1]
    was_away = not machine.server.loaded
    await o.start()
    try:
        assert machine.server.loaded, "the assistant is back"
        assert o.journal.unfinished() == []
        assert o.recovery.describe()["state"] == "ok"
        assert gate.check(o.paths.runtime_dir).is_open
        assert list(o.paths.staging_dir.iterdir()) == []
        for job, has_a_result in zip(jobs, had_a_result, strict=True):
            assert owned_processes(job.id) == []
            has_a_journal = o.journal.load(job.id) is not None
            job = o.scheduler.get(job.id)
            if has_a_result:
                assert (job.state, job.error) == (JobState.SUCCEEDED, None)
                assert Path(job.artifacts[0].path).stat().st_size == job.artifacts[0].bytes
                assert "interrupted" in job.warnings[-1]
            else:
                assert (job.state, job.artifacts) == (JobState.FAILED, [])
                assert job.error["code"] == ErrorCode.INTERRUPTED
            if has_a_result or (was_away and has_a_journal):
                assert job.llm is LlmState.RESTORED, "and it does not say otherwise"
            else:
                assert job.llm in (LlmState.RESTORED, LlmState.UNTOUCHED), "it was not away for this one"
        # And it is not merely tidy, it works.
        job = o.scheduler.submit("image.generate", {"prompt": "again", "width": 256, "height": 256})
        job = await o.scheduler.wait(job.id, timeout_s=30)
        assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
    finally:
        assert await o.close()


@pytest.mark.parametrize("moment", ["before", "after"])
@pytest.mark.parametrize("state", STATES)
async def test_killed_at_any_step(machine, state, moment):
    machine.die_at(state, moment)
    await assert_repaired(machine, STATES.index(state) >= STATES.index("executed"))


@pytest.mark.parametrize("moment", ["before", "after"])
@pytest.mark.parametrize("state", STATES)
async def test_killed_in_a_job_that_runs_while_the_llm_is_away(machine, state, moment):
    """The journal of the first job is what brings the LLM back, wherever the second one was."""
    machine.die_at(state, moment, "second")
    assert not machine.server.loaded
    assert machine.server.posts() == ["/unload"] * (1 if state in NOT_ASKED_YET else 2)
    await assert_repaired(machine, True, STATES.index(state) >= STATES.index("executed"))


@pytest.mark.parametrize("moment", ["before", "after"])
@pytest.mark.parametrize("state", ["restoring_services", "completed"])
async def test_killed_when_the_llm_comes_back_after_several_jobs(machine, state, moment):
    machine.die_at(state, moment, "first")
    assert machine.server.loaded == (state == "completed")
    await assert_repaired(machine, True, True)


@pytest.mark.parametrize("state", ["recovering", "restoring_services", "completed"])
async def test_killed_again_during_the_recovery_of_two_jobs(machine, state):
    machine.die_at("executing", "after", "second")
    machine.die_at(state, "after", "recover")
    machine.die_at(state, "after", "recover")
    await assert_repaired(machine, True, False)


@pytest.mark.parametrize("state", ["recovering", "restoring_services", "completed"])
async def test_killed_again_during_the_recovery(machine, state):
    machine.die_at("executing", "after")
    assert not machine.server.loaded
    machine.die_at(state, "after", "recover")
    await assert_repaired(machine, False)


async def test_killed_where_there_is_no_llm(machine):
    """Nobody has to come back then, but what is left of the job has to go."""
    everything = machine.config.read_text()
    before, _, services = everything.partition("[[services]]")
    machine.config.write_text(before + "[[backends]]" + services.partition("[[backends]]")[2])
    machine.server.unload()
    machine.die_at("executing", "after")
    o = machine.orchestrator()
    (job,) = o.scheduler.recent(10)
    await o.start()
    assert (o.scheduler.get(job.id).error["code"], job.llm) == (ErrorCode.INTERRUPTED, LlmState.UNTOUCHED)
    assert (owned_processes(job.id), o.journal.unfinished()) == ([], [])
    job = o.scheduler.submit("image.generate", {"prompt": "again", "width": 256, "height": 256})
    job = await o.scheduler.wait(job.id, timeout_s=30)
    assert (job.state, job.llm, job.warnings) == (JobState.SUCCEEDED, LlmState.UNTOUCHED, [])
    assert machine.server.posts() == [], "it was not asked for anything"
    assert await o.close()


async def test_llm_that_needs_more_than_one_attempt_after_a_crash(machine):
    machine.die_at("executing", "after")
    machine.server.failing_loads = 2
    await assert_repaired(machine, False)


async def test_llm_that_was_loaded_by_a_chat_message_meanwhile(machine):
    machine.die_at("executing", "after")
    machine.server.load()
    posts = len(machine.server.posts())
    o = machine.orchestrator()
    await o.start()
    assert len(machine.server.posts()) == posts, "nothing to do, so nothing is sent"
    assert o.journal.unfinished() == []
    assert await o.close()
