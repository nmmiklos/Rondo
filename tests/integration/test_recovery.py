"""The LLM could not be brought back, or the orchestrator died on the way."""

import asyncio
import os
import signal
import sqlite3
import subprocess

import pytest

from local_ai_orchestrator import gate
from local_ai_orchestrator.backends.process import OWNER_VARIABLE, owned_processes
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.journal import Journal
from local_ai_orchestrator.journal import TransitionState as S
from local_ai_orchestrator.models import Job, JobState, LlmState
from local_ai_orchestrator.resources.probe import MockGpu
from local_ai_orchestrator.services.mock import MockLlmService

EARLIER_BOOT = "0f0e0d0c-0b0a-4908-8706-050403020100"


async def test_restore_is_tried_several_times(world):
    w = await world()
    w.llm.failing_loads = 2
    job = await w.run()

    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
    assert w.llm.calls == ["unload", "load", "load", "load"]
    w.assert_as_before()


async def test_failed_restore_is_reported_and_finished_in_the_background(world):
    w = await world()
    w.llm.failing_loads = 5
    job = await w.run()

    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORE_FAILED)
    assert w.o.transition(job.id)["free_vram_mib"]["restore_failed"] == 16004
    assert job.artifacts, "the finished result is kept"
    assert w.o.recovery.describe()["state"] == "attention"
    refused = await w.run()
    assert refused.error["code"] == ErrorCode.RECOVERY_PENDING
    assert (await w.run("speech.synthesize", {"text": "x"})).state is JobState.SUCCEEDED

    await _until(lambda: w.o.recovery.describe()["state"] == "ok")
    assert w.o.journal.load(job.id).entries[-1].data == {"outcome": "recovered", "llm": "restored"}
    assert (await w.run()).state is JobState.SUCCEEDED
    w.assert_as_before()


async def test_background_attempts_are_bounded_but_the_owner_can_ask_for_more(world):
    w = await world(retries={"recovery_delays_s": [10, 10], "llm_load_attempts": 1})
    w.llm.failing_loads = 1000
    await w.run()
    calls = await _calls_after(w, 3600)
    assert calls.count("load") == 3  # the job's own attempt and two in the background
    assert await _calls_after(w, 36_000) == calls

    w.llm.failing_loads = 0
    assert w.o.recover(dismiss=False)["state"] == "retrying"
    await asyncio.sleep(1)
    w.assert_as_before()


async def test_owner_can_give_up_on_an_llm(world):
    w = await world(retries={"recovery_delays_s": [10]})
    w.when("restoring_services", lambda: setattr(w.llm, "reachable", False))
    job = await w.run()
    await _calls_after(w, 3600)
    assert (await w.run()).error["code"] == ErrorCode.RECOVERY_PENDING

    assert w.o.recover(dismiss=True) == {"state": "ok", "pending": []}
    assert w.o.journal.load(job.id).entries[-1].data == {"outcome": "dismissed", "llm": "restore_failed"}
    assert (await w.run()).state is JobState.SUCCEEDED


async def test_next_emergency_gets_the_full_schedule(world):
    w = await world(retries={"recovery_delays_s": [10, 3600], "llm_load_attempts": 1})
    w.llm.failing_loads = 2
    await w.run()
    await asyncio.sleep(20)  # the first attempt in the background has failed, the next is an hour away
    w.o.recover(dismiss=True)
    w.llm.load_now()

    w.llm.failing_loads = 1
    assert (await w.run()).llm is LlmState.RESTORE_FAILED
    await asyncio.sleep(20)
    w.assert_as_before()


async def test_attempt_that_is_running_cannot_be_dismissed(world):
    w = await world(retries={"llm_load_attempts": 1}, llm={"load_delay_s": 100})
    w.llm.failing_loads = 1
    await w.run()
    w.o.recover(dismiss=False)
    assert w.o.recover(dismiss=False)["state"] == "retrying", "asking twice changes nothing"
    await asyncio.sleep(50)
    with pytest.raises(OrchestratorError, match="running right now"):
        w.o.recover(dismiss=True)
    await asyncio.sleep(100)
    w.assert_as_before()


async def test_llm_that_came_back_by_itself_ends_the_emergency(world):
    w = await world()
    w.llm.failing_loads = 1000
    first = await w.run()
    w.llm.load_now()  # the user sent a chat message
    w.llm.failing_loads = 0
    job = await w.run()

    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
    assert w.o.journal.load(first.id).entries[-1].data == {
        "outcome": "recovered",
        "llm": "restored",
        "by": "somebody else",
        "models": {"llm": "mock-llm"},
    }
    w.assert_as_before()


async def test_backend_that_keeps_its_vram_is_retried_until_it_lets_go(world):
    w = await world(mock={"fault": "leaks_vram"})
    job = await w.run()

    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORE_FAILED)
    assert any("VRAM was still in use" in warning for warning in job.warnings)
    w.gpu.release("image")
    await w.o.recovery.retry_now()
    w.assert_as_before()


# -- after a crash ------------------------------------------------------------------------


def _interrupted(w, *states, services=("llm",), models=None, number=0, **header):
    """Leave behind what a crashed orchestrator would leave behind."""
    job = Job(
        id=f"job-20260101-000000-abcde{number}",
        capability="image.generate",
        backend="image",
        params={},
        simulated=True,
    )
    transition = Journal(w.o.paths.journal_dir).begin(job.id, **({"backend": "image"} | header))
    announced = {"services": list(services), "models": models or {}}
    for state in states:
        transition.record(state, **(announced if state is S.RELEASING_SERVICES else {}))
    job.state = JobState.RUNNING
    w.o._store.insert(job)
    (w.o.paths.staging_dir / job.id).mkdir()
    return job


@pytest.mark.parametrize(
    "states",
    [
        [S.RELEASING_SERVICES],
        [S.RELEASING_SERVICES, S.SERVICES_RELEASED],
        [S.RELEASING_SERVICES, S.SERVICES_RELEASED, S.STARTING_BACKEND, S.BACKEND_READY, S.EXECUTING],
        [S.RELEASING_SERVICES, S.RESTORING_SERVICES],
        [S.RELEASING_SERVICES, S.RESTORING_SERVICES, S.RESTORE_FAILED],
        [S.RELEASING_SERVICES, S.RECOVERING, S.RECOVERING, S.RESTORING_SERVICES],
    ],
    ids=lambda states: states[-1].value,
)
async def test_restart_finishes_what_a_crash_interrupted(world, states):
    w = await world(start=False, llm={"loaded": False})
    w.used_at_start += 15_000
    job = _interrupted(w, *states)
    await w.o.start()

    assert w.llm.calls == ["load"]
    assert w.steps(job)[-3:] == ["recovering", "restoring_services", "completed"]
    record = w.o.scheduler.get(job.id)
    assert (record.state, record.error["code"]) == (JobState.FAILED, ErrorCode.INTERRUPTED)
    assert record.error["retryable"]
    w.assert_as_before()


async def test_restart_does_not_load_what_was_not_loaded(world):
    w = await world(start=False, llm={"loaded": False})
    job = _interrupted(w, S.STARTING_BACKEND, S.BACKEND_READY, S.EXECUTING)
    await w.o.start()
    assert w.llm.calls == []
    assert w.steps(job)[-2:] == ["recovering", "completed"]


async def test_after_a_reboot_the_llm_loads_when_somebody_needs_it(world, monkeypatch):
    w = await world(start=False, llm={"loaded": False})
    with monkeypatch.context() as patch:
        patch.setattr("local_ai_orchestrator.journal.boot_id", lambda: EARLIER_BOOT)
        job = _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED)
    await w.o.start()
    assert w.llm.calls == []
    assert w.steps(job)[-1] == "completed"
    assert w.o.recovery.describe()["state"] == "ok"


async def test_restart_with_an_llm_that_still_does_not_load(world):
    w = await world(start=False, llm={"loaded": False})
    w.used_at_start += 15_000
    w.llm.failing_loads = 4
    _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED)
    await w.o.start()
    assert w.o.recovery.describe()["state"] == "attention"
    await _until(lambda: w.o.recovery.describe()["state"] == "ok")
    w.assert_as_before()


async def test_service_that_left_the_configuration_is_reported(world):
    w = await world(start=False)
    _interrupted(w, S.RELEASING_SERVICES, services=("llm", "former"))
    await w.o.start()
    pending = w.o.recovery.describe()["pending"][0]
    assert pending["released_services"] == ["llm", "former"]
    assert "no longer in the configuration" in str(w.o.transition(pending["transition_id"])["entries"][-1])


async def test_another_model_is_not_loaded_in_place_of_the_former_one(world):
    w = await world(start=False, llm={"loaded": False, "model": "new-model"})
    _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED, models={"llm": "old-model"})
    await w.o.start()
    assert w.llm.calls == []
    assert w.o.recovery.describe()["state"] == "attention"
    assert "llm had old-model loaded" in str(w.o.journal.unfinished()[0].to_dict())


async def test_another_model_that_is_there_already_is_good_enough(world):
    """The owner has switched to it, and the assistant works. The journal says with which one."""
    w = await world(start=False, llm={"model": "new-model"})
    job = _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED, models={"llm": "old-model"})
    await w.o.start()
    assert w.llm.calls == []
    assert w.o.transition(job.id)["entries"][-2]["data"]["model"] == "new-model"
    w.assert_as_before()


@pytest.mark.parametrize("it_happens", [True, False])
async def test_restart_while_the_llm_is_still_unloading(world, it_happens):
    """The orchestrator died before the answer. The server carries on without it."""
    w = await world(start=False)
    w.llm.simulated = False
    job = _interrupted(w, S.RELEASING_SERVICES)
    if it_happens:
        asyncio.get_running_loop().call_later(20, w.llm.unload_now)
    await w.o.start()
    assert w.llm.calls == (["load"] if it_happens else [])
    assert w.o.scheduler.get(job.id).llm is LlmState.RESTORED
    await asyncio.sleep(1000)
    w.assert_as_before()


async def test_llm_that_may_still_be_unloading_has_not_come_back(world, monkeypatch):
    w = await world(start=False)
    w.llm.simulated = False
    _interrupted(w, S.RELEASING_SERVICES)
    with monkeypatch.context() as patch:
        patch.setattr(w.o.resources, "exclusive_gpu", _no_space)
        await w.o.start()
    assert w.llm.loaded
    assert (await w.run()).error["code"] == ErrorCode.RECOVERY_PENDING
    await asyncio.sleep(1000)
    assert (await w.run()).state is JobState.SUCCEEDED
    w.assert_as_before()


async def test_restart_with_a_boot_that_cannot_be_told_apart(world, monkeypatch):
    """Without that information it is safer to load the LLM than to assume a reboot."""
    w = await world(start=False, llm={"loaded": False})
    w.used_at_start += 15_000
    _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED)
    monkeypatch.setattr("local_ai_orchestrator.journal.boot_id", lambda: None)
    await w.o.start()
    assert w.llm.calls == ["load"]
    w.assert_as_before()


async def test_job_of_the_last_run_ends_only_when_the_llm_is_back(world):
    """Its client is still waiting, and what it does next is to ask the LLM something."""
    w = await world(start=False, llm={"loaded": False, "load_delay_s": 50})
    w.used_at_start += 15_000
    job = _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED)
    starting = asyncio.create_task(w.o.start())
    await asyncio.sleep(1)
    meanwhile = await w.o.scheduler.wait(job.id, timeout_s=10)
    assert (meanwhile.state, meanwhile.stage) == (JobState.RUNNING, "recovering")

    final = await w.finish(job)
    assert (final.state, final.llm) == (JobState.FAILED, LlmState.RESTORED)
    assert w.llm.loaded
    await starting
    w.assert_as_before()


async def test_trouble_with_one_transition_does_not_cost_another_its_llm(world, monkeypatch):
    w = await world(start=False, llm={"loaded": False})
    first = _interrupted(w, S.STARTING_BACKEND, number=1)
    second = _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED, number=2)
    end_processes = w.o.recovery._end_processes

    async def broken_once(transition):
        if transition.id == first.id:
            raise RuntimeError("a bug")
        await end_processes(transition)

    monkeypatch.setattr(w.o.recovery, "_end_processes", broken_once)
    await w.o.start()
    assert w.llm.calls == ["load"]
    assert w.o.scheduler.get(second.id).llm is LlmState.RESTORED
    assert [p["transition_id"] for p in w.o.recovery.describe()["pending"]] == [first.id]


# -- after a crash, with a disk that has seen better days ---------------------------------


def _damage(w, job, *lines, by=b"\0" * 40 + b"\n"):
    path = w.o.paths.journal_dir / f"{job.id}.jsonl"
    content = path.read_bytes().splitlines(keepends=True)
    for number in lines:
        content[number] = by
    path.write_bytes(b"".join(content))
    return path


@pytest.mark.parametrize("line", [0, 1], ids=["the plan", "the announcement"])
async def test_llm_is_found_in_a_journal_with_a_damaged_line(world, line):
    w = await world(start=False, llm={"loaded": False})
    w.used_at_start += 15_000
    job = _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED, plan={"services_to_unload": ["llm"]})
    _damage(w, job, line)
    await w.o.start()
    assert w.llm.calls == ["load"]
    assert f"line {line + 1}" in w.o.transition(job.id)["damage"]
    w.assert_as_before(damaged_journal=True)


async def test_unreadable_neighbour_does_not_cost_an_llm(world):
    w = await world(start=False, llm={"loaded": False})
    w.used_at_start += 15_000
    neighbour = _interrupted(w, S.STARTING_BACKEND, number=1)
    _damage(w, neighbour, 0, 1, by=b'{"at": 1%s, "state": "planned"}\n' % (b"0" * 320))
    _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED, number=2)
    await w.o.start()
    assert w.llm.calls == ["load"]
    await w.o.recovery.require_clear()
    w.assert_as_before(damaged_journal=True)


async def test_no_service_to_look_at_does_not_mean_that_all_is_well(world):
    w = await world(start=False, services=[])
    job = _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED)
    _damage(w, job, 0, 1)
    await w.o.start()
    assert w.o.recovery.describe()["state"] == "attention"
    assert w.o.scheduler.get(job.id).llm is LlmState.RESTORE_FAILED


@pytest.mark.parametrize(("it_happens", "state"), [(True, "attention"), (False, "ok")])
async def test_unload_may_be_under_way_even_if_nobody_knows_of_which_service(world, it_happens, state):
    w = await world(start=False)
    w.llm.simulated = False
    job = _interrupted(w, S.RELEASING_SERVICES)
    _damage(w, job, 0, 1)
    if it_happens:
        asyncio.get_running_loop().call_later(20, w.llm.unload_now)
    await w.o.start()
    await asyncio.sleep(100)
    assert w.o.recovery.describe()["state"] == state
    assert w.llm.loaded is not it_happens


async def test_service_that_is_gone_says_nothing_about_an_unload_of_another(world):
    gpu = MockGpu()
    llm, other = (MockLlmService(name, gpu, vram_mib=5000, loaded=name == "llm") for name in ("llm", "other"))
    w = await world(start=False, gpu=gpu, llm=llm, services=[llm, other])
    llm.simulated = False
    job = _interrupted(w, S.RELEASING_SERVICES)
    _damage(w, job, 0, 1)
    asyncio.get_running_loop().call_later(5, other.load_now)  # somebody sends it a message
    asyncio.get_running_loop().call_later(20, llm.unload_now)  # and this one is still on its way out
    await w.o.start()
    await asyncio.sleep(10)
    with pytest.raises(OrchestratorError, match="could not bring the LLM back"):
        await w.o.recovery.require_clear()
    assert (llm.loaded, other.loaded) == (False, True)


async def test_journal_that_cannot_be_read_is_dealt_with_once(world):
    """Nothing can be written into it either, so it would look unfinished at every start."""
    w = await world(start=False)
    w.llm.simulated = False
    job = _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED, S.STARTING_BACKEND)
    path = w.o.paths.journal_dir / f"{job.id}.jsonl"
    path.chmod(0)
    asked = []

    def note(backend):
        async def clean_up(job_id):
            asked.append((backend.name, job_id))

        return clean_up

    for backend in w.o.registry:
        backend.clean_up_after_crash = note(backend)
    await w.o.start()
    assert asked == [("image", job.id), ("speech", job.id)], "it does not say which one was running"
    assert path.with_suffix(".damaged").exists()
    w.assert_as_before()


@pytest.mark.parametrize("way_out", ["somebody loads it", "the owner dismisses it"])
async def test_journal_that_does_not_name_the_llm_any_more(world, way_out):
    """Nobody knows what to load, but the owner has to hear that something may be missing."""
    w = await world(start=False, llm={"loaded": False})
    job = _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED)
    path = _damage(w, job, 0, 1)
    await w.o.start()
    assert w.llm.calls == []
    assert w.o.recovery.describe()["pending"][0]["damage"]
    assert (await w.run()).error["code"] == ErrorCode.RECOVERY_PENDING

    if way_out == "somebody loads it":
        w.llm.load_now()
    else:
        assert w.o.recover(dismiss=True)["state"] == "ok"
        assert path.with_suffix(".damaged").exists()
    assert (await w.run()).state is JobState.SUCCEEDED
    assert w.o.journal.unfinished() == []


@pytest.mark.parametrize("broken", ["write_json_atomic", "FileLock.try_acquire"])
async def test_llm_comes_back_without_the_files_of_the_lease(world, monkeypatch, broken):
    w = await world(start=False, llm={"loaded": False})
    w.used_at_start += 15_000
    _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED)
    with monkeypatch.context() as patch:
        patch.setattr(f"local_ai_orchestrator.resources.manager.{broken}", _no_space)
        await w.o.start()
        assert w.llm.calls == ["load"]
        assert (await w.run()).state is JobState.FAILED, "but no job begins without them"
        assert w.llm.calls == ["load"]
    w.assert_as_before()


async def test_llm_comes_back_without_a_history(world):
    w = await world(start=False, llm={"loaded": False})
    _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED)
    await w.o.close()
    w.o.paths.database.write_bytes(b"this is not a database " * 1000)

    w = await world(llm={"loaded": False})
    w.used_at_start += 15_000
    assert w.llm.calls == ["load"]
    assert "history is not saved" in (await w.o.status())["history_problem"]
    job = await w.run()
    assert (job.state, w.o.scheduler.recent(5)) == (JobState.SUCCEEDED, [job])
    w.assert_as_before()


async def test_result_that_cannot_be_saved_is_kept_and_saved_later(world, monkeypatch):
    w = await world()
    saved = w.o._store.get

    def disk_full():
        monkeypatch.setattr(w.o._store, "update", _database_full)
        monkeypatch.setattr(w.o._store, "insert", _database_full)

    job = w.submit()
    w.when("executing", disk_full)
    job = await w.finish(job)
    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
    assert saved(job.id).state is JobState.RUNNING
    assert w.o.scheduler.get(job.id) == w.o.scheduler.recent(1)[0] == job
    with pytest.raises(OrchestratorError, match="could not be stored") as refused:
        w.submit()
    assert refused.value.retryable
    monkeypatch.undo()

    await w.run()
    assert saved(job.id) == job
    w.assert_as_before()


async def test_record_that_cannot_be_saved_does_not_hold_up_the_others(world, monkeypatch):
    w = await world()
    update, bad = w.o._store.update, w.submit()

    def refuse_one(job):
        if job.id == bad.id:
            raise ValueError("cannot be serialised")
        update(job)

    monkeypatch.setattr(w.o._store, "update", refuse_one)
    await w.finish(bad)
    good = await w.run()
    assert w.o._store.get(good.id).state is JobState.SUCCEEDED
    assert w.o.scheduler.get(bad.id).state is JobState.SUCCEEDED


def _database_full(*_):
    raise sqlite3.OperationalError("database or disk is full")


async def test_background_attempts_survive_an_error(world, monkeypatch):
    w = await world(retries={"recovery_delays_s": [10, 10], "llm_load_attempts": 1})
    w.llm.failing_loads = 1
    job = await w.run()
    with monkeypatch.context() as patch:
        patch.setattr(w.o.resources, "exclusive_gpu", _no_space)
        await asyncio.sleep(15)
    assert w.o.recovery.describe()["state"] == "attention"
    assert "could not be attempted" in str(w.o.transition(job.id)["entries"][-1])
    await asyncio.sleep(10)
    w.assert_as_before()


@pytest.mark.parametrize("trouble", ["cancels everything", "never returns"])
async def test_background_attempts_survive_the_service(world, trouble):
    w = await world(retries={"recovery_delays_s": [10, 10], "llm_load_attempts": 1})
    w.llm.failing_loads = 1
    job = await w.run()
    load, w.llm.load = w.llm.load, _cancels_itself if trouble == "cancels everything" else asyncio.Future
    await asyncio.sleep(15)
    w.llm.load = load
    await asyncio.sleep(1000)
    assert w.llm.calls == ["unload", "load", "load"]
    assert w.o.scheduler.get(job.id).llm is LlmState.RESTORE_FAILED, "that is how the job ended"
    w.assert_as_before()


async def _cancels_itself(*_):
    asyncio.current_task().cancel()
    await asyncio.sleep(1)


@pytest.mark.parametrize(("failures", "seconds"), [(1, 20), (2, 20), (1, 10_000)])
async def test_shutdown_lets_a_running_attempt_finish(world, failures, seconds):
    """It is about to bring the LLM back. Whether it did decides if that was a clean end."""
    w = await world(retries={"recovery_delays_s": [10], "llm_load_attempts": 1})
    w.llm.failing_loads = failures
    await w.run()
    w.llm._load_delay_s = seconds
    await asyncio.sleep(15)
    assert w.o.recovery.describe()["state"] == "retrying"

    comes_back = failures == 1 and seconds == 20
    before = asyncio.get_running_loop().time()
    assert await w.o.close() is comes_back
    assert w.llm.loaded is comes_back
    assert asyncio.get_running_loop().time() - before <= 240


async def test_shutdown_does_not_hide_that_the_llm_is_missing(world):
    w = await world(retries={"recovery_delays_s": [1000]})
    w.llm.failing_loads = 1000
    await w.run()
    assert not await w.o.close()


# -- a backend that lives on when the orchestrator dies -------------------------------------


async def test_start_does_not_wait_for_the_removal_of_old_files(world, slow_disk):
    w = await world(start=False)
    slow_disk("ArtifactStore.discard_leftovers")
    (w.o.paths.staging_dir / "job-old").mkdir()
    before = asyncio.get_running_loop().time()
    await w.o.start()
    assert asyncio.get_running_loop().time() - before == pytest.approx(5)
    assert (await w.run()).state is JobState.SUCCEEDED
    await asyncio.sleep(65)
    w.assert_as_before()


async def test_start_does_not_depend_on_the_removal_of_old_files(world, monkeypatch):
    def bug(*_):
        raise RuntimeError("nobody expected this")

    with monkeypatch.context() as patch:
        for tidy_up in ("Journal.prune", "ArtifactStore.discard_leftovers"):
            patch.setattr(f"local_ai_orchestrator.orchestrator.{tidy_up}", bug)
        w = await world()
    assert (await w.run()).state is JobState.SUCCEEDED
    w.assert_as_before()


async def test_start_leaves_the_files_of_running_jobs_alone(world):
    """Those that need no GPU did not have to wait until the start was over."""
    slow_start = {"loaded": False, "load_delay_s": 10}
    w = await world(start=False, llm=slow_start, mock={"vram_mib": 0, "job_delay_s": 20})
    w.used_at_start += 15_000
    _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED)
    (w.o.paths.staging_dir / "job-old").mkdir()
    starting = asyncio.create_task(w.o.start())
    await asyncio.sleep(1)
    job = w.submit()
    await starting
    assert [path.name for path in w.o.paths.staging_dir.iterdir()] == [job.id]
    assert (await w.finish(job)).state is JobState.SUCCEEDED
    w.assert_as_before()


async def test_backend_cleans_up_after_a_crash_until_it_has_worked(world):
    w = await world(
        start=False, llm={"loaded": False}, retries={"recovery_delays_s": [10] * 4, "llm_load_attempts": 1}
    )
    w.used_at_start += 15_000
    w.llm.failing_loads = 3
    calls = []

    async def clean_up(job_id):
        calls.append((job_id, w.backend().turn.is_free))
        if len(calls) == 1:
            raise RuntimeError("the server does not answer")

    w.backend().clean_up_after_crash = clean_up
    w.backend("speech").clean_up_after_crash = _cancels_itself  # it is not asked, or it would fail for ever
    job = _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED, S.STARTING_BACKEND)
    await w.o.start()
    assert "does not answer" in str(w.o.transition(job.id)["entries"])
    await asyncio.sleep(1000)
    assert calls == [(job.id, False)] * 2, "no job can use it meanwhile, and not again after it worked"
    assert w.llm.calls == ["load"] * 4
    w.assert_as_before()


@pytest.mark.realtime
async def test_leftover_processes_are_ended_before_the_llm_returns(world):
    """Children of a backend can survive it, because the kernel only watches over the backend."""
    w = await world(start=False, llm={"loaded": False})
    w.used_at_start += 15_000
    job = _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED, S.STARTING_BACKEND)
    ours, theirs = (
        subprocess.Popen(["sleep", "60"], env={**os.environ, OWNER_VARIABLE: owner})
        for owner in (job.id, job.id + "0")
    )
    load, found = w.llm.load, []

    async def look_and_load():
        found.append(owned_processes(job.id))
        await load()

    w.llm.load = look_and_load
    try:
        await w.o.start()
        assert found == [[]]
        assert (ours.wait(5), theirs.poll()) == (-signal.SIGTERM, None)
    finally:
        for child in (ours, theirs):
            child.kill()
            child.wait()
    w.assert_as_before()


async def test_gate_is_open_while_the_recovery_loads_the_llm(world):
    """Its server asks for permission then as well."""
    w = await world(start=False, llm={"loaded": False})
    w.gpu.simulated = False  # those of a simulation never close it
    w.used_at_start += 15_000
    _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED)
    load, answers = w.llm.load, []

    async def ask_and_load():
        answers.append(gate.check(w.o.paths.runtime_dir).is_open)
        await load()

    w.llm.load = ask_and_load
    await w.o.start()
    assert answers == [True]
    w.assert_as_before()


async def test_backend_has_nothing_to_clean_up_without_a_crash(world):
    w = await world(retries={"recovery_delays_s": [10], "llm_load_attempts": 1})
    w.backend().clean_up_after_crash = _cancels_itself  # it would leave a note
    w.llm.failing_loads = 1
    job = await w.run()
    await asyncio.sleep(1000)
    assert "clean-up incomplete" not in str(w.o.transition(job.id))
    w.assert_as_before()


async def test_clean_up_after_a_crash_waits_for_the_job_that_uses_the_backend(world):
    """CPU jobs do not have to wait until the recovery has finished."""
    w = await world(start=False, mock={"vram_mib": 0, "job_delay_s": 20})
    backend, seen = w.backend(), []

    async def clean_up(job_id):
        seen.append((job_id, list(backend.calls)))

    async def takes_a_moment(transition):
        await asyncio.sleep(1)

    backend.clean_up_after_crash = clean_up
    w.o.recovery._end_processes = takes_a_moment
    crashed = _interrupted(w, S.STARTING_BACKEND)
    starting = asyncio.create_task(w.o.start())
    await asyncio.sleep(0)
    job = w.submit()
    await starting
    assert seen == [(crashed.id, ["start", "execute", "stop"])]
    assert (await w.finish(job)).state is JobState.SUCCEEDED
    w.assert_as_before()


async def test_attempt_that_had_to_wait_for_a_job_has_nothing_left_to_do(world):
    w = await world(retries={"llm_load_attempts": 1})
    w.llm.failing_loads = 1
    first = await w.run()
    w.llm.load_now()
    require_clear = w.o.recovery.require_clear

    async def attempt_begins_at_the_same_time():
        w.o.recover(dismiss=False)
        await asyncio.sleep(1)
        await require_clear()

    w.o.recovery.require_clear = attempt_begins_at_the_same_time
    second = await w.run()
    await asyncio.sleep(10)
    assert (second.state, second.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
    assert w.llm.calls == ["unload", "load"] * 2
    assert w.o.transition(first.id)["entries"][-1]["state"] == "completed", "not a word after that"
    w.assert_as_before()


async def test_dismissal_counts_only_once_it_is_written_down(world, monkeypatch):
    w = await world(retries={"recovery_delays_s": [10], "llm_load_attempts": 1})
    w.llm.failing_loads = 1000
    await w.run()
    await asyncio.sleep(20)
    with monkeypatch.context() as patch:
        patch.setattr("os.fsync", _no_space)
        with pytest.raises(OrchestratorError, match="could not be written down"):
            w.o.recover(dismiss=True)
    assert w.o.recovery.describe()["state"] == "attention"
    assert w.o.recover(dismiss=True)["state"] == "ok"
    assert w.o.journal.unfinished() == []


async def test_no_gpu_job_runs_before_recovery_has_finished(world):
    w = await world(start=False)
    refused = await w.run()
    assert refused.error["code"] == ErrorCode.RECOVERY_PENDING
    assert w.llm.calls == []
    await w.o.start()
    assert (await w.run()).state is JobState.SUCCEEDED


@pytest.mark.parametrize(
    ("last_line", "end"),
    [
        ("releasing_services", JobState.FAILED),
        ("starting_backend", JobState.FAILED),
        ("executing", JobState.SUCCEEDED),
    ],
)
async def test_llm_comes_back_even_if_that_cannot_be_written_down(world, monkeypatch, last_line, end):
    """The disk is full. Nothing new may start, but what is finished is not lost."""
    w = await world()
    job = w.submit()
    w.when(last_line, lambda: monkeypatch.setattr("os.fsync", _no_space))
    job = await w.finish(job)
    monkeypatch.undo()

    assert (job.state, job.llm) == (end, LlmState.RESTORED)
    assert bool(job.artifacts) is (end is JobState.SUCCEEDED)
    assert job.error is None or "No space left" in job.error["message"]
    assert w.llm.calls == ["unload", "load"]
    assert w.llm.loaded


async def test_nothing_is_touched_if_the_journal_cannot_be_written_before(world, monkeypatch):
    w = await world()
    monkeypatch.setattr("os.fsync", _no_space)
    job = await w.run()
    monkeypatch.undo()
    assert job.state is JobState.FAILED
    assert w.llm.calls == []
    w.assert_as_before()


def _no_space(*_, **__):
    raise OSError(28, "No space left on device")


async def _until(condition):
    for _ in range(10_000):
        if condition():
            return
        await asyncio.sleep(1)
    raise AssertionError("it never happened")


async def _calls_after(w, seconds):
    await asyncio.sleep(seconds)
    return list(w.llm.calls)


def test_errors_survive_the_trip_through_json():
    error = OrchestratorError(ErrorCode.LLM_BUSY, "busy", details={"a": 1}, hint="wait", retryable=True)
    again = OrchestratorError.from_dict(error.to_dict())
    assert again.to_dict() == error.to_dict()
    assert OrchestratorError.from_dict({"code": "from the future"}).code is ErrorCode.INTERNAL


@pytest.mark.parametrize("number", [0, 2])
@pytest.mark.parametrize("trouble", ["none", "clock set back", "first line damaged"])
async def test_what_a_later_job_left_on_the_gpu_is_removed_before_the_llm_is_loaded(
    world, monkeypatch, trouble, number
):
    """It has begun while the LLM was away for the earlier one. Both may have been submitted in the
    same second, so their names do not tell which one came first, and nothing else does for sure."""
    w = await world(start=False, llm={"loaded": False}, retries={"llm_load_attempts": 1})
    w.used_at_start += 15_000
    earlier = _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED, number=1)
    with monkeypatch.context() as patch:
        if trouble == "clock set back":
            patch.setattr("time.time", lambda: 1_000_000_000.0)
        later = _interrupted(w, S.STARTING_BACKEND, number=number, llm_is_away_for=earlier.id)
    if trouble == "first line damaged":
        _damage(w, later, 0)
    w.gpu.allocate("leftover", 12_000)

    async def stop_owned(owner, *, grace_s):
        if owner == later.id:
            w.gpu.release("leftover")
        return 1

    monkeypatch.setattr("local_ai_orchestrator.recovery.stop_owned", stop_owned)
    await w.o.start()
    assert w.llm.calls == ["load"]
    for job in (earlier, later):
        assert w.o.scheduler.get(job.id).llm is LlmState.RESTORED
    w.assert_as_before(damaged_journal=trouble == "first line damaged")


async def test_unload_without_an_answer_is_looked_after_while_the_llm_is_still_away(world):
    """Once the LLM is loaded, it takes a minute until it is sure that this unload does not come."""
    w = await world(start=False, llm={"loaded": False})
    w.llm.simulated = False  # there is nothing to wait for in a simulation
    w.used_at_start += 15_000
    earlier = _interrupted(w, S.RELEASING_SERVICES, S.SERVICES_RELEASED, number=0)
    w.o.journal.load(earlier.id).note("service released", service="llm", result="unloaded")
    later = _interrupted(w, S.RELEASING_SERVICES, number=1, llm_is_away_for=earlier.id)
    before = asyncio.get_running_loop().time()
    await w.o.start()
    assert asyncio.get_running_loop().time() - before < 1
    assert w.llm.calls == ["load"]
    for job in (earlier, later):
        assert w.o.scheduler.get(job.id).llm is LlmState.RESTORED
    w.assert_as_before()


@pytest.mark.parametrize("journal", ["is gone", "names one that is gone"])
async def test_job_does_not_say_for_ever_that_the_llm_is_away(world, journal):
    """An earlier start has brought the LLM back and set a damaged journal aside. But it was killed, or
    the disk was full, before it could save what had become of the job."""
    w = await world(start=False)
    job = _interrupted(w, S.STARTING_BACKEND, S.RECOVERING, llm_is_away_for="job-20250101-000000-abcdef")
    job.llm = LlmState.UNLOADED
    w.o._store.update(job)
    transition = w.o.journal.load(job.id)
    if journal == "is gone":
        w.o.journal.set_aside(transition)
    else:
        transition.record(S.COMPLETED, llm="unloaded")
    await w.o.start()
    assert w.o.scheduler.get(job.id).llm is LlmState.RESTORED
    w.assert_as_before()


@pytest.mark.parametrize("owner", ["job-20250101-000000-abcdef", 7, None])
async def test_journal_that_names_no_job_that_is_known(world, owner):
    w = await world(start=False)
    job = _interrupted(w, S.STARTING_BACKEND, llm_is_away_for=owner)
    await w.o.start()
    assert w.o.scheduler.get(job.id).llm is LlmState.UNTOUCHED
    w.assert_as_before()
