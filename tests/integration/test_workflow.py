"""One job's way through the machine: every step, every failure, and always back again."""

import asyncio
import dataclasses
import itertools
import json
import threading
from functools import partial
from pathlib import Path

import pytest

from local_ai_orchestrator import gate
from local_ai_orchestrator.aio import Deadline
from local_ai_orchestrator.backends.base import Result
from local_ai_orchestrator.backends.process import SupervisedProcess
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.journal import TransitionState as S
from local_ai_orchestrator.models import JobState, LlmState
from local_ai_orchestrator.resources.probe import MockGpu, MockHostMemory
from local_ai_orchestrator.services.base import OutcomeUnknown, ServiceState
from local_ai_orchestrator.services.mock import MockLlmService

WHOLE_WAY = [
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


async def test_image_job_unloads_the_llm_and_brings_it_back(world):
    w = await world()
    job = await w.run()

    assert (job.state, job.llm, job.error) == (JobState.SUCCEEDED, LlmState.RESTORED, None)
    assert w.steps(job) == WHOLE_WAY
    assert w.llm.calls == ["unload", "load"]
    assert w.backend().calls == ["start", "execute", "stop"]
    assert job.simulated
    artifact = job.artifacts[0]
    assert Path(artifact.path).read_bytes().startswith(b"\x89PNG")
    assert Path(artifact.path).parent == w.o.paths.artifact_dir / job.id
    assert artifact.details == {"width": 256, "height": 256}
    manifest = json.loads((Path(artifact.path).parent / "manifest.json").read_text())
    assert manifest["params"]["seed"] == 7
    w.assert_as_before()


async def test_cpu_job_leaves_gpu_and_llm_alone(world):
    w = await world()
    job = await w.run("speech.synthesize", {"text": "Jó reggelt!"})

    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.UNTOUCHED)
    assert w.llm.calls == []
    assert "releasing_services" not in w.steps(job)
    assert job.artifacts[0].details["duration_s"] > 0
    w.assert_as_before()


@pytest.mark.parametrize(("vram_mib", "calls"), [(492, []), (493, ["unload", "load"])])
async def test_safety_margin_decides_whether_the_llm_has_to_go(world, vram_mib, calls):
    w = await world(mock={"vram_mib": vram_mib})  # 1004 MiB are free, and 512 have to stay free
    assert (await w.run()).state is JobState.SUCCEEDED
    assert w.llm.calls == calls
    w.assert_as_before()


async def test_small_gpu_job_runs_next_to_the_llm(world):
    w = await world(mock={"vram_mib": 400})  # 16304 - 300 - 15000 = 1004 MiB are free
    job = await w.run()

    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.UNTOUCHED)
    assert w.llm.calls == []
    w.assert_as_before()


async def test_llm_that_was_not_loaded_stays_unloaded(world):
    w = await world(llm={"loaded": False})
    assert (await w.o.plan_job("image.generate", {"prompt": "x"}, None))["services_to_ask"] == ["llm"]
    job = await w.run()

    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.UNTOUCHED)
    assert w.llm.calls == ["unload"], "it could be loading at this moment, and would not say so"
    assert not w.llm.loaded


async def test_llm_that_is_loading_at_this_moment_is_waited_for(world):
    """For somebody's chat message. The memory is still free, and nothing tells what is coming."""
    w = await world(llm={"loaded": False})
    w.llm.load_for_a_chat(20)
    job = await w.run()

    assert (job.state, job.llm, job.warnings) == (JobState.SUCCEEDED, LlmState.RESTORED, [])
    assert asyncio.get_running_loop().time() > 20
    (transition,) = w.o.journal
    models = [entry.data["models"] for entry in transition.entries if "models" in entry.data]
    assert models == [{"llm": "mock-llm"}] * 2, "twice, because one of the lines may be lost"
    w.used_at_start = 300 + w.llm.expected_vram_mib
    w.assert_as_before()


@pytest.mark.parametrize("vram_mib", [4000, 6000])  # only the first has room next to the backend
async def test_another_llm_that_is_loading_while_one_has_to_go(world, vram_mib):
    gpu = MockGpu()
    loaded = MockLlmService("loaded", gpu, vram_mib=8000)
    loading = MockLlmService("loading", gpu, vram_mib=vram_mib, loaded=False)
    w = await world(
        gpu=gpu, llm=loaded, services=[loaded, loading], mock={"vram_mib": 11_000, "job_delay_s": 10}
    )
    loading.load_for_a_chat(3)
    job = await w.run()

    assert (job.state, job.llm, job.warnings) == (JobState.SUCCEEDED, LlmState.RESTORED, [])
    (transition,) = w.o.journal
    released = [e.data["service"] for e in transition.entries if e.note == "service released"]
    assert released == ["loading", "loaded"], "what is loaded can answer until the other one is ready"
    assert loading.loaded
    w.used_at_start = 300 + 8000 + vram_mib
    w.assert_as_before()


@pytest.mark.parametrize("reason", ["not allowed", "would refuse", "is down"])
async def test_llm_that_is_not_loaded_is_only_asked_if_it_can_be(world, reason):
    w = await world(llm={"loaded": False, "control_allowed": reason != "not allowed"})
    w.llm.reachable = reason != "is down"
    if reason == "would refuse":
        w.llm.inspect = partial(asyncio.sleep, 0, ServiceState(True, obstacle="wrong key"))
    job = await w.run()
    assert (job.state, w.llm.calls) == (JobState.SUCCEEDED, [])


def _does_not_answer(service):
    service.reachable, service.silent = False, True


def _breaks(service):
    service.inspect = _bug


@pytest.mark.parametrize("trouble", [_does_not_answer, _breaks])
async def test_llm_server_that_does_not_say_how_it_is_could_be_loading(world, trouble):
    w = await world(llm={"loaded": False})
    trouble(w.llm)
    job = await w.run()
    assert (job.error["code"], job.error["retryable"]) == (ErrorCode.SERVICE_UNREACHABLE, True)
    assert "llm: " in job.error["message"]
    assert (w.llm.calls, w.backend().calls) == ([], [])


@pytest.mark.parametrize("is_there", [True, False])
async def test_llm_that_has_loaded_half_of_its_model(world, is_there):
    """It says nothing, and the memory does not tell whose it is."""
    w = await world(llm={"loaded": False})
    w.llm.reachable = is_there
    w.gpu.allocate("somebody", 7000)
    job = await w.run()
    assert (job.error["code"], job.error["retryable"]) == (ErrorCode.INSUFFICIENT_VRAM, True)
    assert ("loading its model right now, try again soon" in job.error["hint"]) == is_there
    assert w.llm.calls == []


async def test_not_even_the_names_of_the_programs_are_needed_to_say_no(world, monkeypatch):
    w = await world(llm={"loaded": False})
    w.gpu.allocate("somebody", 7000)
    look = w.gpu.snapshot
    monkeypatch.setattr(w.gpu, "snapshot", lambda *, details=False: _raise_a_bug() if details else look())
    job = await w.run()
    assert job.error["code"] == ErrorCode.INSUFFICIENT_VRAM
    assert (job.error["details"]["free_mib"], job.error["details"]["largest_users"]) == (9004, [])


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("start_fails", ErrorCode.BACKEND_START_FAILED),
        ("never_ready", ErrorCode.BACKEND_START_TIMEOUT),
        ("out_of_memory", ErrorCode.BACKEND_OUT_OF_MEMORY),
        ("crash", ErrorCode.BACKEND_CRASHED),
        ("hang", ErrorCode.JOB_TIMEOUT),
        ("ignores_cancel", ErrorCode.JOB_TIMEOUT),
        ("invalid_artifact", ErrorCode.INVALID_ARTIFACT),
    ],
)
async def test_llm_comes_back_after_every_kind_of_backend_failure(world, fault, code):
    w = await world(mock={"fault": fault})
    job = await w.run()

    assert (job.state, job.llm) == (JobState.FAILED, LlmState.RESTORED)
    assert job.error["code"] == code
    assert job.artifacts == []
    assert not (w.o.paths.artifact_dir / job.id).exists()
    assert w.backend().calls[-1] == "stop"
    w.assert_as_before()


def _raise(error):
    raise error


def _cancel_the_current_task():
    asyncio.current_task().cancel()


@pytest.mark.parametrize("method", ["start", "is_ready", "execute", "unexpected_exit", "stop"])
@pytest.mark.parametrize(
    "disaster",
    [partial(_raise, asyncio.CancelledError), partial(_raise, SystemExit), _cancel_the_current_task],
    ids=["CancelledError", "SystemExit", "cancel"],
)
async def test_llm_comes_back_even_if_a_backend_tries_to_end_everything(world, method, disaster):
    """None of them is an ``Exception``, so they pass by everything that catches one."""
    w = await world()
    real = getattr(w.backend(), method)

    async def misbehave(*_):
        if method == "stop":
            await real()
        disaster()
        await asyncio.sleep(1)

    setattr(w.backend(), method, misbehave)
    job = await w.run()

    assert (job.state, job.llm) == (
        JobState.SUCCEEDED if method == "stop" else JobState.FAILED,
        LlmState.RESTORED,
    )
    w.assert_as_before()


async def test_job_ends_even_if_the_task_it_runs_in_is_cancelled(world):
    w = await world()
    requirements = w.backend().requirements

    def misbehave(*args):
        _cancel_the_current_task()
        return requirements(*args)

    w.backend().requirements = misbehave
    job = await w.run()
    assert (job.state, job.error["code"]) == (JobState.FAILED, ErrorCode.INTERNAL)
    w.assert_as_before()


def _raise_a_bug(*_, **__):
    raise RuntimeError("nobody expected this")


async def _bug(*_, **__):
    _raise_a_bug()


async def test_vram_that_cannot_be_measured_does_not_keep_the_llm_away(world, monkeypatch):
    w = await world()
    w.when("stopping_backend", lambda: monkeypatch.setattr(w.o.resources, "measure", _bug))
    job = await w.run()

    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
    assert "could not be measured" in job.warnings[0]
    (transition,) = w.o.journal
    assert transition.free_vram_mib == {"planned": 1004, "starting_backend": 16004}, "no old number"
    w.assert_as_before()


async def test_journal_tells_how_much_vram_was_free_at_each_step(world):
    w = await world()
    await w.run()
    await w.run("speech.synthesize", {"text": "x"})

    speech, image = w.o.transitions(2)["transitions"]
    assert image["free_vram_mib"] == {
        "planned": 1004,
        "starting_backend": 16004,
        "backend_stopped": 16004,
        "completed": 1004,
    }
    assert "free_vram_mib" not in speech, "it never came near the GPU"


async def test_journal_shows_vram_that_gets_lost_from_job_to_job(world, monkeypatch):
    ids = iter(["job-c", "job-b", "job-a"])  # not in order, like those of the same second
    monkeypatch.setattr("local_ai_orchestrator.scheduler.new_job_id", lambda: next(ids))
    w = await world()
    unload, lost = w.llm.unload, itertools.count(100, 100)

    async def unload_and_lose_some(*args, **kwargs):
        result = await unload(*args, **kwargs)
        w.gpu.allocate("driver", next(lost))
        return result

    w.llm.unload = unload_and_lose_some
    for _ in range(3):
        assert (await w.run()).warnings == [], "no job has reason to complain"
    newest_first = w.o.transitions(3)["transitions"]
    assert [t["free_vram_mib"]["backend_stopped"] for t in newest_first] == [15704, 15804, 15904]


async def test_job_does_not_depend_on_the_vram_in_its_journal(world, monkeypatch):
    w = await world()
    with monkeypatch.context() as patch:
        w.when("restoring_services", lambda: patch.setattr(w.o.resources, "measure", _bug))
        job = await w.run()

    assert (job.state, job.llm, job.warnings) == (JobState.SUCCEEDED, LlmState.RESTORED, [])
    assert "completed" not in w.o.transitions(1)["transitions"][0]["free_vram_mib"]
    w.assert_as_before()


async def test_result_does_not_depend_on_the_removal_of_leftovers(world, monkeypatch):
    w = await world()
    with monkeypatch.context() as patch:
        w.when("completed", lambda: patch.setattr(w.o.artifacts, "discard", _raise_a_bug))
        job = await w.run()

    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
    w.o.artifacts.discard_leftovers(w.o.scheduler.is_active)  # as the next start does
    w.assert_as_before()


async def test_llm_comes_back_even_if_there_is_a_bug_on_the_way_back(world, monkeypatch):
    w = await world()
    monkeypatch.setattr("local_ai_orchestrator.conductor._Run._end_survivors", _bug)
    job = await w.run()

    assert (job.state, job.error["code"]) == (JobState.FAILED, ErrorCode.INTERNAL)
    assert w.llm.calls == ["unload", "load"]
    assert w.o.journal.unfinished() == []


@pytest.mark.parametrize("step", ["stopping_backend", "backend_stopped", "restoring_services"])
async def test_step_that_cannot_be_reported_is_still_taken(world, step):
    w = await world()

    def bug():
        raise RuntimeError("something nobody expected")

    w.when(step, bug)
    job = await w.run()
    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
    w.assert_as_before()


async def test_backend_that_returns_nothing_has_failed(world):
    w = await world()
    w.backend()._produce = lambda run: Result()
    job = await w.run()
    assert (job.state, job.error["code"]) == (JobState.FAILED, ErrorCode.INVALID_ARTIFACT)
    assert "returned nothing" in job.error["message"]
    w.assert_as_before()


async def test_output_that_is_not_a_file_is_checked_as_well(world):
    w = await world()

    async def execute(run):
        return Result(output={"text": {"a", "set"}})

    w.backend().execute = execute
    job = await w.run()

    assert (job.state, job.llm) == (JobState.FAILED, LlmState.RESTORED)
    assert job.error["code"] == ErrorCode.INVALID_ARTIFACT
    w.assert_as_before()


@pytest.mark.parametrize(
    ("step", "message", "llm"),
    [
        ("open_staging", "no directory for the output could be made within 60 s", "untouched"),
        ("check", "the output could not be checked within 60 s", "restored"),
        ("publish", "the output could not be published within 60 s", "restored"),
    ],
)
async def test_disk_that_hangs_does_not_keep_the_llm_away(world, slow_disk, step, message, llm):
    w = await world(llm={"load_delay_s": 10})
    slow_disk(f"ArtifactStore.{step}")
    started = asyncio.get_running_loop().time()
    job = await w.run()
    assert asyncio.get_running_loop().time() - started >= 60, "it was waited for, and not done on the spot"
    error = {"code": "disk_timeout", "message": message, "retryable": True}
    assert (job.error, job.llm) == (error, llm)
    if step == "check":
        assert not (w.o.paths.artifact_dir / job.id).exists(), "it is too late for that"
    await asyncio.sleep(10)
    w.o.artifacts.discard_leftovers(w.o.scheduler.is_active)  # as the next start does
    w.assert_as_before()


async def test_nobody_waits_for_the_removal_of_old_files(world, slow_disk):
    """Not the next job, and not the end of the daemon. The result was there long before."""
    w = await world(timeouts={"llm_away_s": 0})
    slow_disk("ArtifactStore.discard")
    first, second = w.submit(), w.submit()
    await w.reach(first, "completed")
    await w.reach(second, "executing")
    assert first.state is JobState.RUNNING, "it is still waiting for the disk"
    now = asyncio.get_running_loop().time
    before = now()
    assert await w.o.close(Deadline(30))
    assert 5 <= now() - before < 10
    assert (first.state, second.state) == (JobState.SUCCEEDED, JobState.CANCELLED)
    await asyncio.sleep(65)
    w.assert_as_before()


async def test_recovery_does_not_wait_for_the_removal_of_old_files(world, slow_disk):
    w = await world(retries={"llm_load_attempts": 1, "recovery_delays_s": [1]})
    slow_disk("ArtifactStore.discard")
    w.llm.failing_loads = 1
    job = w.submit()
    await w.reach(job, "restore_failed")
    before = asyncio.get_running_loop().time()
    await w.reach(job, "completed")
    assert asyncio.get_running_loop().time() - before < 4
    await asyncio.sleep(65)
    w.assert_as_before()


@pytest.mark.realtime
async def test_thread_that_really_hangs(world, monkeypatch):
    """The same once more without any tricks: nobody can end it, and the LLM is back nevertheless."""
    monkeypatch.setattr("local_ai_orchestrator.aio._DISK_S", 0.2)
    w, disk = await world(), threading.Event()
    monkeypatch.setattr(w.o.artifacts, "check", lambda *_: disk.wait(60))
    try:
        job = await w.run()
        assert (job.error["code"], job.llm) == ("disk_timeout", "restored")
        assert not disk.is_set()
    finally:
        disk.set()
    w.assert_as_before()


@pytest.mark.realtime
async def test_driver_that_hangs_does_not_keep_the_llm_away(world, monkeypatch):
    """Its files can block whoever reads them. That must not be the one who has to load the LLM."""
    monkeypatch.setattr("local_ai_orchestrator.resources.manager._LONGEST_MEASUREMENT_S", 0.2)
    w, driver = await world(), threading.Event()
    look = w.gpu.snapshot
    w.when("stopping_backend", lambda: setattr(w.gpu, "snapshot", lambda **_: driver.wait(60)))
    try:
        job = await w.run()
        assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
        assert "took longer than 0.2 s" in job.warnings[0]
        with pytest.raises(OrchestratorError, match="took longer") as error:
            await w.o.inspect_resources()
        assert error.value.code is ErrorCode.GPU_PROBE_FAILED
        assert not driver.is_set()
    finally:
        driver.set()
        w.gpu.snapshot = look
    w.assert_as_before()


@pytest.mark.realtime
async def test_disk_that_hangs_does_not_keep_anybody_from_measuring(world):
    """All the threads that everybody shares wait for it."""
    w, disk = await world(), threading.Event()
    hanging = [asyncio.create_task(asyncio.to_thread(disk.wait, 60)) for _ in range(40)]
    try:
        await asyncio.sleep(0.1)
        assert (await asyncio.wait_for(w.o.inspect_resources(), 5))["gpu"]["free_mib"] == 1004
    finally:
        disk.set()
        await asyncio.gather(*hanging)


async def test_nonsense_as_progress_does_not_spoil_the_answers(world):
    w = await world()
    seen = []

    async def execute(run):
        for fraction in (0.5, 7, -1, float("nan"), "half", object()):
            run.report(fraction, ValueError("x" * 1000))
            status = json.dumps(await w.o.status(), allow_nan=False)
            seen.append(json.loads(status)["jobs"][0].get("progress"))
        return Result(output={"text": "done"})

    w.backend().execute = execute
    assert (await w.run()).state is JobState.SUCCEEDED
    assert seen == [0.5, 1, 0, 0, None, None]
    w.assert_as_before()


async def test_words_that_are_not_utf8_do_not_block_the_answers(world):
    """Names of files on old disks are like that, and Python passes them on as they are."""
    w = await world()

    async def execute(run):
        run.report(0.5, "reading caf\udce9.png")
        json.dumps(await w.o.status(), ensure_ascii=False).encode()
        raise RuntimeError("cannot read caf\udce9.png")

    w.backend().execute = execute
    job = await w.run()
    assert "caf?.png" in job.error["message"]
    assert w.o._store.get(job.id).error == job.error
    w.assert_as_before()


async def test_backend_gets_a_second_chance_to_start(world):
    w = await world(mock={"fault": "start_fails_once"})
    job = await w.run()

    assert job.state is JobState.SUCCEEDED
    assert w.backend().calls == ["start", "stop", "start", "execute", "stop"]
    assert w.steps(job).count("starting_backend") == 2
    assert w.llm.calls == ["unload", "load"]
    w.assert_as_before()


async def test_no_second_start_beside_the_first(world):
    """The first attempt has failed, but it is still being cleaned up in the same object."""
    w = await world(mock={"fault": "start_fails_once"})
    w.let_stop_take(100)
    job = await w.run()
    assert job.error["code"] == ErrorCode.BACKEND_START_FAILED
    assert w.backend().calls == ["start", "stop"]
    w.assert_as_before()


async def test_job_that_is_over_cannot_start_a_process_any_more(world, tmp_path):
    """Otherwise it would run beside the LLM, and nobody would look for it."""
    w = await world()
    refused = asyncio.get_running_loop().create_future()

    async def start(run):
        try:
            await asyncio.sleep(1000)
        except asyncio.CancelledError:
            await asyncio.sleep(1000)
        late = SupervisedProcess(["/bin/true"], owner=run.job_id, log_file=tmp_path / "log")
        with pytest.raises(OrchestratorError, match="its job is over"):
            await late.start()
        refused.set_result(True)

    w.backend().start = start
    assert (await w.run()).error["code"] == ErrorCode.BACKEND_START_TIMEOUT
    assert await refused
    w.assert_as_before()


async def test_starting_is_not_repeated_forever(world):
    w = await world(mock={"fault": "start_fails"}, retries={"backend_start_attempts": 3})
    await w.run()
    assert w.backend().starts == 3


async def test_backend_that_cannot_stop_cleanly_does_not_keep_the_llm_away(world):
    w = await world(mock={"fault": "stop_fails"})
    job = await w.run()

    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
    assert "did not stop cleanly" in job.warnings[0]
    w.assert_as_before()


@pytest.mark.parametrize(
    "stage", ["releasing_services", "services_released", "starting_backend", "backend_ready", "executing"]
)
async def test_cancelling_at_any_stage_brings_the_llm_back(world, stage):
    w = await world()
    job = w.submit()
    w.when(stage, lambda: w.o.scheduler.cancel(job.id, "changed my mind"))
    job = await w.finish(job)

    assert job.state is JobState.CANCELLED
    assert job.error["message"] == "changed my mind"
    assert job.artifacts == []
    w.assert_as_before()


@pytest.mark.parametrize("stage", ["stopping_backend", "restoring_services"])
async def test_cancelling_too_late_keeps_the_finished_result(world, stage):
    w = await world()
    job = w.submit()
    w.when(stage, lambda: w.o.scheduler.cancel(job.id))
    job = await w.finish(job)

    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
    w.assert_as_before()


async def test_cancelling_ends_the_wait_for_a_busy_llm(world):
    w = await world(timeouts={"llm_idle_wait_s": 3000})
    w.llm.busy_answers = 1000
    job = w.submit()
    await asyncio.sleep(5)
    assert await _seconds_until_cancelled(w, job) < 2
    assert (job.llm, set(w.llm.calls)) == (LlmState.UNTOUCHED, {"unload"})
    w.assert_as_before()


async def test_cancelling_does_not_wait_for_a_backend_that_starts_slowly(world):
    w = await world(mock={"start_delay_s": 100})
    job = w.submit()
    await w.reach(job, "starting_backend")
    assert await _seconds_until_cancelled(w, job) < 10
    assert "backend_ready" not in w.steps(job)
    w.assert_as_before()


async def _seconds_until_cancelled(w, job):
    now = asyncio.get_running_loop().time
    before = now()
    w.o.scheduler.cancel(job.id)
    await w.finish(job)
    assert job.state is JobState.CANCELLED
    return now() - before


@pytest.mark.parametrize("vram_mib", [0, 12_000], ids=["CPU", "GPU"])
async def test_cancelled_before_its_turn_leaves_no_trace(world, vram_mib):
    w = await world(mock={"vram_mib": vram_mib})
    job = w.submit()
    w.o.scheduler.cancel(job.id)
    await w.finish(job)
    assert (job.state, job.llm) == (JobState.CANCELLED, LlmState.UNTOUCHED)
    assert w.o.journal.load(job.id) is None
    w.assert_as_before()


async def test_cancelled_while_waiting_for_the_gpu_never_touches_anything(world):
    w = await world()
    first, second = w.submit(), w.submit()
    await w.reach(first, "executing")
    w.o.scheduler.cancel(second.id)
    second = await w.finish(second)

    assert (second.state, second.llm) == (JobState.CANCELLED, LlmState.UNTOUCHED)
    assert first.state is JobState.RUNNING
    assert w.o.journal.load(second.id) is None
    assert (await w.finish(first)).state is JobState.SUCCEEDED
    w.assert_as_before()


# -- the LLM has other users --------------------------------------------------------------


async def test_waits_until_the_llm_has_finished_its_answer(world):
    w = await world()
    w.llm.busy_answers = 5
    job = await w.run()

    assert job.state is JobState.SUCCEEDED
    assert w.llm.calls == ["unload"] * 6 + ["load"]
    w.assert_as_before()


async def test_never_cuts_off_a_long_answer(world):
    w = await world(timeouts={"llm_idle_wait_s": 10})
    w.llm.busy_answers = 1000
    job = await w.run()

    assert (job.state, job.llm) == (JobState.FAILED, LlmState.UNTOUCHED)
    assert job.error["code"] == ErrorCode.LLM_BUSY
    assert w.backend().calls == []
    assert "load" not in w.llm.calls
    w.assert_as_before()


async def test_answer_in_front_of_the_job_may_still_need_the_model(world):
    """The server has to load it for that, and asks the gate first. If the gate stayed shut,
    the job would wait for the answer and the answer for the job."""
    w = await world(llm={"loaded": False})
    w.gpu.simulated = False  # a simulated lease never closes the gate
    w.used_at_start += 15_000
    w.llm.busy_answers = 1_000_000
    answers = []

    def gate_is_open():
        return gate.check(w.o.paths.runtime_dir).is_open

    async def answer():
        while not gate_is_open():
            await asyncio.sleep(0.25)
        w.llm.load_now()
        await asyncio.sleep(5)
        w.llm.busy_answers = 0

    def question_arrives():
        assert not gate_is_open()
        answers.append(asyncio.create_task(answer()))

    job = w.submit()
    w.when("releasing_services", question_arrives)
    job = await w.finish(job)

    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
    assert answers[0].done()
    w.assert_as_before()


@pytest.mark.parametrize(
    "error",
    [OutcomeUnknown(ErrorCode.SERVICE_UNREACHABLE, "no complete answer within 60 s"), KeyError("a bug")],
    ids=["no answer", "bug"],
)
@pytest.mark.parametrize("it_happens", [True, False])
async def test_unload_that_was_not_answered_may_still_happen(world, it_happens, error):
    """The LLM still looks loaded then, but it must not disappear after the job has ended."""
    w = await world()
    w.llm.simulated = False

    async def unload():
        if it_happens:
            asyncio.get_running_loop().call_later(20, w.llm.unload_now)
        raise error

    w.llm.unload = unload
    job = await w.run()

    assert (job.state, job.llm) == (
        JobState.FAILED,
        LlmState.RESTORED if it_happens else LlmState.UNTOUCHED,
    )
    assert w.llm.calls == (["load"] if it_happens else [])
    assert w.backend().calls == []
    await asyncio.sleep(1000)
    w.assert_as_before()


@pytest.mark.parametrize("silent_from", [0, 10])
async def test_silence_does_not_mean_that_the_unload_has_happened(world, silent_from):
    """The server is too busy to answer for a moment. When it is back it still says "loaded",
    and answers a request to load the model with "it is", but the engine is about to end."""
    w = await world()
    w.llm.simulated = False
    loop = asyncio.get_running_loop()

    async def unload():
        loop.call_later(silent_from, setattr, w.llm, "reachable", False)
        loop.call_later(silent_from + 5, setattr, w.llm, "reachable", True)
        loop.call_later(30, w.llm.unload_now)
        await asyncio.sleep(0.1)
        raise OutcomeUnknown(ErrorCode.SERVICE_UNREACHABLE, "no complete answer within 60 s")

    w.llm.unload = unload
    job = await w.run()

    assert (job.state, job.llm) == (JobState.FAILED, LlmState.RESTORED)
    await asyncio.sleep(1000)
    w.assert_as_before()


async def test_service_that_was_never_asked_is_known_to_be_untouched(world):
    """Otherwise it would be watched for a minute, in case its unload still happens."""
    gpu = MockGpu(64_000, 300)
    first, second = (MockLlmService(name, gpu, vram_mib=15_000) for name in ("first", "second"))
    first.simulated = second.simulated = False
    first.failing_unloads = 1
    w = await world(gpu=gpu, services=[first, second], mock={"vram_mib": 20_000})
    before = asyncio.get_running_loop().time()
    job = await w.run()

    assert (job.state, job.llm) == (JobState.FAILED, LlmState.UNTOUCHED)
    assert (first.calls, second.calls) == (["unload"], [])
    assert asyncio.get_running_loop().time() - before < 1
    w.assert_as_before()


async def test_llm_that_unloaded_itself_first_is_not_loaded(world):
    w = await world()
    real_unload = w.llm.unload

    async def too_late():
        w.llm.unload_now()
        return await real_unload()

    w.llm.unload = too_late
    job = await w.run()

    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.UNTOUCHED)
    assert w.llm.calls == ["unload"]
    assert w.o.journal.unfinished() == []


async def test_reports_when_somebody_reloads_the_llm_during_a_job(world):
    w = await world(mock={"vram_mib": 900, "job_delay_s": 20}, llm={"vram_mib": 14_700})
    w.gpu.allocate("desktop", 1000)  # the backend does not fit next to the LLM, but only just
    w.used_at_start = w.gpu.snapshot().used_mib
    job = w.submit()
    await w.reach(job, "executing")
    w.gpu.allocate("desktop", 700)
    w.llm.load_now()
    w.gpu.release("image")
    w.gpu.allocate("desktop", 1000)
    job = await w.finish(job)

    assert (job.state, job.llm, len(job.warnings)) == (JobState.SUCCEEDED, LlmState.RESTORED, 1)
    assert "loaded its model" in job.warnings[0]
    assert asyncio.get_running_loop().time() < 25, "memory that the LLM has is not waited for"
    w.assert_as_before()


@pytest.mark.parametrize("was_down", [False, True])
async def test_reports_when_an_llm_loads_that_was_not_loaded_before(world, was_down):
    """No matter whether it could be asked when the job was planned."""
    w = await world(llm={"loaded": False}, mock={"vram_mib": 700, "job_delay_s": 20})
    w.llm.reachable = not was_down

    def gets_a_message():
        w.llm.reachable = True
        w.llm.load_now()

    w.when("executing", gets_a_message)
    job = await w.run()

    assert (job.state, job.llm, len(job.warnings)) == (JobState.SUCCEEDED, LlmState.UNTOUCHED, 1)
    assert "loaded its model" in job.warnings[0]
    w.used_at_start = 300 + w.llm.expected_vram_mib
    w.assert_as_before()


async def test_reports_when_an_llm_loads_while_another_one_is_away(world):
    gpu = MockGpu()
    away = MockLlmService("away", gpu, vram_mib=8000)
    small = MockLlmService("small", gpu, vram_mib=3000, loaded=False)
    w = await world(gpu=gpu, llm=away, services=[away, small], mock={"vram_mib": 11_000, "job_delay_s": 20})
    w.when("executing", small.load_now)
    job = await w.run()

    assert (job.state, job.llm, len(job.warnings)) == (JobState.SUCCEEDED, LlmState.RESTORED, 1)
    assert job.warnings[0].startswith("small was asked something during the job")
    w.used_at_start = 300 + 8000 + 3000
    w.assert_as_before()


# -- refused before anything is touched ---------------------------------------------------


async def test_job_that_can_never_fit(world):
    w = await world(mock={"vram_mib": 16000})
    job = await w.run()

    assert job.error["code"] == ErrorCode.INSUFFICIENT_VRAM
    assert not job.error["retryable"]
    assert "hint" not in job.error, "only the backend knows what could be changed"
    assert w.llm.calls == []
    w.assert_as_before()


async def test_job_that_does_not_fit_next_to_other_programs(world):
    w = await world()
    w.gpu.allocate("game", 900)
    w.gpu.allocate("browser", 50)
    w.backend().options = w.backend().options.model_copy(update={"vram_mib": 15000})
    job = await w.run()

    assert job.error["code"] == ErrorCode.INSUFFICIENT_VRAM
    assert "would be free at most" in job.error["message"]
    users = {u["name"]: u["vram_mib"] for u in job.error["details"]["largest_users"]}
    assert users["game"] == 900
    assert w.llm.calls == []


async def test_vram_that_is_not_released_is_noticed_and_the_llm_comes_back(world):
    """The service says it is unloaded, but the measurement disagrees."""
    w = await world()
    real_unload = w.llm.unload

    async def unload_and_lose_the_memory():
        result = await real_unload()
        w.gpu.allocate("zombie", 9000)
        return result

    w.llm.unload = unload_and_lose_the_memory
    job = w.submit()
    w.when("restoring_services", lambda: w.gpu.release("zombie"))
    job = await w.finish(job)

    assert job.error["code"] == ErrorCode.INSUFFICIENT_VRAM
    assert job.error["details"]["largest_users"][0]["name"] == "zombie"
    assert job.error["details"]["waited_s"] == 30
    assert w.backend().calls == []
    assert job.llm is LlmState.RESTORED


async def test_cancelled_while_it_waits_for_the_vram(world):
    """The driver takes its time, or somebody else was faster."""
    w = await world()
    w.when("services_released", lambda: w.gpu.allocate("zombie", 9000))
    job = w.submit()
    w.when("restoring_services", lambda: w.gpu.release("zombie"))
    asyncio.get_running_loop().call_later(5, w.o.scheduler.cancel, job.id)
    job = await w.finish(job)

    assert (job.state, job.llm, w.backend().calls) == (JobState.CANCELLED, LlmState.RESTORED, [])
    assert asyncio.get_running_loop().time() < 6
    w.assert_as_before()
    w.assert_as_before()


async def test_too_little_ram(world):
    w = await world(mock={"ram_mib": 10_000}, memory=MockHostMemory(available_mib=11_000))
    job = await w.run()

    assert job.error["code"] == ErrorCode.INSUFFICIENT_RAM
    assert w.backend().calls == []
    assert job.llm is LlmState.RESTORED
    w.assert_as_before()


async def test_ram_that_this_computer_does_not_have(world):
    w = await world(mock={"ram_mib": 40_000})
    job = await w.run()

    assert job.error["code"] == ErrorCode.INSUFFICIENT_RAM
    assert not job.error["retryable"]
    assert "hint" not in job.error
    assert w.llm.calls == []
    w.assert_as_before()


async def test_unload_that_would_be_refused_is_not_even_tried(world):
    w = await world()
    why = "services.api_key_file cannot be read"
    look = w.llm.inspect

    async def inspect():
        return dataclasses.replace(await look(), obstacle=why)

    w.llm.inspect = inspect
    job = await w.run()
    assert (job.state, job.llm) == (JobState.FAILED, LlmState.UNTOUCHED)
    assert why in job.error["message"]
    assert w.llm.calls == []
    assert w.o.journal.load(job.id) is None
    w.assert_as_before()


async def test_llm_is_not_touched_without_permission(world):
    w = await world(llm={"control_allowed": False})
    job = await w.run()

    assert job.error["code"] == ErrorCode.SERVICE_CONTROL_DISABLED
    assert "allow_control" in job.error["hint"]
    assert w.llm.calls == []
    w.assert_as_before()


async def test_unload_that_was_refused_needs_no_restore(world):
    w = await world()
    w.llm.simulated = False  # only a real one is watched after an unload without an answer
    w.llm.failing_unloads = 1
    job = await w.run()

    assert (job.state, job.llm) == (JobState.FAILED, LlmState.UNTOUCHED)
    assert job.error["code"] == ErrorCode.SERVICE_ERROR
    assert w.llm.calls == ["unload"]
    assert w.backend().calls == []
    journal = w.o.journal.load(job.id)
    assert (journal.announced_services, journal.released_services) == (["llm"], [])
    w.assert_as_before()


async def test_model_of_the_llm_is_written_down_twice(world):
    """One damaged line must not lead to another model than the one that was loaded."""
    w = await world(llm={"model": "muse"})
    job = await w.run()

    first, *_, last = [e for e in w.o.journal.load(job.id).entries if "models" in e.data]
    assert (first.state, last.state) == (S.PLANNED, S.RELEASING_SERVICES)
    assert first.data["models"] == last.data["models"] == {"llm": "muse"}


async def test_plan_says_what_would_happen_and_does_nothing(world):
    w = await world()
    plan = await w.o.plan_job("image.generate", {"prompt": "x"}, None)

    assert plan["services_to_unload"] == ["llm"]
    assert plan["expected_free_vram_mib"] == 16004
    assert plan["simulated"]
    assert w.llm.calls == [] and w.backend().calls == []
    assert w.o.scheduler.recent(5) == []


# -- the gate -----------------------------------------------------------------------------


async def test_gate_is_closed_only_while_the_backend_owns_the_gpu(world):
    w = await world()
    w.gpu.simulated = False  # a simulated lease never closes the gate
    is_open = {}

    def look(state):
        is_open[state] = gate.check(w.o.paths.runtime_dir).is_open

    for state in WHOLE_WAY[1:]:
        w.when(state, partial(look, state))
    real_load = w.llm.load

    async def load():
        look("the moment of loading")
        await real_load()

    w.llm.load = load
    await w.run()

    assert not any(is_open[state] for state in WHOLE_WAY[1:-2])
    assert is_open["the moment of loading"]
    assert gate.check(w.o.paths.runtime_dir).is_open


async def test_gate_ignores_simulations(world):
    w = await world()
    is_open = []
    w.when("executing", lambda: is_open.append(gate.check(w.o.paths.runtime_dir).is_open))
    await w.run()
    assert is_open == [True]
