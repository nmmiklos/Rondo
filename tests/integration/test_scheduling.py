"""Who gets the GPU, and when."""

import asyncio
import subprocess
import sys

import pytest

from local_ai_orchestrator import gate
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.models import JobState, LlmState
from support.world import IMAGE


async def test_gpu_jobs_run_one_at_a_time_in_order(world):
    w = await world()
    backend, running, order, overlaps = w.backend(), 0, [], []
    start, stop = backend.start, backend.stop

    async def watched_start(run):
        nonlocal running
        running += 1
        overlaps.append(running)
        order.append(run.job_id)
        await start(run)

    async def watched_stop():
        nonlocal running
        await stop()
        running -= 1

    backend.start, backend.stop = watched_start, watched_stop
    jobs = [w.submit() for _ in range(5)]
    finished = await asyncio.gather(*(w.finish(j) for j in jobs))

    assert [j.state for j in finished] == [JobState.SUCCEEDED] * 5
    assert order == [j.id for j in jobs]
    assert overlaps == [1] * 5
    w.assert_as_before()


async def test_cpu_job_does_not_wait_for_the_gpu(world):
    w = await world(mock={"job_delay_s": 600})
    image = w.submit()
    await w.reach(image, "executing")
    speech = await w.run("speech.synthesize", {"text": "közben"})

    assert speech.state is JobState.SUCCEEDED
    assert image.state is JobState.RUNNING
    await w.finish(image)
    w.assert_as_before()


@pytest.mark.parametrize(("slots", "together"), [(1, 1), (2, 2), (3, 2)])
async def test_cpu_jobs_share_the_slots_and_every_backend_has_one_at_a_time(world, slots, together):
    names = ("first", "second")
    w = await world(
        limits={"cpu_slots": slots}, backends=[{"name": name, "kind": "mock-speech"} for name in names]
    )
    running, most, most_per_backend = [], 0, 0

    def watch(backend):
        execute = backend.execute

        async def watched(run):
            nonlocal most, most_per_backend
            running.append(backend.name)
            most = max(most, len(running))
            most_per_backend = max(most_per_backend, running.count(backend.name))
            result = await execute(run)
            running.remove(backend.name)
            return result

        backend.execute = watched

    for name in names:
        watch(w.backend(name))
    jobs = [w.submit("speech.synthesize", {"text": "x"}, names[n % 2]) for n in range(6)]
    for job in jobs:
        assert (await w.finish(job)).state is JobState.SUCCEEDED
    assert (most, most_per_backend) == (together, 1)
    w.assert_as_before()


async def test_waiting_for_a_busy_backend_is_bounded_and_can_be_cancelled(world):
    w = await world(
        limits={"cpu_slots": 3},
        timeouts={"resource_wait_s": 60},
        backends=[{"name": "speech", "kind": "mock-speech", "options": {"job_delay_s": 800}}],
    )
    first, second, third = (w.submit("speech.synthesize", {"text": "x"}) for _ in range(3))
    await w.reach(first, "executing")
    w.o.scheduler.cancel(third.id)
    assert (await w.finish(third)).state is JobState.CANCELLED
    second = await w.finish(second)
    assert second.error["code"] == ErrorCode.RESOURCE_WAIT_TIMEOUT
    assert "speech was still busy" in second.error["message"]
    assert (await w.finish(first)).state is JobState.SUCCEEDED
    assert (await w.run("speech.synthesize", {"text": "x"})).state is JobState.SUCCEEDED
    w.assert_as_before()


@pytest.mark.parametrize("vram_mib", [0, 12_000], ids=["CPU", "GPU"])
async def test_next_job_waits_until_the_backend_has_really_stopped(world, vram_mib):
    """``stop`` ignores that its time is over. The object it works on is not free until it ends,
    but nobody has to wait for that with the LLM unloaded, or with its gate closed."""
    w = await world(mock={"vram_mib": vram_mib}, limits={"cpu_slots": 2})
    w.gpu.simulated = False
    backend, events = w.backend(), []
    start = backend.start

    async def watched_start(run):
        events.append("start")
        await start(run)

    backend.start = watched_start
    w.let_stop_take(100, then=lambda: events.append("stopped"))
    first, second = w.submit(), w.submit()
    first = await w.finish(first)
    assert "still running after 30 s" in first.warnings[0]
    await asyncio.sleep(10)
    assert (second.state, events) == (JobState.QUEUED, ["start"])
    assert w.llm.loaded
    assert gate.check(w.o.paths.runtime_dir).is_open

    assert (await w.finish(second)).state is JobState.SUCCEEDED
    assert events == ["start", "stopped", "start"]
    await asyncio.sleep(100)
    w.assert_as_before()


async def test_missing_llm_does_not_have_to_wait_for_a_job_that_waits_for_its_backend(world):
    """Both need the GPU lease, and the job could not begin without the LLM anyway."""
    w = await world(retries={"llm_load_attempts": 1})
    w.let_stop_take(1000)
    w.llm.failing_loads = 1
    assert (await w.run()).llm is LlmState.RESTORE_FAILED
    assert (await w.run()).error["code"] == ErrorCode.RECOVERY_PENDING
    await asyncio.sleep(40)
    assert w.llm.calls == ["unload", "load", "load"]
    w.assert_as_before()


async def test_waiting_for_the_gpu_is_bounded_and_names_the_holder(world):
    w = await world(mock={"job_delay_s": 800}, timeouts={"resource_wait_s": 60})
    first, second = w.submit(), w.submit()
    second = await w.finish(second)

    assert (second.state, second.llm) == (JobState.FAILED, LlmState.UNTOUCHED)
    assert second.error["code"] == ErrorCode.RESOURCE_WAIT_TIMEOUT
    assert second.error["details"]["held_by"] == {"job_id": first.id, "phase": "exclusive"}
    assert (await w.finish(first)).state is JobState.SUCCEEDED
    w.assert_as_before()


async def test_queue_is_limited(world):
    w = await world(limits={"max_queued_jobs": 2})
    jobs = [w.submit(), w.submit()]
    with pytest.raises(OrchestratorError) as refused:
        w.submit()
    assert refused.value.code is ErrorCode.QUEUE_FULL
    for job in jobs:
        await w.finish(job)
    assert (await w.run()).state is JobState.SUCCEEDED


async def test_wait_returns_on_every_change_and_at_the_end(world):
    w = await world()
    job = w.submit()
    seen = [job.revision]
    while not job.state.is_final:
        job = await w.o.scheduler.wait(job.id, timeout_s=1000, revision=job.revision)
        seen.append(job.revision)
    assert seen == sorted(set(seen)) and len(seen) > 5


async def test_wait_gives_up_after_the_timeout(world):
    w = await world(mock={"job_delay_s": 500})
    job = await w.o.scheduler.wait(w.submit().id, timeout_s=5)
    assert job.state is JobState.RUNNING
    await w.finish(job)


async def test_unknown_job(world):
    w = await world()
    for ask in (w.o.scheduler.get, w.o.scheduler.cancel):
        with pytest.raises(OrchestratorError) as error:
            ask("job-20260101-000000-abcdef")
        assert error.value.code is ErrorCode.UNKNOWN_JOB


async def test_random_values_are_settled_and_stored_at_submission(world):
    w = await world()
    params = {k: v for k, v in IMAGE.items() if k != "seed"}
    first, second = await w.run(params=params), await w.run(params=params)
    assert isinstance(first.params["seed"], int)
    assert first.params["seed"] != second.params["seed"]
    assert first.artifacts[0].sha256 != second.artifacts[0].sha256
    again = await w.run(params=first.params)
    assert again.artifacts[0].sha256 == first.artifacts[0].sha256


async def test_shutdown_cancels_the_jobs_and_brings_the_llm_back(world):
    w = await world(mock={"job_delay_s": 500})
    running, waiting = w.submit(), w.submit()
    await w.reach(running, "executing")
    closing = asyncio.create_task(w.o.scheduler.close(240))
    await asyncio.sleep(0)
    with pytest.raises(OrchestratorError) as refused:
        w.submit()
    assert refused.value.code is ErrorCode.SHUTTING_DOWN
    assert await closing

    assert (running.state, running.llm) == (JobState.CANCELLED, LlmState.RESTORED)
    assert (waiting.state, waiting.llm) == (JobState.CANCELLED, LlmState.UNTOUCHED)
    assert "shutting down" in running.error["message"]
    w.assert_as_before()


async def test_shutdown_does_not_wait_forever(world):
    w = await world(llm={"load_delay_s": 10_000})
    job = w.submit()
    await w.reach(job, "executing")
    assert not await w.o.scheduler.close(60)
    assert w.o.journal.unfinished()[0].state == "restoring_services"
    await w.finish(job)


_HOLD_THE_LOCK = """
import sys
from pathlib import Path
from local_ai_orchestrator.locks import FileLock, write_json_atomic
from local_ai_orchestrator import gate
runtime_dir = Path(sys.argv[1])
assert FileLock(gate.lock_file(runtime_dir, "mock-0")).try_acquire()
write_json_atomic(gate.state_file(runtime_dir, "mock-0"), {"job_id": "job-elsewhere", "phase": "exclusive"})
print("locked", flush=True)
sys.stdin.read()
"""


@pytest.mark.realtime
async def test_another_process_can_hold_the_gpu_too(world):
    w = await world(timeouts={"resource_wait_s": 0.5}, mock={"start_delay_s": 0, "job_delay_s": 0})
    other = subprocess.Popen(
        [sys.executable, "-c", _HOLD_THE_LOCK, w.o.paths.runtime_dir],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert other.stdout.readline() == "locked\n"
        blocked = await w.run()
        assert blocked.error["code"] == ErrorCode.RESOURCE_WAIT_TIMEOUT
        assert blocked.error["details"]["held_by"]["job_id"] == "job-elsewhere"
        assert not gate.check(w.o.paths.runtime_dir).is_open
        assert w.llm.calls == []
    finally:
        other.kill()  # dies without cleaning up: the kernel gives the lock back
        other.communicate()
    assert gate.check(w.o.paths.runtime_dir).is_open
    assert (await w.run()).state is JobState.SUCCEEDED
    w.assert_as_before()
