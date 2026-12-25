"""Several jobs in one go: the LLM leaves once, and comes back once, whatever happens in between."""

import asyncio
from pathlib import Path

import pytest

from local_ai_orchestrator import gate
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.locks import FileLock
from local_ai_orchestrator.models import JobState, LlmState

WELL = (JobState.SUCCEEDED, LlmState.RESTORED, [])
ONE_GO, ONE_BY_ONE = ["unload", "unload", "load"], ["unload", "load", "unload", "load"]
"""What the LLM is asked for by two jobs. The second one always asks as well, to be sure."""


def result(job):
    return job.state, job.llm, job.warnings


def times_away(w):
    return w.llm.calls.count("load")


def now():
    return asyncio.get_running_loop().time()


@pytest.fixture
def jobs(world):
    """``await jobs(3, mock=...)`` submits them at the same moment, like the calls in one answer of an LLM."""

    async def start(count, **settings):
        w = await world(**settings)
        w.gpu.simulated = False  # the gate of a simulation is always open
        return w, [w.submit() for _ in range(count)]

    return start


async def finish(w, jobs):
    return [await w.finish(job) for job in jobs]


async def test_llm_is_unloaded_and_loaded_once_for_all_that_wait(jobs):
    w, (first, *others) = await jobs(4)
    assert [result(job) for job in await finish(w, [first, *others])] == [WELL] * 4
    assert w.llm.calls == ["unload"] * 4 + ["load"]
    assert w.backend().calls == ["start", "execute", "stop"] * 4, "each has a backend process of its own"
    assert len({job.artifacts[0].path for job in [first, *others]}) == 4

    assert w.o.journal.load(first.id).is_away_for is None
    for job in others:
        journal = w.o.journal.load(job.id)
        assert (journal.is_away_for, journal.released_services, journal.llm) == (first.id, [], "unloaded")
    w.assert_as_before()


async def test_nobody_gets_an_answer_before_the_llm_is_back(jobs):
    """The model that has asked is the one that is away."""
    w, (first, second, third) = await jobs(3)
    await w.reach(third, "executing")
    assert [job.state for job in (first, second, third)] == [JobState.RUNNING] * 3
    assert [job.llm for job in (first, second, third)] == [LlmState.UNLOADED] * 3
    for done in (first, second):
        assert Path(done.artifacts[0].path).exists()
        assert "the LLM comes back after the other jobs" in done.public()["message"]
    assert not w.llm.loaded
    w.llm._load_delay_s = 10
    await w.reach(first, "restoring_services")
    before = now()
    assert [result(job) for job in await finish(w, [second, third, first])] == [WELL] * 3
    assert 10 <= now() - before < 11
    w.assert_as_before()


async def test_gate_stays_closed_from_the_first_unload_to_the_return_of_the_llm(jobs):
    w, waiting = await jobs(3)
    seen = []

    def look(transition):
        write = transition._write_state

        def write_and_look(state, data):
            write(state, data)
            is_open = gate.check(w.o.paths.runtime_dir).is_open
            seen.append((waiting.index(w.o.scheduler.get(transition.id)), state.value, is_open))

        transition._write_state = write_and_look
        return transition

    begin = w.o.journal.begin
    w.o.journal.begin = lambda *args, **header: look(begin(*args, **header))
    await finish(w, waiting)
    assert [(n, state) for n, state, is_open in seen if is_open] == [(0, "completed")]
    assert gate.check(w.o.paths.runtime_dir).is_open
    w.assert_as_before()


async def test_job_that_comes_while_another_one_is_running_is_in_time(world):
    w = await world()
    first = w.submit()
    await w.reach(first, "executing")
    second = w.submit()
    await w.reach(second, "executing")
    third = w.submit()
    assert [result(job) for job in await finish(w, [first, second, third])] == [WELL] * 3
    assert times_away(w) == 1
    fourth = await w.run()
    assert result(fourth) == WELL
    assert times_away(w) == 2
    w.assert_as_before()


async def test_backends_can_be_different(world):
    backends = [{"name": name, "kind": "mock-image"} for name in ("one", "other")]
    w = await world(backends=backends)
    waiting = [w.submit(backend=name) for name in ("one", "other", "one")]
    assert [result(job) for job in await finish(w, waiting)] == [WELL] * 3
    assert times_away(w) == 1
    w.assert_as_before()


async def test_message_that_waits_at_the_gate_comes_next(jobs):
    w, (first, second, third) = await jobs(3)
    await w.reach(second, "executing")
    message = FileLock(gate.waiting_file(w.o.paths.runtime_dir))
    assert message.try_acquire()
    await w.reach(first, "restoring_services")
    assert w.steps(second)[-1] == "completed", "nobody is interrupted"
    assert gate.check(w.o.paths.runtime_dir).is_open
    message.release()
    assert [result(job) for job in await finish(w, [first, second, third])] == [WELL] * 3
    assert w.llm.calls == [*ONE_GO, "unload", "load"]
    w.assert_as_before()


async def test_llm_is_not_away_for_longer_than_it_may(jobs):
    """Jobs of 50 s: a second one begins, but not a third one."""
    w, waiting = await jobs(5, mock={"job_delay_s": 50}, timeouts={"llm_away_s": 60})
    assert [result(job) for job in await finish(w, waiting)] == [WELL] * 5
    assert w.llm.calls == [*ONE_GO, *ONE_GO, "unload", "load"]
    w.assert_as_before()


async def test_llm_can_be_wanted_back_after_every_job(jobs):
    w, waiting = await jobs(3, timeouts={"llm_away_s": 0})
    assert [result(job) for job in await finish(w, waiting)] == [WELL] * 3
    assert w.llm.calls == ["unload", "load"] * 3
    w.assert_as_before()


# -- trouble ends it, and nothing gets lost -------------------------------------------------


def misbehave(w, number, how):
    """The ``number``-th job of the backend does, and all the others are well-behaved."""
    backend, count = w.backend(), 0
    step = "stop" if how == "warns" else "execute"
    original = getattr(backend, step)

    async def once(*args):
        nonlocal count
        count += 1
        if count != number:
            return await original(*args)
        if how == "fails":
            raise OrchestratorError(ErrorCode.BACKEND_FAILED, "no")
        if how == "is cancelled":
            args[0].cancel.cancel("enough")
            await asyncio.sleep(1000)
        await original(*args)
        raise RuntimeError("stopped, but not cleanly")

    setattr(backend, step, once)


@pytest.mark.parametrize("how", ["fails", "is cancelled", "warns"])
@pytest.mark.parametrize("number", [1, 2])
async def test_llm_comes_back_at_once_after_any_trouble(jobs, number, how):
    """The next job may have the same trouble, and the LLM has been away for long enough."""
    w, waiting = await jobs(3)
    misbehave(w, number, how)
    others = await finish(w, waiting)
    troubled = others.pop(number - 1)
    state = {"fails": JobState.FAILED, "is cancelled": JobState.CANCELLED, "warns": JobState.SUCCEEDED}[how]
    assert (troubled.state, troubled.llm) == (state, LlmState.RESTORED)
    assert bool(troubled.warnings) == (how == "warns")
    assert [result(job) for job in others] == [WELL] * 2
    if number == 1:
        assert w.llm.calls == ["unload", "load", *ONE_GO]
    else:
        assert w.llm.calls == [*ONE_GO, "unload", "load"]
    w.assert_as_before()


@pytest.mark.parametrize("how", ["fails", "is cancelled", "warns"])
async def test_job_that_did_not_go_well_does_not_say_that_the_llm_has_time(jobs, how):
    w, (first, second, third) = await jobs(3, llm={"load_delay_s": 10})
    misbehave(w, 2, how)
    await w.reach(first, "restoring_services")
    await asyncio.sleep(5)
    said = second.public()
    state = {"fails": "failed", "is cancelled": "cancelled", "warns": "succeeded"}[how]
    assert (said["state"], said["message"]) == ("running", f"{state}; the LLM is being loaded again")
    second = await w.finish(second)
    assert (second.state.value, second.llm) == (state, LlmState.RESTORED)
    assert [result(job) for job in await finish(w, [first, third])] == [WELL] * 2
    w.assert_as_before()


async def test_llm_that_one_job_could_not_put_back_but_the_first_one_could(jobs):
    """A message has loaded it in between, so the second job has unloaded it as well."""
    w, (first, second, third) = await jobs(3, retries={"llm_load_attempts": 1})
    w.when("releasing_services", lambda: w.llm.load_for_a_chat(5), second)
    w.when("restoring_services", lambda: setattr(w.llm, "failing_loads", 1), second)
    second = await w.finish(second)
    assert w.o.journal.load(second.id).released_services == ["llm"]
    assert "not restored" in str(w.o.transition(second.id)), "that was its own attempt"
    assert w.o.recovery.describe()["state"] == "ok", "and nobody has to look after it any more"
    assert [result(job) for job in await finish(w, [second, first, third])] == [WELL] * 3
    w.assert_as_before()


async def test_job_that_is_refused_says_so_at_once_and_ends_it(jobs):
    w, (first, second, third) = await jobs(3)
    await w.reach(first, "backend_stopped")
    plan = w.o.conductor.plan

    async def refuse(needs):
        w.o.conductor.plan = plan
        raise OrchestratorError(ErrorCode.INSUFFICIENT_RAM, "no")

    w.o.conductor.plan = refuse
    second = await w.finish(second)
    assert (second.state, second.llm) == (JobState.FAILED, LlmState.UNTOUCHED)
    assert not w.llm.loaded
    assert [result(job) for job in await finish(w, [first, third])] == [WELL] * 2
    assert w.llm.calls == ["unload", "load", "unload", "load"]
    w.assert_as_before()


async def test_input_files_are_looked_at_again_when_it_is_the_turn_of_the_job(jobs):
    w, (first, second, third) = await jobs(3)
    opening, count = w.o.artifacts.open_staging, 0

    def open_staging(job_id):
        nonlocal count
        count += 1
        if count == 2:
            raise OSError(28, "No space left on device")
        return opening(job_id)

    w.o.artifacts.open_staging = open_staging
    first, second, third = await finish(w, [first, second, third])
    assert (second.state, second.llm) == (JobState.FAILED, LlmState.UNTOUCHED)
    assert [result(first), result(third)] == [WELL] * 2
    w.assert_as_before()


async def test_nobody_is_let_in_who_would_have_to_wait_for_the_backend(world):
    """It could be a long wait, and the LLM would be away for nothing."""
    backends = [{"name": name, "kind": "mock-image"} for name in ("one", "other")]
    w = await world(backends=backends)
    first, second = w.submit(backend="one"), w.submit(backend="other")
    turn = w.backend("other").turn.taken(timeout_s=1, on_timeout=RuntimeError)
    await turn.__aenter__()
    assert result(await w.finish(first)) == WELL
    assert w.llm.loaded
    assert second.state is JobState.QUEUED
    await turn.__aexit__(None, None, None)
    assert result(await w.finish(second)) == WELL
    assert w.llm.calls == ["unload", "load"] * 2
    w.assert_as_before()


async def test_whoever_wants_to_restore_an_llm_is_not_let_in_either(jobs):
    """It would open the gate and load the LLM in the middle of it."""
    w, (first, second) = await jobs(2)
    w.o.scheduler.cancel(second.id)
    events = []

    async def restore():
        async with w.o.resources.exclusive_gpu("somebody", timeout_s=1000, to_restore=True):
            events.append(("restoring", w.llm.loaded))

    restoring = asyncio.create_task(restore())
    await asyncio.sleep(0)
    third = w.submit()
    await restoring
    assert events == [("restoring", True)]
    assert [result(job) for job in await finish(w, [first, third])] == [WELL] * 2
    assert w.llm.calls == ["unload", "load"] * 2
    w.assert_as_before()


async def test_llm_that_a_message_has_loaded_is_not_unloaded_again_at_once(jobs):
    """Without a gate nothing can prevent that."""
    w, (first, second, third) = await jobs(3)
    w.when("completed", w.llm.load_now, second)
    assert [result(job) for job in await finish(w, [first, second, third])] == [WELL] * 3
    assert w.llm.calls == ["unload", "unload", "unload", "load"], "the first job had nothing left to load"
    assert "service was already loaded" in str(w.o.transition(first.id))
    w.assert_as_before()


async def test_only_the_job_that_has_to_share_the_gpu_with_the_llm_gets_a_warning(world):
    backends = [{"name": "large", "kind": "mock-image"}]
    backends += [{"name": "small", "kind": "mock-image", "options": {"vram_mib": 400, "job_delay_s": 20}}]
    w = await world(backends=backends)
    first, second = w.submit(backend="large"), w.submit(backend="small")
    w.when("executing", w.llm.load_now, second)
    assert result(await w.finish(first)) == WELL
    second = await w.finish(second)
    assert "loaded its model" in second.warnings[0]
    w.assert_as_before()


async def test_llm_that_is_loading_for_a_message_when_the_next_job_begins(jobs):
    """The next job waits for the answer to the message, and unloads the LLM once more. That is
    its own business then, and it brings the LLM back by itself."""
    w, (first, second, third) = await jobs(3)
    w.when("releasing_services", lambda: w.llm.load_for_a_chat(5), second)
    assert [result(job) for job in await finish(w, [first, second, third])] == [WELL] * 3
    assert w.o.journal.load(second.id).released_services == ["llm"]
    assert w.o.journal.load(second.id).llm == "restored"
    assert [w.o.journal.load(job.id).is_away_for for job in (second, third)] == [first.id, None]
    w.assert_as_before()


@pytest.mark.parametrize("reachable", [True, False])
async def test_llm_server_that_does_not_answer_any_more_is_looked_after_at_once(jobs, reachable):
    w, (first, second) = await jobs(2, retries={"llm_load_attempts": 1, "recovery_delays_s": [10]})
    inspect = w.llm.inspect

    async def gone():
        w.llm.reachable = False
        w.llm.inspect = inspect
        asyncio.get_running_loop().call_later(5, setattr, w.llm, "reachable", True)
        return await inspect()

    if not reachable:
        w.when("backend_stopped", lambda: setattr(w.llm, "inspect", gone), first)
    first, second = await finish(w, [first, second])
    if reachable:
        assert [result(first), result(second)] == [WELL] * 2
        return
    assert (first.state, first.llm) == (JobState.SUCCEEDED, LlmState.RESTORE_FAILED)
    assert second.error["code"] == ErrorCode.RECOVERY_PENDING
    await asyncio.sleep(20)
    w.assert_as_before()


async def test_everybody_hears_that_the_llm_did_not_come_back(jobs):
    w, waiting = await jobs(3, retries={"llm_load_attempts": 2, "recovery_delays_s": [10]})
    w.llm.failing_loads = 2
    for job in await finish(w, waiting):
        assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORE_FAILED)
        assert "could not be loaded again" in job.warnings[0]
    await asyncio.sleep(20)
    w.assert_as_before()


async def test_nobody_waits_forever_for_the_return_of_the_llm(jobs):
    w, (first, second) = await jobs(2, timeouts={"resource_wait_s": 60}, llm={"load_delay_s": 170})
    second = await w.finish(second)
    assert (second.state, second.llm) == (JobState.SUCCEEDED, LlmState.UNLOADED)
    assert "still away" in second.warnings[0]
    assert result(await w.finish(first)) == WELL
    w.assert_as_before()


# -- cancelling and shutting down -----------------------------------------------------------


async def test_owner_of_a_finished_job_can_ask_for_the_llm(jobs):
    """The result is there and stays, the others are not disturbed, but nobody else begins."""
    w, (first, second, third) = await jobs(3)
    await w.reach(second, "executing")
    w.o.scheduler.cancel(first.id)
    assert [result(job) for job in await finish(w, [first, second, third])] == [WELL] * 3
    assert w.llm.calls == [*ONE_GO, "unload", "load"]
    w.assert_as_before()


async def test_job_that_is_done_cannot_be_cancelled_any_more(jobs):
    w, (first, second, third) = await jobs(3)
    await w.reach(third, "executing")
    w.o.scheduler.cancel(second.id)
    assert [result(job) for job in await finish(w, [first, second, third])] == [WELL] * 3
    assert times_away(w) == 1
    w.assert_as_before()


async def test_job_that_is_cancelled_while_it_waits_leaves_the_others_alone(jobs):
    w, (first, second, third) = await jobs(3)
    await w.reach(first, "executing")
    w.o.scheduler.cancel(second.id)
    second = await w.finish(second)
    assert (second.state, second.llm) == (JobState.CANCELLED, LlmState.UNTOUCHED)
    assert first.state is JobState.RUNNING, "that was reported at once"
    assert [result(job) for job in await finish(w, [first, third])] == [WELL] * 2
    assert w.llm.calls == ONE_GO
    w.assert_as_before()


@pytest.mark.parametrize("state", ["releasing_services", "executing", "backend_stopped", "completed"])
async def test_shutdown_in_the_middle_of_it(jobs, state):
    w, waiting = await jobs(4)
    await w.reach(waiting[1], state)
    assert await w.o.close()
    assert result(waiting[0]) == WELL
    done = state in ("backend_stopped", "completed")
    assert (waiting[1].state, waiting[1].llm) == (
        JobState.SUCCEEDED if done else JobState.CANCELLED,
        LlmState.RESTORED,
    )
    for job in waiting[2:]:
        assert (job.state, job.llm) == (JobState.CANCELLED, LlmState.UNTOUCHED)
    assert times_away(w) == 1
    w.assert_as_before()


async def test_tasks_that_are_cancelled_still_end_one_after_the_other(jobs):
    """What Python does with them when the time for the shutdown is over."""
    w, waiting = await jobs(3, mock={"job_delay_s": 100})
    await w.reach(waiting[1], "executing")
    w.o.scheduler._closing = True
    tasks = [active.task for active in w.o.scheduler._active.values()]
    for task in tasks:
        task.cancel()
    await asyncio.wait(tasks)
    assert all(task.cancelled() for task in tasks)
    assert w.backend().calls == ["start", "execute", "stop"] * 2
    assert w.llm.calls == ONE_GO
    w.assert_as_before()


async def test_jobs_that_only_wait_for_the_llm_take_nobodys_place_in_the_queue(jobs):
    w, waiting = await jobs(3, limits={"max_queued_jobs": 3})
    await w.reach(waiting[2], "executing")
    waiting += [w.submit(), w.submit()]
    with pytest.raises(OrchestratorError, match="3 jobs are already waiting or running") as refused:
        w.submit()
    assert refused.value.code is ErrorCode.QUEUE_FULL
    assert [result(job) for job in await finish(w, waiting)] == [WELL] * 5
    assert times_away(w) == 1
    w.assert_as_before()


async def test_status_names_the_job_that_uses_the_gpu(jobs):
    w, (first, second) = await jobs(2)
    await w.reach(second, "executing")
    lease = (await w.o.inspect_resources())["gpu"]["lease"]
    assert lease == {"job_id": second.id, "phase": gate.EXCLUSIVE}
    await w.reach(first, "restoring_services")
    assert w.o.resources.lease.job_id == first.id
    await finish(w, [first, second])
    w.assert_as_before()
