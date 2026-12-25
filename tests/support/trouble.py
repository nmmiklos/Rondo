"""Random trouble in virtual time, and always the same question: is the LLM back in the end?

Every seed is a story of its own, with jobs, alone and several at once, cancellations, chat messages
that find the gate open or wait there, backends that fail, an LLM server that has bad days, a full
disk, SIGKILL and restarts. The last life of the orchestrator is a quiet one: it only has to tidy up.
The same seed tells the same story again.

    python tests/support/trouble.py FIRST_SEED COUNT [-v]

It is a program of its own because of the killed orchestrators. Nothing of them may run any
more, not even what Python does when it throws away a coroutine.
"""

import asyncio
import gc
import logging
import os
import random
import shutil
import signal
import sqlite3
import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from local_ai_orchestrator import gate
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.journal import Transition
from local_ai_orchestrator.locks import FileLock
from local_ai_orchestrator.models import JobState, LlmState
from local_ai_orchestrator.resources import manager
from local_ai_orchestrator.resources.probe import MockGpu, MockOutOfMemory
from local_ai_orchestrator.services.base import OutcomeUnknown, UnloadResult
from local_ai_orchestrator.services.mock import MockLlmService
from local_ai_orchestrator.store import JobStore
from support.clock import VirtualClockLoop
from support.world import World

FAULTS = ["start_fails", "start_fails_once", "never_ready", "out_of_memory", "crash", "hang"]
FAULTS += ["ignores_cancel", "invalid_artifact", "stop_fails"] + ["none"] * 6
EVENTS = [
    "image",
    "images",
    "images",
    "speech",
    "cancel",
    "retry",
    "chat",
    "chat",
    "restart",
    "disk",
    "nothing",
]
LONGEST_UNLOAD_S = 47
PATIENCE_AT_THE_GATE_S = 100
SPEECH = ("speech.synthesize", {"text": "x"})
GRAVEYARD = []


class Server(MockLlmService):
    """It lives on when the orchestrator dies, and misbehaves only in ways the real one can."""

    def __init__(self, story, gpu):
        self._story = story
        self._ends_at = self._is_there_at = self._sign = None
        self.had_no_room = False
        super().__init__("llm", gpu)
        self.simulated, self.silent = False, True

    def new_life(self):
        """Timers die with their event loop, but not what they were for."""
        if self._ends_at is not None:
            self._end_engine_in(max(0.0, self._ends_at - self._story.now()))
        if self._is_there_at is not None:
            self.load_for_a_chat(max(0.0, self._is_there_at - self._story.now()))
        if self.waits_at_the_gate:
            self._goes_on()

    @property
    def waits_at_the_gate(self):
        return self._sign is not None

    async def ask_the_gate(self, runtime_dir):
        """A message that needs the model. Meanwhile the server is busy with it."""
        self._sign = sign = FileLock(gate.waiting_file(runtime_dir))
        sign.try_acquire()
        gives_up_at = self._story.now() + PATIENCE_AT_THE_GATE_S
        while not gate.check(runtime_dir).is_open:
            if self._story.now() > gives_up_at:
                self._sign = None
                sign.release()
                self._story.say("the message has waited for too long")
                return
            await asyncio.sleep(0.25)
        self._goes_on()

    def _goes_on(self):
        self._sign.release()
        self._sign = None
        self._story.say("the gate lets the message through")
        self.gets_a_message(is_new=False)

    @property
    def is_loading(self):
        return self._is_there_at is not None

    def gets_a_message(self, *, is_new):
        """One that has just been started loads its model for the first message, and not before."""
        if is_new and self._ends_at is None and not self.is_loading:
            self.unload_now()
        if not self.loaded and not self.is_loading:
            self.load_for_a_chat(self._story.random.choice([0, 1, 20]) * self._story.random.random())

    def load_for_a_chat(self, seconds):
        self._is_there_at = self._story.now() + seconds
        super().load_for_a_chat(seconds)

    def load_now(self):
        """What only this program does wrong: to begin a job while a message has the model loaded."""
        for_a_chat, self._is_there_at = self.is_loading, None
        try:
            super().load_now()
        except MockOutOfMemory:
            if not for_a_chat:
                raise
            self.had_no_room = True
            self._story.say("there is no room for the LLM that a message needs")

    def _end_engine_in(self, seconds):
        self._ends_at = self._story.now() + seconds
        asyncio.get_running_loop().call_later(seconds, self._engine_ends)

    def _engine_ends(self):
        self._ends_at = None
        self.unload_now()
        self._story.say("an unload that nobody got an answer to has happened")

    async def inspect(self):
        self.reachable = not self._story.bad_luck(0.05)
        try:
            return await super().inspect()
        finally:
            self.reachable = True

    async def unload(self):
        story = self._story
        if self._ends_at is not None or self.is_loading or self.waits_at_the_gate or story.bad_luck(0.2):
            return UnloadResult.BUSY
        if story.bad_luck(0.1):
            raise OrchestratorError(ErrorCode.SERVICE_ERROR, "refused")
        if story.bad_luck(0.2):
            if self.loaded and story.random.random() < 0.7:
                self._end_engine_in(story.random.uniform(0, LONGEST_UNLOAD_S))
            raise OutcomeUnknown(ErrorCode.SERVICE_UNREACHABLE, "no answer")
        if story.bad_luck(0.2):
            await asyncio.sleep(story.random.uniform(0, LONGEST_UNLOAD_S))
        return await super().unload()

    async def load(self):
        story = self._story
        while self.waits_at_the_gate:
            await asyncio.sleep(0.25)
        if self.is_loading:
            await self._loading_for_a_chat.wait()
        if self.loaded:
            return  # the real one says so, too, while its engine is still ending
        if story.bad_luck(0.3):
            raise OrchestratorError(ErrorCode.SERVICE_ERROR, "out of memory", retryable=True)
        if story.bad_luck(0.3):
            await asyncio.sleep(story.random.uniform(0, 60))
        await super().load()


class Story:
    def __init__(self, seed, root):
        self.random = random.Random(seed)  # noqa: S311 - it has to be repeatable
        self.lines = []
        self.disk_is_full = self.is_quiet = False
        self._root = root
        self._earlier = 0.0
        self.gpu = MockGpu()
        self.gpu.simulated = False
        self.server = Server(self, self.gpu)

    def now(self):
        return self._earlier + asyncio.get_running_loop().time()

    def say(self, *words):
        self.lines.append(" ".join((f"{self.now():8.1f}", *map(str, words))))

    def bad_luck(self, chance):
        return not self.is_quiet and self.random.random() < chance

    def tell(self):
        """Returns what is wrong in the end."""
        for _ in range(self.random.choice([1, 2, 2, 3])):
            with_kill = self.random.random() < 0.8
            self._run_in_a_new_loop(self._life(with_kill))
        self.is_quiet, self.disk_is_full = True, False
        return self._run_in_a_new_loop(self._last_life())

    def _run_in_a_new_loop(self, life):
        loop = VirtualClockLoop()
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(life)
        GRAVEYARD.append((loop, asyncio.all_tasks(loop)))
        self._earlier += loop.time()
        return result

    def _world(self, fault):
        choose = self.random.choice
        delays = {"start_delay_s": choose([0, 0.2, 30]), "job_delay_s": choose([0, 1, 100])}
        self.server.new_life()
        self.say(f"a new orchestrator, its backend: {fault}, {delays}, LLM loaded: {self.server.loaded}")
        return World(
            self._root,
            gpu=self.gpu,
            llm=self.server,
            mock={"fault": fault, "vram_mib": choose([12_000, 12_000, 400]), **delays},
            retries={"llm_load_attempts": choose([1, 2, 3]), "recovery_delays_s": [10, 60, 300, 600]},
            timeouts={"job_s": 200, "llm_idle_wait_s": choose([1, 60]), "llm_away_s": choose([0, 60, 300])},
        )

    async def _life(self, with_kill):
        w = self._world(self.random.choice(FAULTS))
        starting = asyncio.create_task(w.o.start())
        jobs = []
        ends_at = self.now() + self.random.uniform(0, 400)
        while self.now() < ends_at:
            try:
                self._something_happens(w, jobs)
            except OrchestratorError as exc:
                self.say("refused:", exc.code.value)
            await asyncio.sleep(self.random.choice([0, 0.1, 1, 10, 50]) * self.random.random())
        if with_kill:
            self.say("SIGKILL")
            if (lease := w.o.resources.lease) is not None:
                lease._lock.release()  # by the kernel
            self.gpu.release("image")
        else:
            self.say("SIGTERM")
            starting.cancel()
            await w.o.close()
            await asyncio.sleep(1)
        GRAVEYARD.append(w)

    def _something_happens(self, w, jobs):
        what = self.random.choice(EVENTS)
        self.say(what)
        if what == "image":
            jobs.append(w.submit())
        elif what == "images":
            for _ in range(self.random.choice([2, 3, 4])):
                jobs.append(w.submit())
        elif what == "speech":
            w.submit(*SPEECH)
        elif what == "cancel" and jobs:
            w.o.scheduler.cancel(self.random.choice(jobs).id)
        elif what == "retry":
            w.o.recover(dismiss=False)
        elif what in ("chat", "restart") and gate.check(w.o.paths.runtime_dir).is_open:
            self.server.gets_a_message(is_new=what == "restart")
        elif what == "chat" and not (self.server.loaded or self.server.waits_at_the_gate):
            self.say("it waits at the gate")
            GRAVEYARD.append(asyncio.create_task(self.server.ask_the_gate(w.o.paths.runtime_dir)))
        elif what == "disk":
            self.disk_is_full = not self.disk_is_full and self.random.random() < 0.5

    async def _last_life(self):
        w = self._world("none")
        await w.o.start()
        await asyncio.sleep(5000)
        history = w.o.scheduler.recent(1000)
        checks = {
            "a message found no room for the LLM": self.server.had_no_room,
            "the LLM is away": not self.server.loaded,
            "the recovery is not finished": w.o.recovery.describe()["state"] != "ok",
            "the journal has an open end": w.o.journal.unfinished() != [],
            "the gate is shut": not gate.check(w.o.paths.runtime_dir).is_open,
            "a job has not ended": any(not job.state.is_final for job in history),
            "a job says that the LLM is away": any(map(says_that_it_is_away, history)),
            "a job contradicts itself": any(map(contradicts_itself, history)),
            "output was left behind": any(w.o.paths.staging_dir.iterdir()),
            "the next job fails": (await w.run()).state is not JobState.SUCCEEDED,
            "the LLM is away after the next job": not self.server.loaded,
        }
        await w.o.close()
        return [problem for problem, is_there in checks.items() if is_there]


def says_that_it_is_away(job):
    """For good, and without the warning that it did not want to wait any longer."""
    return job.llm is LlmState.UNLOADED and "still away" not in str(job.warnings)


def contradicts_itself(job):
    return "could not be loaded again" in str(job.warnings) and job.llm is not LlmState.RESTORE_FAILED


def fill_the_disk_when_told():
    """Then nothing can be written, or only half of it, or all of it but without a guarantee."""
    append, write_state, update = Transition._append, manager.write_json_atomic, JobStore.update
    insert = JobStore.insert

    def limited_append(transition, entry):
        if not story.disk_is_full:
            return append(transition, entry)
        how_much = story.random.choice(["nothing", "half", "all"])
        if how_much == "half":
            transition._torn = True
            with transition.path.open("ab") as file:
                file.write(b'{"at": 1, "sta')
        elif how_much == "all":
            append(transition, entry)
            transition.entries.pop()
        raise OSError(28, "No space left on device")

    def limited(function, error):
        def call(*args):
            if story.disk_is_full:
                raise error
            return function(*args)

        return call

    no_space = OSError(28, "No space left on device")
    database_full = sqlite3.OperationalError("database or disk is full")
    Transition._append = limited_append
    manager.write_json_atomic = limited(write_state, no_space)
    JobStore.update, JobStore.insert = limited(update, database_full), limited(insert, database_full)


def give_up(directory):
    """At once, and not with an exception: the stories are about catching those."""
    shutil.rmtree(directory, ignore_errors=True)
    os._exit(128 + signal.SIGTERM)


if __name__ == "__main__":
    first, count = int(sys.argv[1]), int(sys.argv[2])
    gc.disable()
    logging.disable(logging.CRITICAL)
    fill_the_disk_when_told()
    bad = 0
    with tempfile.TemporaryDirectory(prefix="ao-trouble-", ignore_cleanup_errors=True) as directory:
        signal.signal(signal.SIGTERM, lambda *_: give_up(directory))
        for seed in range(first, first + count):
            root = Path(directory, str(seed))
            root.mkdir()
            story = Story(seed, root)
            try:
                problems = story.tell()
            except Exception:
                problems = [traceback.format_exc()]
            bad += bool(problems)
            if problems or "-v" in sys.argv:
                print(f"\nSeed {seed}: {', '.join(problems) or 'all is well'}", *story.lines[-60:], sep="\n")
            shutil.rmtree(root, ignore_errors=True)  # at once, because /tmp may be in memory
    print(f"{count} stories, {bad} with a bad end")
    sys.stdout.flush()
    os._exit(bool(bad))
