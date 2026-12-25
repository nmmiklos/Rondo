"""A complete orchestrator with simulated hardware, and shortcuts to look inside."""

import asyncio
import contextlib
from pathlib import Path

from local_ai_orchestrator import config as configuration
from local_ai_orchestrator import gate
from local_ai_orchestrator.backends.base import BackendContext
from local_ai_orchestrator.backends.registry import create
from local_ai_orchestrator.config import BackendConfig
from local_ai_orchestrator.locks import is_locked
from local_ai_orchestrator.orchestrator import Orchestrator
from local_ai_orchestrator.resources.probe import MockGpu, MockHostMemory
from local_ai_orchestrator.services.mock import MockLlmService

IMAGE = {"prompt": "a red fox", "width": 256, "height": 256, "seed": 7}


class World:
    def __init__(
        self,
        root: Path,
        *,
        mock=None,
        backends=None,
        llm=None,
        services=None,
        gpu=None,
        memory=None,
        **config,
    ):
        directories = {name: str(root / name) for name in ("state_dir", "runtime_dir", "artifact_dir")}
        config.setdefault("paths", {}).update(directories)
        self.config = configuration.parse(config)
        self.gpu = gpu or MockGpu()
        self.llm = llm if isinstance(llm, MockLlmService) else MockLlmService("llm", self.gpu, **(llm or {}))
        self.memory = memory or MockHostMemory()
        context = BackendContext(gpu=self.gpu, log_dir=root)
        wanted = backends or [
            {"name": "image", "kind": "mock-image", "options": mock or {}},
            {"name": "speech", "kind": "mock-speech"},
        ]
        self.o = Orchestrator(
            self.config,
            gpu=self.gpu,
            memory=self.memory,
            services=[self.llm] if services is None else services,
            backends=[create(BackendConfig.model_validate(b), context) for b in wanted],
        )
        self.used_at_start = self.gpu.snapshot().used_mib
        self.hooks = {}
        self._call_hooks_from_the_journal()

    def _call_hooks_from_the_journal(self):
        begin = self.o.journal.begin

        def begin_with_hooks(transition_id, **header):
            transition = begin(transition_id, **header)
            write = transition._write_state

            def write_and_call(state, data):
                write(state, data)
                job_id, _ = self.hooks.get(state.value, ("nobody", None))
                if job_id in (None, transition_id):
                    self.hooks.pop(state.value)[1]()

            transition._write_state = write_and_call
            return transition

        self.o.journal.begin = begin_with_hooks

    def when(self, state, action, job=None):
        """Call ``action`` at the very moment ``job``, or else the next one, journals ``state``.
        Watching from outside is not enough: mocks can take several steps before anyone else runs."""
        self.hooks[state] = (job and job.id, action)

    def backend(self, name="image"):
        return self.o.registry.get(name)

    def submit(self, capability="image.generate", params=None, backend=None):
        return self.o.scheduler.submit(capability, IMAGE if params is None else params, backend)

    async def run(self, *args, **kwargs):
        return await self.finish(self.submit(*args, **kwargs))

    async def finish(self, job):
        return await self.o.scheduler.wait(job.id, timeout_s=100_000)

    async def reach(self, job, state):
        """Let time pass until ``job`` journals ``state``."""
        reached = asyncio.Event()
        self.when(state, reached.set, job)
        await reached.wait()

    def let_stop_take(self, seconds, then=lambda: None):
        """``stop`` of the image backend ignores for this long that its time is over."""
        backend, now = self.backend(), asyncio.get_running_loop().time
        stop = backend.stop

        async def stubborn_stop():
            await stop()
            ends_at = now() + seconds
            while now() < ends_at:
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.sleep(ends_at - now())
            then()

        backend.stop = stubborn_stop

    def steps(self, job):
        """The journalled states of a job, without the notes."""
        return [e["state"] for e in self.o.transition(job.id)["entries"] if "state" in e]

    def assert_as_before(self, *, damaged_journal=False):
        """What has to be true after every job, however it ended."""
        damage = [transition.damage for transition in self.o.journal if transition.damage]
        assert bool(damage) == damaged_journal, damage  # this includes the order of the steps
        assert self.llm.loaded
        assert self.gpu.snapshot().used_mib == self.used_at_start
        assert self.o.journal.unfinished() == []
        assert self.o.resources.lease is None
        assert not is_locked(gate.lock_file(self.o.paths.runtime_dir, self.gpu.gpu_id))
        assert list(self.o.paths.staging_dir.iterdir()) == []
        assert self.o.recovery.describe() == {"state": "ok", "pending": []}


class Worlds:
    """Starts them on demand and shuts them all down when the test is over."""

    def __init__(self, root: Path):
        self._root = root
        self._open = []

    async def __call__(self, *, start=True, **settings):
        w = World(self._root, **settings)
        self._open.append(w)
        if start:
            await w.o.start()
        return w

    async def close(self):
        for w in self._open:
            assert await w.o.close() == (w.o.recovery.describe()["pending"] == [])
