"""``async def`` tests run in virtual time, or on a normal loop if marked ``realtime``."""

import asyncio
import inspect
import tempfile
from pathlib import Path

import pytest

from fakes import pytorch as stand_in
from fakes.nvml import FakeNvml
from local_ai_orchestrator.wire import plain
from support.clock import VirtualClockLoop
from support.daemon import Daemon
from support.world import Worlds


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    if not inspect.iscoroutinefunction(pyfuncitem.obj):
        return None
    arguments = {name: pyfuncitem.funcargs[name] for name in pyfuncitem._fixtureinfo.argnames}
    loop_factory = None if pyfuncitem.get_closest_marker("realtime") else VirtualClockLoop
    with asyncio.Runner(loop_factory=loop_factory) as runner:
        try:
            runner.run(pyfuncitem.obj(**arguments))
        finally:
            if "world" in pyfuncitem.funcargs:  # also if only a fixture has asked for it
                runner.run(pyfuncitem.funcargs["world"].close())
    return True


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport():
    """Some tests use names that are not UTF-8, and one of these in the log of a test ends the
    whole run with pytest-xdist."""
    report = yield
    report.sections = plain(report.sections)
    return report


@pytest.fixture(autouse=True)
def _nothing_personal(tmp_path):
    """No test can reach the real configuration, state, sockets or graphics driver, even by mistake."""
    with pytest.MonkeyPatch.context() as environment:  # its own, so that no test can undo this
        environment.setenv("HOME", str(tmp_path / "home"))
        for variable in ("XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_RUNTIME_DIR"):
            environment.setenv(variable, str(tmp_path / variable.lower()))
        nowhere = ("/nowhere/libnvidia-ml.so.1",)  # there may be a real card
        environment.setattr("local_ai_orchestrator.resources.probe._NVML", nowhere)
        yield


@pytest.fixture
def world(tmp_path):
    """Start an orchestrator with mocks: ``w = await world(mock={"fault": "crash"})``."""
    return Worlds(tmp_path)


@pytest.fixture
def socket_path():
    """Short enough for a socket address, wherever the tests run."""
    with tempfile.TemporaryDirectory(prefix="ao-", dir="/tmp") as directory:
        yield Path(directory) / "s"


@pytest.fixture
def daemon(tmp_path):
    """Not started yet: ``await daemon.start()``."""
    d = Daemon(tmp_path)
    yield d
    d.clean_up()


@pytest.fixture
def slow_disk(monkeypatch):
    """``slow_disk("ArtifactStore.check")`` makes that take 65 s. Nobody can stop a thread, so it is
    done nevertheless, after everybody has given up on it."""
    in_a_thread = asyncio.to_thread

    def start(step):
        async def to_thread(work):
            if f"{step} of" not in repr(work):
                return await in_a_thread(work)
            asyncio.get_running_loop().call_later(65, work)
            return await asyncio.Event().wait()

        monkeypatch.setattr("asyncio.to_thread", to_thread)

    return start


@pytest.fixture
def nvidia(monkeypatch):
    """``driver = nvidia(Card(), ...)`` is what the probe finds in place of the library of the driver."""

    def load(*cards, **settings):
        driver = FakeNvml(*cards, **settings)
        monkeypatch.setattr("local_ai_orchestrator.resources.probe._nvml_library", lambda: driver)
        return driver

    return load


@pytest.fixture
def pytorch(tmp_path):
    """``torch = pytorch(free=...)`` is a Python that has a stand-in for PyTorch. ``torch.probe()`` asks
    it, and ``torch.say(free=...)`` changes what it answers."""
    installed = []

    def install(root=tmp_path / "pytorch", **says):
        installed.append(stand_in.install(root, **says))
        return installed[-1]

    yield install
    for torch in installed:
        torch.close()
