"""From the configuration to what is really used: the switches, the limits, the files, the services."""

import asyncio
import threading

import pytest

from fakes.nvml import MIB, PCI, Card
from fakes.pytorch import gone
from fakes.strata import KEY, MODEL, FakeStrata
from fakes.sysfs import FakeSysfs
from local_ai_orchestrator import config as configuration
from local_ai_orchestrator import logs
from local_ai_orchestrator.api import Api
from local_ai_orchestrator.backends.base import Result
from local_ai_orchestrator.capabilities import Capability
from local_ai_orchestrator.cli import main
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.models import JobState, LlmState
from local_ai_orchestrator.orchestrator import Orchestrator
from local_ai_orchestrator.paths import default_data_dir
from local_ai_orchestrator.resources.probe import MockGpu, NvidiaGpuProbe
from local_ai_orchestrator.services.mock import MockLlmService
from support import one_job


@pytest.fixture
def parse(tmp_path):
    names = ("state_dir", "runtime_dir", "artifact_dir")
    paths = {name: str(tmp_path / name) for name in names}
    return lambda **settings: configuration.parse({"paths": paths, **settings})


# -- the two switches ------------------------------------------------------------------------


@pytest.mark.realtime
@pytest.mark.parametrize("allowed", [False, True])
async def test_live_mode_alone_does_not_allow_to_unload(tmp_path, allowed):
    sysfs = FakeSysfs(tmp_path / "fake")
    with FakeStrata(sysfs=sysfs) as server:
        (tmp_path / "api.key").write_text(KEY)
        file = tmp_path / "config.toml"
        file.write_text(f"""
mode = "live"
gpu.probe = "amd"
paths = {{ state_dir = "{tmp_path}/s", runtime_dir = "{tmp_path}/r", artifact_dir = "{tmp_path}/a" }}

[[services]]
name = "llm"
kind = "strata"
base_url = "{server.url}"
model = "{MODEL}"
api_key_file = "{tmp_path}/api.key"
allow_control = {str(allowed).lower()}

[[backends]]
name = "worker"
kind = "mock-worker"
""")
        o = one_job.build(file, sysfs.root)
        await o.start()
        job = o.scheduler.submit("image.generate", {"prompt": "x", "width": 256, "height": 256})
        job = await o.scheduler.wait(job.id, timeout_s=30)
        assert await o.close()
        assert server.loaded
        if allowed:
            assert (job.state, server.posts()) == (JobState.SUCCEEDED, ["/unload", "/load"])
        else:
            assert (job.error["code"], server.posts()) == (ErrorCode.SERVICE_CONTROL_DISABLED, [])
        assert KEY not in str(logs.redact(f"the server has repeated {KEY}")), "it is known to be secret"


async def test_dry_run_is_a_simulation_whatever_else_the_configuration_says(parse):
    real = {"name": "llm", "kind": "strata", "base_url": "http://127.0.0.1:9", "model": "m"}
    o = Orchestrator(parse(gpu={"probe": "amd"}, services=[real | {"allow_control": True}]))
    assert o.gpu.simulated
    assert [service.simulated for service in o.supervisor.services.values()] == [True]
    assert await o.close()


# -- which card ------------------------------------------------------------------------------


@pytest.mark.parametrize(("chosen", "expected"), [({}, "0000:41:00.0"), ({"pci_address": PCI}, PCI)])
async def test_nvidia_card_of_the_configuration(parse, nvidia, chosen, expected):
    nvidia(Card(PCI), Card("0000:41:00.0", total=24576 * MIB))
    o = Orchestrator(parse(mode="live", gpu={"probe": "nvidia", **chosen}, services=[], backends=[]))
    gpu = (await o.inspect_resources())["gpu"]
    assert (gpu["gpu_id"], gpu["driver"], gpu["simulated"]) == (f"nvidia-{expected}", "595.97", False)
    assert await o.close()


async def test_the_gate_knows_an_nvidia_card_by_the_same_name(world, nvidia):
    """It is another process that has never seen the card, and finds the lock by its name."""
    nvidia(Card())
    llm = MockLlmService("llm", MockGpu())  # somewhere else
    w = await world(gpu=NvidiaGpuProbe(), llm=llm, services=[], mode="live", mock={"vram_mib": 3000})
    gate = ["gate", "--runtime-dir", str(w.o.paths.runtime_dir)]

    def answers():
        return [main([*gate, *gpu]) for gpu in ([], ["--gpu", f"nvidia-{PCI}"], ["--gpu", "another"])]

    during = []
    w.when("executing", lambda: during.extend(answers()))
    job = await w.run()
    assert (job.state, during, answers()) == (JobState.SUCCEEDED, [1, 1, 0], [0, 0, 0])
    w.assert_as_before()


@pytest.mark.parametrize("named", [True, False])
async def test_card_that_pytorch_sees(parse, pytorch, named):
    """Without a name it is the Python of the ComfyUI that the installer has put in its place."""
    torch = (
        pytorch(free=1316 * MIB) if named else pytorch(default_data_dir() / "comfyui/venv", free=1316 * MIB)
    )
    chosen = {"python": str(torch.python)} if named else {}
    o = Orchestrator(parse(mode="live", gpu={"probe": "torch", **chosen}, services=[], backends=[]))
    gpu = (await o.inspect_resources())["gpu"]
    assert (gpu["gpu_id"], gpu["free_mib"], gpu["simulated"]) == ("torch-0", 1316, False)
    assert (gpu["name"], gpu["driver"]) == ("AMD Radeon RX 9070 XT", "PyTorch 2.15.0+rocm10.2.0")
    assert await o.close()
    assert gone(*torch.loaded), "it does not outlive the orchestrator"


@pytest.mark.realtime
async def test_card_that_hangs_at_the_end(parse, monkeypatch):
    """Nobody waits for it for ever, and signals are heard meanwhile."""
    monkeypatch.setattr("local_ai_orchestrator.orchestrator._GPU_END_S", 0.05)
    goes_on, ended = threading.Event(), []

    class Hanging(MockGpu):
        def close(self):
            ended.append(goes_on.wait(20))

    o = Orchestrator(parse(services=[], backends=[]), gpu=Hanging())
    await o.start()
    assert await o.close()
    assert ended == []
    goes_on.set()


async def test_without_pytorch_there_is_no_orchestrator(parse):
    """As with every other probe: it does not begin with a card that it cannot measure."""
    with pytest.raises(OrchestratorError, match="comfyui/venv/bin/python cannot be started") as error:
        Orchestrator(parse(mode="live", gpu={"probe": "torch"}, services=[], backends=[]))
    assert error.value.code is ErrorCode.GPU_PROBE_FAILED


async def test_the_gate_knows_the_card_of_pytorch_by_the_same_name(world, pytorch):
    llm = MockLlmService("llm", MockGpu())  # somewhere else
    w = await world(gpu=pytorch().probe(), llm=llm, services=[], mode="live", mock={"vram_mib": 3000})
    gate = ["gate", "--runtime-dir", str(w.o.paths.runtime_dir)]

    def answers():
        return [main([*gate, *gpu]) for gpu in ([], ["--gpu", "torch-0"], ["--gpu", "another"])]

    during = []
    w.when("executing", lambda: during.extend(answers()))
    job = await w.run()
    assert (job.state, during, answers()) == (JobState.SUCCEEDED, [1, 1, 0], [0, 0, 0])
    w.assert_as_before()


# -- limits of single backends ---------------------------------------------------------------


async def test_backends_can_have_time_limits_of_their_own(parse):
    slow = {"name": "slow", "kind": "mock-image", "start_timeout_s": 7, "job_timeout_s": 11}
    o = Orchestrator(parse(backends=[slow, {"name": "other", "kind": "mock-speech"}]))
    for capability, params, limits in (
        ("image.generate", {"prompt": "x"}, (7, 11)),
        ("speech.synthesize", {"text": "x"}, (180, 900)),
    ):
        plan = await o.plan_job(capability, params, None)
        assert (plan["backend_start_timeout_s"], plan["job_timeout_s"]) == limits
    assert await o.close()


# -- files to read ---------------------------------------------------------------------------


@pytest.fixture
def listener(world, tmp_path):
    """A backend that listens to files in one directory, and what it has heard."""

    async def start():
        (tmp_path / "in").mkdir()
        w = await world(paths={"input_dirs": [str(tmp_path / "in")]})
        backend, heard = w.backend("speech"), []
        backend.capabilities = frozenset({Capability.SPEECH_TRANSCRIBE})

        def listen(run):
            heard.append(run.params.input_audio.read_text())
            return Result(output={"text": "x"})

        backend._produce = listen
        return w, heard

    return start


async def test_input_files_are_checked_before_there_is_a_job(listener, tmp_path):
    w, _ = await listener()
    (tmp_path / "secret.wav").write_text("secret")
    request = {"capability": "speech.transcribe", "params": {"input_audio": str(tmp_path / "secret.wav")}}
    for method in ("submit_job", "plan_job"):
        with pytest.raises(OrchestratorError, match="outside"):
            await Api(w.o).call(method, request)
    assert w.o.scheduler.recent(5) == []


async def test_input_file_on_a_disk_that_hangs(listener, slow_disk, tmp_path):
    """A model can name any path, and meanwhile the LLM may be away for another job."""
    w, _ = await listener()
    slow_disk("InputFiles.check")
    request = {"capability": "speech.transcribe", "params": {"input_audio": str(tmp_path / "in/a.wav")}}
    started = asyncio.get_running_loop().time()
    for method in ("submit_job", "plan_job"):
        with pytest.raises(OrchestratorError, match="could not be checked within 60 s"):
            await Api(w.o).call(method, request)
    assert asyncio.get_running_loop().time() - started == pytest.approx(120)
    assert w.o.scheduler.recent(5) == []


async def test_nobody_looks_at_files_for_a_job_that_cannot_be_taken(listener, slow_disk, tmp_path):
    w, _ = await listener()
    slow_disk("InputFiles.check")
    await w.o.close()
    before = asyncio.get_running_loop().time()
    request = {"capability": "speech.transcribe", "params": {"input_audio": str(tmp_path / "in/a.wav")}}
    with pytest.raises(OrchestratorError, match="shutting down"):
        await Api(w.o).call("submit_job", request)
    assert asyncio.get_running_loop().time() == before


async def test_lists_leave_out_what_can_be_long(listener, tmp_path):
    """A hundred outputs of 1 MiB would be more than a client reads."""
    w, _ = await listener()
    (tmp_path / "in/a.wav").write_text("sound")
    job = await w.run("speech.transcribe", {"input_audio": str(tmp_path / "in/a.wav")})
    whole = await Api(w.o).call("get_job", {"job_id": job.id})
    (listed,) = (await Api(w.o).call("list_jobs", {}))["jobs"]
    assert whole["output"] == {"text": "x"}
    assert whole.keys() - listed.keys() == {"params", "output"}


async def test_input_file_on_a_disk_that_hangs_when_the_job_begins(listener, slow_disk, tmp_path):
    w, heard = await listener()
    (tmp_path / "in/a.wav").write_text("sound")
    slow_disk("InputFiles.copy")
    job = await w.run("speech.transcribe", {"input_audio": str(tmp_path / "in/a.wav")})
    assert job.error["message"] == "the input files could not be read within 60 s"
    assert (job.llm, heard) == (LlmState.UNTOUCHED, [])


async def test_input_file_that_is_exchanged_while_the_job_waits(listener, tmp_path):
    w, heard = await listener()
    file, secret = tmp_path / "in/a.wav", tmp_path / "secret.wav"
    file.write_text("sound")
    secret.write_text("secret")

    def exchange():
        file.unlink()
        file.symlink_to(secret)

    w.when("executing", exchange)
    running, waiting = (w.submit("speech.transcribe", {"input_audio": str(file)}) for _ in range(2))
    await w.finish(running)
    await w.finish(waiting)
    assert (running.state, heard) == (JobState.SUCCEEDED, ["sound"]), "it has a copy"
    assert (waiting.state, waiting.error["code"]) == (JobState.FAILED, ErrorCode.INVALID_REQUEST)
    assert running.params["input_audio"] == str(file)
    w.assert_as_before()


# -- more than one LLM service ---------------------------------------------------------------


async def two_services(world, **settings):
    """Both have to go before there is room for the job."""
    gpu = MockGpu()
    services = [MockLlmService(name, gpu, vram_mib=7000) for name in ("first", "second")]
    return await world(gpu=gpu, llm=services[0], services=services, **settings), services


async def test_all_services_leave_and_all_return(world):
    w, services = await two_services(world)
    job = await w.run()
    assert (job.state, job.llm) == (JobState.SUCCEEDED, LlmState.RESTORED)
    assert [s.calls for s in services] == [["unload", "load"]] * 2
    assert services[1].loaded
    w.assert_as_before()


async def test_service_that_stays_away_does_not_hold_back_the_others(world):
    w, (first, second) = await two_services(world, retries={"llm_load_attempts": 1})
    first.failing_loads = 1
    job = await w.run()
    assert job.llm is LlmState.RESTORE_FAILED
    assert (first.loaded, second.loaded) == (False, True)
