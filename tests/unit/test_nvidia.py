"""The probe for NVIDIA, against a stand-in for the library of the driver."""

import re
import threading
import time
from pathlib import Path

import pytest

from fakes import nvml
from fakes.nvml import MIB, PCI, Card
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.resources import probe
from local_ai_orchestrator.resources.manager import ResourceManager
from local_ai_orchestrator.resources.probe import MockHostMemory, NvidiaGpuProbe

SMALL, LARGE = "0000:01:00.0", "0000:41:00.0"


def refused(*arguments):
    with pytest.raises(OrchestratorError) as error:
        NvidiaGpuProbe(*arguments)
    assert error.value.code is ErrorCode.GPU_PROBE_FAILED
    return error.value


# -- what it reads ---------------------------------------------------------------------------


def test_reads_memory_and_sensors(nvidia):
    driver = nvidia(Card(used=3000 * MIB))
    p = NvidiaGpuProbe()
    snapshot = p.snapshot(details=True)
    assert p.gpu_id == snapshot.gpu_id == f"nvidia-{PCI}"
    assert (snapshot.name, snapshot.driver) == ("NVIDIA GeForce RTX 3050 Ti Laptop GPU", "595.97")
    assert (snapshot.total_mib, snapshot.used_mib, snapshot.free_mib) == (4096, 3000, 1096)
    assert snapshot.telemetry == {"busy_percent": 3, "gpu_c": 45, "fan_percent": 30, "power_w": 14.5}
    assert not snapshot.simulated
    assert snapshot.to_dict()["driver"] == "595.97"
    driver.calls.clear()
    brief = p.snapshot()
    assert (brief.free_mib, brief.telemetry, brief.processes) == (1096, {}, ())
    assert driver.calls == ["nvmlDeviceGetMemoryInfo"], "it is asked for often"


@pytest.mark.parametrize(
    ("used", "free", "counted"),
    [
        (300 * MIB, None, 300),
        (300 * MIB + 1, None, 301),
        (300 * MIB, 3700 * MIB, 396),  # the driver keeps something for itself
        (300 * MIB, 4096 * MIB, 300),  # it contradicts itself, so the worse of the two counts
        (0, 4096 * MIB, 0),
    ],
)
def test_what_is_not_free_is_used(nvidia, used, free, counted):
    nvidia(Card(used=used, free=free))
    assert NvidiaGpuProbe().snapshot().used_mib == counted


def test_says_who_uses_the_memory(nvidia, tmp_path):
    nvidia(
        Card(
            compute=((100, 2900 * MIB), (300, nvml.NOT_AVAILABLE), (400, MIB - 1)),
            graphics=((200, 60 * MIB), (100, 2800 * MIB)),
        )
    )
    (tmp_path / "100").mkdir()
    (tmp_path / "100/comm").write_text("python\n")
    processes = NvidiaGpuProbe(proc_root=tmp_path).snapshot(details=True).processes
    assert [(p.pid, p.name, p.vram_mib) for p in processes] == [(100, "python", 2900), (200, "?", 60)]


def test_wsl2_does_not_say_everything(nvidia):
    driver = nvidia(Card(compute=((100, MIB),)))
    driver.codes |= nvml.ON_WSL2
    snapshot = NvidiaGpuProbe().snapshot(details=True)
    assert (snapshot.free_mib, snapshot.telemetry, snapshot.processes) == (3796, {"gpu_c": 45}, ())


def test_number_that_the_driver_does_not_know(nvidia):
    nvidia(Card(power_mw=nvml.NOT_AVAILABLE, busy_percent=nvml.NOT_AVAILABLE))
    telemetry = NvidiaGpuProbe().snapshot(details=True).telemetry
    assert telemetry == {"gpu_c": 45, "fan_percent": 30}


def test_more_processes_than_there_is_room_for(nvidia):
    nvidia(Card(compute=tuple((pid, MIB) for pid in range(1, 400)), graphics=((9, MIB),)))
    assert len(NvidiaGpuProbe().snapshot(details=True).processes) == 1


def test_function_that_another_driver_does_not_have(nvidia):
    driver = nvidia(Card())
    p = NvidiaGpuProbe()
    del driver.nvmlDeviceGetTemperature
    assert "gpu_c" not in p.snapshot(details=True).telemetry
    del driver.nvmlDeviceGetMemoryInfo
    with pytest.raises(OrchestratorError, match="nvmlDeviceGetMemoryInfo: it does not have this function"):
        p.snapshot()


def test_library_that_is_another_one(nvidia):
    """Only its name is right. It cannot even say what is wrong."""
    driver = nvidia(Card())
    driver.codes["nvmlInit_v2"] = nvml.DRIVER_NOT_LOADED
    del driver.nvmlErrorString
    assert refused().message.endswith("nvmlInit_v2: it does not have this function")


def test_nothing_but_looking():
    """The same library can also set clocks, fans and power limits."""
    code = Path(probe.__file__).read_text()
    called = set(re.findall(r"\bnvml[A-Z]\w+", code))
    looking = ("nvmlDeviceGet", "nvmlSystemGet", "nvmlInit", "nvmlShutdown", "nvmlErrorString")
    assert len(called) > 8
    assert [name for name in called if not name.startswith(looking)] == []


# -- when there is nothing to read -----------------------------------------------------------


def test_without_the_library():
    """It is so in every test that does not bring its own: see ``conftest.py``."""
    error = refused()
    assert "library of the NVIDIA driver cannot be loaded" in error.message
    assert "nvidia-smi" in error.hint
    assert "wsl --shutdown" in error.hint


@pytest.mark.parametrize("code", [nvml.DRIVER_NOT_LOADED, nvml.VERSION_MISMATCH, 999])
def test_driver_that_does_not_start(nvidia, code):
    driver = nvidia(Card())
    driver.codes["nvmlInit_v2"] = code
    error = refused()
    assert error.message.endswith(
        {9: "Driver Not Loaded", 18: "Driver/library version mismatch"}.get(code, "Unknown Error")
    )
    assert "nvidia-smi" in error.hint


def test_no_card_at_all(nvidia):
    driver = nvidia()
    assert refused().message == "no NVIDIA GPU can be used"
    assert driver.sessions == 0, "nothing stays open"


def test_card_without_memory_is_an_error_not_zero(nvidia):
    driver = nvidia(Card(total=0, used=0))
    assert "no memory" in refused().message
    assert driver.sessions == 0


# -- which card ------------------------------------------------------------------------------


def test_the_card_with_the_most_memory_is_meant(nvidia):
    nvidia(Card(SMALL), Card(LARGE, total=24576 * MIB))
    assert NvidiaGpuProbe().gpu_id == f"nvidia-{LARGE}"
    small = NvidiaGpuProbe(SMALL)
    assert (small.gpu_id, small.snapshot().total_mib) == (f"nvidia-{SMALL}", 4096)


@pytest.mark.parametrize("order", [(SMALL, LARGE), (LARGE, SMALL)])
def test_equal_cards_do_not_change_places(nvidia, order):
    """The order of the driver can be another one after a restart, but the name of the lock is a promise."""
    nvidia(*(Card(pci) for pci in order))
    assert NvidiaGpuProbe().gpu_id == f"nvidia-{SMALL}"


def test_card_that_may_not_be_used_is_passed_over(nvidia):
    driver = nvidia(Card(LARGE, "forbidden", total=24576 * MIB), Card(SMALL))
    driver.codes["forbidden"] = nvml.NO_PERMISSION
    assert NvidiaGpuProbe().gpu_id == f"nvidia-{SMALL}"
    error = refused(LARGE)
    assert f"no NVIDIA GPU {LARGE} can be used" in error.message
    assert "Insufficient Permissions" in error.message


def test_wrong_address_is_an_error_not_a_guess(nvidia):
    nvidia(Card(SMALL, "RTX 3050 Ti"), Card(LARGE, "RTX 4090"))
    error = refused("0000:09:00.0")
    assert error.message == (
        f"no NVIDIA GPU 0000:09:00.0 can be used; RTX 3050 Ti is at {SMALL}; RTX 4090 is at {LARGE}"
    )
    assert "gpu.pci_address" in error.hint


# -- when the driver has trouble later -------------------------------------------------------


def test_driver_that_was_started_anew(nvidia):
    driver = nvidia(Card(SMALL), Card(LARGE))
    p = NvidiaGpuProbe(LARGE)
    driver.start_anew()
    driver.cards = [Card(LARGE, used=7 * MIB), Card(SMALL)]
    assert p.snapshot().used_mib == 7, "still the same card"
    assert driver.sessions == 1


def test_card_that_is_away_for_a_while(nvidia):
    driver = nvidia(Card())
    p = NvidiaGpuProbe()
    driver.codes["nvmlDeviceGetMemoryInfo"] = nvml.GPU_IS_LOST
    for _ in range(3):
        with pytest.raises(OrchestratorError, match="GPU is lost") as error:
            p.snapshot()
        assert (error.value.code, error.value.retryable) == (ErrorCode.GPU_PROBE_FAILED, True)
        assert driver.sessions == 0
    assert driver.calls.count("nvmlInit_v2") == driver.calls.count("nvmlShutdown") == 4
    driver.codes.clear()
    assert p.snapshot().free_mib == 3796
    assert driver.sessions == 1


def test_another_card_is_not_measured_instead(nvidia):
    driver = nvidia(Card(SMALL), Card(LARGE, total=24576 * MIB))
    p = NvidiaGpuProbe()
    driver.start_anew()
    driver.cards.pop()
    with pytest.raises(OrchestratorError, match=f"no NVIDIA GPU {LARGE} can be used"):
        p.snapshot()


def test_driver_that_does_not_answer_at_the_start(nvidia, monkeypatch):
    """The daemon asks before it does anything else, so nobody could say that it hangs."""
    monkeypatch.setattr(probe, "_NVML_START_S", 0.05)
    answers = nvidia(Card()).hangs["nvmlInit_v2"] = threading.Event()
    error = refused()
    assert (error.message, error.retryable) == ("the NVIDIA driver did not answer within 0.05 s", True)
    (hanging,) = (thread for thread in threading.enumerate() if thread.name == "nvml")
    assert hanging.daemon, "the program can end nevertheless"
    answers.set()
    hanging.join()


def test_a_driver_that_hangs_does_not_keep_everybody(nvidia, monkeypatch):
    """There are only a few threads that measure."""
    monkeypatch.setattr(probe, "_LONGEST_TURN_S", 0.05)
    driver = nvidia(Card())
    p = NvidiaGpuProbe()
    answers = driver.hangs["nvmlDeviceGetMemoryInfo"] = threading.Event()
    driver.calls.clear()
    first = threading.Thread(target=p.snapshot)
    first.start()
    while not driver.calls:
        time.sleep(0.001)
    with pytest.raises(OrchestratorError, match="the NVIDIA driver is still busy with an earlier question"):
        p.snapshot()
    answers.set()
    first.join()


@pytest.mark.realtime
async def test_driver_that_answers_late(nvidia, tmp_path, monkeypatch):
    """Everything else goes on meanwhile, or nobody could say that it took too long. The next one gets
    an answer again."""
    driver = nvidia(Card())
    resources = ResourceManager(NvidiaGpuProbe(), MockHostMemory(), tmp_path)
    answers = driver.hangs["nvmlDeviceGetMemoryInfo"] = threading.Event()
    with monkeypatch.context() as impatient:
        impatient.setattr("local_ai_orchestrator.resources.manager._LONGEST_MEASUREMENT_S", 0.1)
        with pytest.raises(OrchestratorError, match=f"measuring nvidia-{PCI} took longer than 0.1 s"):
            await resources.measure()
    answers.set()
    assert (await resources.measure()).free_mib == 3796
