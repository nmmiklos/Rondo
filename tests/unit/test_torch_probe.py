"""The probe that asks PyTorch, against a stand-in for PyTorch in a Python of its own."""

import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from fakes.pytorch import MIB, alive, gone
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.resources import probe
from local_ai_orchestrator.resources.manager import ResourceManager
from local_ai_orchestrator.resources.probe import MockHostMemory, TorchGpuProbe

HINT = (
    "gpu.python has to be a Python with PyTorch, by default the one that scripts/install-comfyui.sh "
    "has installed. Does ComfyUI itself start?"
)


def failed(work, hint=HINT):
    with pytest.raises(OrchestratorError) as error:
        work()
    assert (error.value.code, error.value.retryable) == (ErrorCode.GPU_PROBE_FAILED, True)
    assert error.value.hint == hint
    return error.value.message


def cannot_tell(python, why):
    return f"PyTorch of {python} cannot tell how much memory is free: {why}"


# -- what it reads ---------------------------------------------------------------------------


def test_reads_what_pytorch_sees(pytorch):
    torch = pytorch(free=1316 * MIB)
    p = torch.probe()
    snapshot = p.snapshot(details=True)
    assert p.gpu_id == snapshot.gpu_id == "torch-0"
    assert (snapshot.name, snapshot.driver) == ("AMD Radeon RX 9070 XT", "PyTorch 2.15.0+rocm10.2.0")
    assert (snapshot.total_mib, snapshot.used_mib, snapshot.free_mib) == (16304, 14988, 1316)
    assert (snapshot.processes, snapshot.telemetry) == ((), {}), "PyTorch knows neither"
    assert not snapshot.simulated and not p.simulated
    assert snapshot.to_dict()["driver"] == "PyTorch 2.15.0+rocm10.2.0"


@pytest.mark.parametrize(
    ("free", "counted"),
    [
        (16004 * MIB, 300),
        (16004 * MIB - 1, 301),
        (0, 16304),
        (16304 * MIB, 0),
        (16305 * MIB, 0),  # it contradicts itself
    ],
)
def test_what_is_not_free_is_used(pytorch, free, counted):
    assert pytorch(free=free).probe().snapshot().used_mib == counted


def test_every_question_is_asked_by_a_process_that_ends(pytorch):
    """Whoever has asked a card holds something on it until it ends, on NVIDIA some hundred MiB."""
    torch = pytorch()
    p = torch.probe()
    torch.say(free=5000 * MIB)
    assert p.snapshot().free_mib == 5000
    torch.say(free=700 * MIB)
    assert p.snapshot().free_mib == 700
    asking, parents = zip(*torch.asked, strict=True)
    assert len(set(asking)) == len(asking) == 3, "one at the start, to know that it works"
    assert gone(*asking)
    (waiting,) = set(parents)
    assert alive(waiting), "PyTorch is not loaded anew for every question"
    p.close()
    assert gone(waiting)


@pytest.mark.parametrize("says", ["ROCm warning: ", '{"free": 1, "total": 2}\n', "X" * 3 * MIB])
def test_what_libraries_say_is_no_answer(pytorch, says):
    """It is not even kept, however much it is."""
    torch = pytorch(import_says=says, says=says)
    p = torch.probe()
    assert p.snapshot().free_mib == 16228
    torch.say(dies_of=6)
    assert "asking the driver ended with signal 6" in failed(p.snapshot)
    torch.say(dies_of=None, free=5000 * MIB)
    assert p.snapshot().free_mib == 5000
    assert len(torch.loaded) == 1


def test_an_answer_comes_when_whoever_has_asked_is_gone(pytorch):
    """And with it what it held on the card, which is what the next one wants to use."""
    torch = pytorch()
    p = torch.probe()
    for _ in range(20):
        p.snapshot()
        assert not alive(torch.asked[-1][0])


def test_whoever_was_the_first_to_ask_may_end(pytorch):
    """Threads that measure come and go, and Linux ends a process with the thread that has started it."""
    torch, probes = pytorch(), []
    first = threading.Thread(target=lambda: probes.append(torch.probe()))
    first.start()
    first.join()
    while Path(f"/proc/self/task/{first.native_id}").exists():
        time.sleep(0.001)
    assert probes[0].snapshot().free_mib == 16228
    assert len(torch.loaded) == 1


def test_two_ask_at_the_same_time(pytorch):
    torch = pytorch(takes_s=0.05)
    p = torch.probe()
    answers = []
    threads = [threading.Thread(target=lambda: answers.append(p.snapshot().free_mib)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert answers == [16228] * 4


def test_whoever_had_to_wait_has_as_much_time_as_the_others(pytorch, monkeypatch):
    """Otherwise a question that comes late would end a PyTorch that is all right."""
    torch = pytorch()
    p = torch.probe()
    monkeypatch.setattr(probe, "_TORCH_ANSWER_S", 1.0)
    answers = []
    late = threading.Thread(target=lambda: answers.append(p.snapshot().free_mib))
    with p._one_at_a_time:
        late.start()
        time.sleep(1.1)
    late.join()
    assert answers == [16228]
    assert len(torch.loaded) == 1


def test_a_driver_that_hangs_does_not_keep_everybody(pytorch, monkeypatch):
    """There are only a few threads that measure."""
    torch = pytorch()
    p = torch.probe()
    torch.say(hangs=True)
    monkeypatch.setattr(probe, "_LONGEST_TURN_S", 0.2)
    first = threading.Thread(target=p.snapshot)
    first.start()
    while len(torch.asked) < 2:
        assert first.is_alive()
        time.sleep(0.01)
    assert failed(p.snapshot, hint=None) == "PyTorch is still busy with an earlier question"
    torch.say(hangs=None)
    first.join()


# -- what can go wrong ------------------------------------------------------------------------


def test_python_that_is_not_there(tmp_path):
    python = tmp_path / "comfyui/venv/bin/python"
    with pytest.raises(OrchestratorError) as error:
        TorchGpuProbe(python)
    assert error.value.code is ErrorCode.GPU_PROBE_FAILED
    assert error.value.message == f"{python} cannot be started: No such file or directory"
    assert error.value.hint == HINT


def test_python_without_pytorch():
    assert failed(lambda: TorchGpuProbe(sys.executable)) == cannot_tell(
        sys.executable, "ModuleNotFoundError: No module named 'torch'"
    )


def test_pytorch_that_cannot_be_loaded(pytorch):
    torch = pytorch(import_fails="libamdhip64.so.7: cannot open shared object file")
    assert failed(torch.probe) == cannot_tell(
        torch.python, "ImportError: libamdhip64.so.7: cannot open shared object file"
    )
    assert gone(*torch.loaded)


@pytest.mark.parametrize(
    ("dies", "how"), [("import_dies_of", "signal 11"), ("import_exits_with", "exit code 11")]
)
def test_pytorch_that_ends_while_it_is_loaded(pytorch, dies, how):
    torch = pytorch(**{dies: 11})
    assert failed(torch.probe) == cannot_tell(torch.python, f"it ended with {how} instead of answering")


def test_program_that_is_no_python(tmp_path):
    (tmp_path / "python").write_text("#!/bin/sh\necho hello\n")
    (tmp_path / "python").chmod(0o700)
    said = failed(lambda: TorchGpuProbe(tmp_path / "python"))
    assert said == cannot_tell(tmp_path / "python", "it said b'hello\\n'")


def test_program_that_starts_the_python(pytorch):
    """Linux would not end PyTorch together with the orchestrator then."""
    torch = pytorch()
    program = torch.python.with_name("program")
    program.write_text(f"#!/bin/sh\n'{torch.python}' \"$@\"\nexit $?\n")
    program.chmod(0o700)
    said = failed(lambda: TorchGpuProbe(program))
    assert said == cannot_tell(
        program, "another program has started it, gpu.python has to name the Python itself"
    )
    assert torch.loaded == []


@pytest.mark.parametrize(
    "problem",
    [
        "Torch not compiled with CUDA enabled",
        "Found no NVIDIA driver on your system. Please check that you have an NVIDIA GPU",
        "No HIP GPUs are available",
    ],
)
def test_pytorch_without_a_card(pytorch, problem):
    torch = pytorch(fails=problem)
    assert failed(torch.probe) == cannot_tell(torch.python, f"RuntimeError: {problem}")
    assert gone(*(pid for pids in torch.asked for pid in pids)), "nothing waits for a probe that is none"


def test_card_that_is_away_for_a_moment(pytorch):
    torch = pytorch()
    p = torch.probe()
    torch.say(fails="CUDA error: unknown error")
    assert failed(p.snapshot).endswith("RuntimeError: CUDA error: unknown error")
    torch.say(fails=None)
    assert p.snapshot().free_mib == 16228
    assert len({parent for _, parent in torch.asked}) == 1, "PyTorch itself was all right"


def test_process_that_asks_and_is_ended(pytorch):
    """By the system, if memory is short, or by the driver itself."""
    torch = pytorch()
    p = torch.probe()
    torch.say(dies_of=signal.SIGKILL)
    assert failed(p.snapshot) == cannot_tell(torch.python, "asking the driver ended with signal 9")
    torch.say(dies_of=None)
    assert p.snapshot().free_mib == 16228


@pytest.mark.parametrize(
    ("gives", "problem"),
    [
        (["much", 16304 * MIB], "it gave {'free': 'much', "),
        ([-1, 16304 * MIB], "it gave {'free': -1, "),
        ([1.5, 16304 * MIB], "it gave {'free': 1.5, "),
        ([True, 16304 * MIB], "it gave {'free': True, "),
        ([0, 0], "it says that the card has no memory"),
    ],
)
def test_answers_that_make_no_sense(pytorch, gives, problem):
    torch = pytorch()
    p = torch.probe()
    torch.say(gives=gives)
    assert problem in failed(p.snapshot)


def test_driver_that_hangs(pytorch, monkeypatch):
    """Nobody waits longer than a measurement may take, and nothing of it is left on the card."""
    torch = pytorch()
    p = torch.probe()
    torch.say(hangs=True)
    with monkeypatch.context() as impatient:
        impatient.setattr(probe, "_TORCH_ANSWER_S", 0.3)
        assert failed(p.snapshot) == "the driver did not tell PyTorch in time how much memory is free"
    assert gone(*(pid for pids in torch.asked for pid in pids))
    torch.say(hangs=None)
    assert p.snapshot().free_mib == 16228


def test_driver_that_hangs_at_the_start(pytorch, monkeypatch):
    """The daemon asks before it does anything else, so nobody could say that it hangs."""
    monkeypatch.setattr(probe, "_TORCH_ANSWER_S", 0.3)
    torch = pytorch(hangs=True)
    assert failed(torch.probe) == "the driver did not tell PyTorch in time how much memory is free"
    assert gone(*(pid for pids in torch.asked for pid in pids))


def test_pytorch_that_never_loads(pytorch, monkeypatch):
    monkeypatch.setattr(probe, "_TORCH_START_S", 0.3)
    torch = pytorch(import_hangs=True)
    assert failed(torch.probe) == "PyTorch was not loaded within 0.3 s"
    assert gone(*torch.loaded)
    assert torch.asked == []


def test_one_that_does_not_talk_any_more_is_ended(pytorch, monkeypatch):
    """There may be another program in its place by now."""
    monkeypatch.setattr(probe, "_TORCH_END_S", 0.2)
    torch = pytorch()
    p = torch.probe()
    p.close()
    torch.python.unlink()
    torch.python.write_text(f"#!/bin/sh\necho $$ >'{torch.python}.pid'\nexec sleep 60 >&-\n")
    torch.python.chmod(0o700)
    assert "it does not answer any more" in failed(p.snapshot)
    assert gone(int(torch.python.with_name("python.pid").read_text()))


# -- how long it stays ------------------------------------------------------------------------


def test_it_goes_away_when_nobody_asks(pytorch, monkeypatch):
    """It holds some hundred MiB of main memory, which a job may need."""
    torch = pytorch()
    with monkeypatch.context() as impatient:
        impatient.setattr(probe, "_TORCH_IDLE_S", 1.0)
        p = torch.probe()
    assert gone(*torch.loaded)
    torch.say(free=900 * MIB)
    assert p.snapshot().free_mib == 900
    assert len(torch.loaded) == 2


def test_pytorch_that_loads_slowly_is_not_started_again(pytorch, monkeypatch):
    """After a pause its libraries may have to come from the disk again. Whoever asks then gets no
    answer in time, but the next one does."""
    torch = pytorch()
    p = torch.probe()
    p.close()
    torch.say(import_hangs=True)
    with monkeypatch.context() as impatient:
        impatient.setattr(probe, "_TORCH_ANSWER_S", 0.2)
        assert failed(p.snapshot) == "PyTorch is still being loaded"
    torch.say(import_hangs=None)
    assert p.snapshot().free_mib == 16228
    assert len(torch.loaded) == 2, "it was not started once more"


@pytest.mark.parametrize(
    ("meanwhile", "says"),
    [
        ("it waits", {}),
        ("it asks", {"hangs": True}),
        ("it is loaded", {"import_hangs": True}),
        ("it is loaded", {"import_hangs": "deaf"}),
    ],
)
def test_it_ends_with_the_orchestrator(pytorch, meanwhile, says):
    """Also if that is ended in a way that leaves it no time to tidy up."""
    torch = pytorch(**says)
    script = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from local_ai_orchestrator.resources.probe import TorchGpuProbe\n"
        "probe = TorchGpuProbe(Path(sys.argv[1]))\n"
        "print('asked', flush=True)\n"
        "time.sleep(60)\n"
    )
    orchestrator = subprocess.Popen(
        [sys.executable, "-c", script, str(torch.python)], stdout=subprocess.PIPE, text=True
    )
    try:
        if meanwhile == "it waits":
            assert orchestrator.stdout.readline() == "asked\n"
        while not (torch.loaded if meanwhile == "it is loaded" else torch.asked):
            time.sleep(0.01)
        there = {*torch.loaded, *(pid for pids in torch.asked for pid in pids)}
        assert any(alive(pid) for pid in there)
    finally:
        orchestrator.kill()
        orchestrator.wait()
        orchestrator.stdout.close()
    assert gone(*there)


def test_it_can_be_asked_again_after_its_end(pytorch):
    torch = pytorch()
    p = torch.probe()
    p.close()
    p.close()
    assert gone(*torch.loaded)
    assert p.snapshot().free_mib == 16228


# -- together with the rest -------------------------------------------------------------------


@pytest.mark.realtime
async def test_measuring_through_pytorch(pytorch, tmp_path):
    torch = pytorch(free=1316 * MIB)
    resources = ResourceManager(torch.probe(), MockHostMemory(), tmp_path)
    assert (await resources.measure()).free_mib == 1316
    torch.say(free=16228 * MIB)
    assert (await resources.wait_for_vram(15000, timeout_s=5)).free_mib == 16228
