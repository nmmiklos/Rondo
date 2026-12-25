"""``ai-orchestrator try``: the picture, the report, and what must never be in that report."""

import asyncio
import logging
import os
import pwd
import re
import signal
import subprocess
import sys
from collections import defaultdict
from contextlib import closing
from functools import partial
from pathlib import Path

import pytest

from fakes import comfyui
from fakes.nvml import GPU_IS_LOST, ON_WSL2, Card
from fakes.pytorch import gone
from fakes.sysfs import FakeSysfs
from local_ai_orchestrator import config as configuration
from local_ai_orchestrator import logs, trial
from local_ai_orchestrator.backends import registry
from local_ai_orchestrator.backends.comfyui import _PYTHON
from local_ai_orchestrator.backends.mock import MockImage
from local_ai_orchestrator.backends.process import MOST_LAST_WORDS, owned_processes
from local_ai_orchestrator.daemon import claim
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.orchestrator import paths_for
from local_ai_orchestrator.resources.probe import AmdGpuProbe

KERNEL = "6.6.87.2-microsoft-standard-WSL2"
PERSONAL = """Python: /home/anna/.local/bin/python, cache in /home/anna
C:\\Users\\Anna Kovács\\Pictures\\x.png, C:/Users/Anna Kovács/x.png, /mnt/c/Users/Anna Kovács/x
anna@KOVACS-LAPTOP:~$ and kovacs-laptop.local, ANNA, Kovács, somebody else in /home/bela/x
an innocent savanna and annabel stay
"""
PYTORCH = """
__version__ = "2.15.0+{build}"
class version:
    cuda, hip, rocm = {versions}
class card:
    name, total_memory, major, minor, gcnArchName = "A card", 4095 * 2**20, 8, 6, "gfx1201"
class cuda:
    def init(): {init}
    def device_count(): return 1
    def get_device_properties(number): return card
"""


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """Where Anna Kovács sits in front of her laptop."""
    person = pwd.struct_passwd(("anna", "x", 1000, 1000, "Anna Kovács,,,", "/home/anna", "/bin/sh"))
    monkeypatch.setattr("pwd.getpwuid", lambda _: person)
    monkeypatch.setattr("socket.gethostname", lambda: "KOVACS-LAPTOP")
    monkeypatch.setattr("platform.release", lambda: KERNEL)
    monkeypatch.setattr("platform.freedesktop_os_release", lambda: {"PRETTY_NAME": "Ubuntu 24.04.3 LTS"})
    monkeypatch.setattr(trial, "_WATCH_S", 0.01)
    (tmp_path / "desk").mkdir()
    monkeypatch.chdir(tmp_path / "desk")
    logger, umask = logging.getLogger("local_ai_orchestrator"), os.umask(0o022)
    before = (logger.handlers[:], logger.level, logger.propagate)
    yield tmp_path / "desk"
    os.umask(umask)
    logger.handlers[:], logger.level, logger.propagate = before


@pytest.fixture
def studio(tmp_path):
    """ComfyUI below the home directory, with a PyTorch that sees a card."""
    root = comfyui.install(tmp_path / "home/comfyui")
    pytorch(root)
    return root


def pytorch(root, *, build="cu132", versions=("13.2", None, None), init="pass"):
    (root / "torch.py").write_text(PYTORCH.format(build=build, versions=versions, init=init))


def says(root, text):
    """What everything that is started there prints first."""
    (root / "says").write_text(text)
    (root / _PYTHON).write_text(f'#!/bin/sh\ncat "{root}/says"\nexec "{sys.executable}" "$@"\n')


@pytest.fixture
def attempt(tmp_path, desk):
    """``worked, report = await attempt("nvidia")``, with ComfyUI if there is a real card."""

    async def start(probe, *, params=None, **settings):
        backend = {
            "name": "comfyui",
            "kind": "comfyui",
            "options": {"directory": str(tmp_path / "home/comfyui"), "vram_mib": 2500, "ram_mib": 0},
        }
        real = {"mode": "live", "gpu": {"probe": probe}, "backends": [backend]}
        start.config = config = configuration.parse(
            {
                "paths": {
                    name: str(tmp_path / name) for name in ("state_dir", "runtime_dir", "artifact_dir")
                },
                "limits": {"min_available_ram_mib": 0},
                **({} if probe == "mock" else real),
                **settings,
            }
        )
        worked = await trial.run(config, params or {"width": "512", "height": "256"}, None)
        (file,) = desk.glob("rondo-*.txt")
        return worked, file.read_text()

    return start


def facts(report):
    """What stands behind each name. Some have one line from before the job and one from after it."""
    found = defaultdict(list)
    for name, text in re.findall(r"^(\w+): +(.+)$", report, re.MULTILINE):
        found[name].append(text)
    return found


def quoted(report):
    return re.findall(r"^  \| (.*)$", report, re.MULTILINE)


# -- a picture -------------------------------------------------------------------------------


@pytest.fixture
def card(tmp_path, monkeypatch, nvidia):
    """``card("amd")`` puts one into the computer that the probe of this name finds."""

    def plug_in(probe):
        if probe == "nvidia":
            driver = nvidia(Card())
            driver.codes |= ON_WSL2
            return driver
        else:
            fake = FakeSysfs(tmp_path / "fake", total_mib=16304, used_mib=300)
            found = partial(AmdGpuProbe, sys_root=fake.sys, proc_root=fake.proc)
            monkeypatch.setattr("local_ai_orchestrator.orchestrator.AmdGpuProbe", found)

    return plug_in


@pytest.mark.realtime
@pytest.mark.parametrize(
    ("probe", "versions", "seen", "name", "vram"),
    [
        (
            "nvidia",
            ("13.2", None, None),
            "for CUDA 13.2 sees A card, 4095 MiB, compute capability 8.6",
            "NVIDIA GeForce RTX 3050 Ti Laptop GPU, nvidia-0000:01:00.0, driver 595.97",
            "4096 MiB, 3796 MiB of it free",
        ),
        (
            "amd",
            (None, "7.17", "10.2.0"),
            "for ROCm 10.2.0 sees A card, 4095 MiB, gfx1201",
            "AMD GPU 0000:03:00.0, amdgpu-0000:03:00.0",
            "16304 MiB, 16004 MiB of it free",
        ),
    ],
    ids=["nvidia", "amd"],
)
async def test_picture_on_any_card(attempt, studio, card, desk, tmp_path, probe, versions, seen, name, vram):
    card(probe)
    pytorch(studio, versions=versions)
    worked, report = await attempt(probe)
    assert worked, report
    said = facts(report)
    assert said["System"][0].startswith("Ubuntu 24.04.3 LTS, Python 3.")
    assert said["WSL"] == [f"yes, Linux {KERNEL}"]
    assert said["Settings"] == [f"mode = live, gpu.probe = {probe}, 0 LLM services"]
    assert said["PyTorch"] == [f"2.15.0+cu132 {seen}"]
    assert said["Card"] == [name]
    assert said["VRAM"] == [vram, "300 MiB used before, 300 MiB at most, 300 MiB after"]
    assert re.fullmatch(r"\d+ MiB free at least, \d+ MiB of swap used at most", said["RAM"][1])
    assert said["Backend"][0].startswith('comfyui {"directory": "~/comfyui", "vram_mib": 2500')
    assert said["Wanted"] == ["width 512, height 256, seed 1"]
    steps = re.findall(r"^ +[\d.]+ s  (\w+)$", report, re.MULTILINE)
    assert steps[0] == "queued"
    assert [s for s in steps if s in ("starting_backend", "executing", "stopping_backend", "finished")] == [
        "starting_backend",
        "executing",
        "stopping_backend",
        "finished",
    ]
    assert said["Result"] == ["succeeded"]
    assert float(said["Seconds"][0]) > 0
    assert said.keys().isdisjoint({"Error", "Hint", "Note", "LLM"})
    assert "this is not the real ComfyUI" in quoted(report)[-1], "the log helps to make it faster"
    (picture,), (original,) = desk.glob("*.png"), tmp_path.glob("artifact_dir/job-*/image.png")
    assert picture.read_bytes() == original.read_bytes()
    assert said["Picture"] == [f"512 x 256, {picture.stat().st_size} bytes, in {picture.name}"]
    assert {file.stat().st_mode & 0o777 for file in desk.iterdir()} == {0o600}


@pytest.mark.realtime
async def test_card_that_only_pytorch_knows(attempt, studio, pytorch):
    """Each question would take some of the memory that the picture may need, so there are none meanwhile."""
    torch = pytorch(free=3300 * 2**20, total=4096 * 2**20)
    worked, report = await attempt("torch", gpu={"probe": "torch", "python": str(torch.python)})
    assert worked, report
    said = facts(report)
    assert said["Card"] == ["AMD Radeon RX 9070 XT, torch-0, driver PyTorch 2.15.0+rocm10.2.0"]
    assert said["VRAM"][1] == "796 MiB used before, not measured meanwhile, 796 MiB after"
    assert "MiB free at least" in said["RAM"][1]
    assert len(torch.asked) < 10, "those of the job itself"
    assert gone(*torch.loaded)


async def test_simulation(attempt, desk):
    """Says so, and measures the picture and not the LLM that was there before and is there again."""
    worked, report = await attempt("mock")
    assert worked, report
    said = facts(report)
    assert said["Note"] == ["the card and the LLM are simulated"]
    assert said["Result"] == ["succeeded, simulated"]
    assert said["VRAM"][1] == "15300 MiB used before, 12300 MiB at most, 15300 MiB after"
    assert said["LLM"] == ["restored"]
    assert "PyTorch" not in said
    claim(paths_for(attempt.config)).release()  # nobody is in the way of the next one


@pytest.mark.parametrize(("mode", "enabled"), [("dry-run", True), ("live", False)])
async def test_pytorch_that_would_not_be_used_is_left_alone(attempt, studio, mode, enabled):
    comfy = {"name": "comfyui", "kind": "comfyui", "options": {"directory": str(studio)}, "enabled": enabled}
    _, report = await attempt("mock", mode=mode, backends=[comfy, {"name": "mock", "kind": "mock-image"}])
    assert facts(report)["Result"] == ["succeeded, simulated"]
    assert "PyTorch" not in report


async def test_every_line_is_on_the_disk_before_the_next_step(attempt, desk, monkeypatch):
    """A blue screen leaves nothing of what is only in the memory."""
    on_disk, sync = [], os.fsync

    def watched_sync(fd):
        sync(fd)
        if (file := Path(os.readlink(f"/proc/self/fd/{fd}"))).parent == desk:
            on_disk.append(file.read_text())

    monkeypatch.setattr("os.fsync", watched_sync)
    _, report = await attempt("mock")
    assert on_disk[-1] == report
    assert [text for text in on_disk if text.endswith("  executing\n")]


# -- everything that can go wrong ------------------------------------------------------------


@pytest.mark.realtime
async def test_no_driver(attempt, studio):
    """What PyTorch sees is most interesting now."""
    pytorch(studio, init="raise RuntimeError('Found no NVIDIA driver\\n on your system.')")
    worked, report = await attempt("nvidia")
    assert not worked
    said = facts(report)
    assert said["PyTorch"] == [
        "2.15.0+cu132 for CUDA 13.2 sees no card: Found no NVIDIA driver on your system."
    ]
    assert said["Error"][0].startswith("gpu_probe_failed: ")
    assert "nvidia-smi" in said["Hint"][0]


async def test_nothing_installed(attempt, card):
    card("nvidia")
    worked, report = await attempt("nvidia")
    assert not worked
    said = facts(report)
    assert said["PyTorch"] == ["is not installed in ~/comfyui"]
    assert said["Error"][0].startswith("capability_unavailable: ")
    assert "NVIDIA GeForce RTX 3050 Ti Laptop GPU" in said["Card"][0]


@pytest.mark.realtime
@pytest.mark.parametrize(
    ("behaviour", "error", "explanation"),
    [
        ("crashes", "backend_crashed", None),
        ("refuses", "backend_failed", "Value not in list: vae_name"),
        ("runs out of memory", "backend_out_of_memory", "HIP out of memory. Tried to allocate"),
    ],
)
async def test_failure_of_the_backend(attempt, studio, card, behaviour, error, explanation):
    card("nvidia")
    (studio / "app/behaviour").write_text(behaviour)
    worked, report = await attempt("nvidia")
    assert not worked
    said = facts(report)
    assert said["Result"] == ["failed"]
    assert said["Error"][0].startswith(f"{error}: ")
    if explanation is None:
        assert "Said" not in said, "the log says it"
    else:
        assert explanation in said["Said"][0]
    assert quoted(report)[-1] == "[INFO] this is not the real ComfyUI", "without the codes for colours"
    assert "Picture" not in said


@pytest.mark.realtime
@pytest.mark.parametrize(
    ("trouble", "answer", "more"),
    [
        ("missing", "no answer, exit status 1", "ModuleNotFoundError: No module named 'torch'"),
        ("dies", "no answer, killed by signal 4 (Illegal instruction)", None),
        ("hangs", "no answer, nothing within 0.5 s", None),
        (
            "warns",
            "2.15.0+cu132 for CUDA 13.2 sees A card, 4095 MiB, compute capability 8.6",
            "too old for me",
        ),
    ],
)
async def test_trouble_with_pytorch(attempt, studio, card, monkeypatch, trouble, answer, more):
    """None of it keeps ComfyUI from being tried."""
    card("nvidia")
    if trouble == "missing":
        (studio / "torch.py").unlink()
    elif trouble == "dies":
        pytorch(studio, init="import os; os.kill(os.getpid(), 4)")
    elif trouble == "hangs":
        monkeypatch.setattr(trial, "_PYTORCH_S", 0.5)
        pytorch(studio, init="import time; time.sleep(60)")
    else:
        pytorch(studio, init="import warnings; warnings.warn('too old for me')")
    names = []
    new_name = trial.new_job_id
    monkeypatch.setattr(trial, "new_job_id", lambda: names.append(new_name()) or names[-1])
    worked, report = await attempt("nvidia")
    assert worked, report
    assert facts(report)["PyTorch"] == [answer]
    assert (more or "") in report
    assert [owned_processes(name) for name in names] == [[]]


@pytest.mark.realtime
async def test_two_backends_with_the_same_pytorch(attempt, studio, card):
    card("nvidia")
    options = {"directory": str(studio), "vram_mib": 2500, "ram_mib": 0}
    names = ("small", "smaller")
    _, report = await attempt(
        "nvidia", backends=[{"name": name, "kind": "comfyui", "options": options} for name in names]
    )
    assert len(facts(report)["PyTorch"]) == 1


async def test_mistake_in_the_configuration(attempt):
    """There is a report of it as well."""
    backend = {"name": "comfyui", "kind": "comfyui", "options": {"vram": 3}}
    worked, report = await attempt("mock", mode="live", backends=[backend])
    assert not worked
    assert facts(report)["Error"][0].startswith("invalid_config: ")
    assert "vram" in facts(report)["Error"][0]


async def test_another_orchestrator_is_running(attempt, tmp_path):
    names = ("state_dir", "runtime_dir", "artifact_dir")
    paths = {name: str(tmp_path / name) for name in names}
    lock = claim(paths_for(configuration.parse({"paths": paths})))
    worked, report = await attempt("mock")
    lock.release()
    assert not worked
    assert facts(report)["Error"][0].startswith("already_running: another orchestrator is already using")
    assert facts(report)["Hint"] == ["Stop it first, or use a configuration with another state_dir."]


async def test_mistake_in_the_program(attempt, monkeypatch):
    """Then the traceback is what is needed most."""

    def follow(*_):
        logs.Log("local_ai_orchestrator.x").warning("odd", file="/home/anna/x")
        return 1 / 0

    monkeypatch.setattr(trial, "_follow", follow)
    worked, report = await attempt("mock")
    assert not worked
    assert '"event": "odd", "file": "~/x"}\n' in report, "with what the orchestrator writes into its log"
    assert facts(report)["Error"][0].startswith("internal: unexpected ZeroDivisionError")
    assert "ZeroDivisionError: division by zero" in quoted(report)[-1]


@pytest.mark.realtime
@pytest.mark.parametrize("for_good", [False, True])
async def test_card_that_goes_away(attempt, studio, card, desk, for_good):
    driver = card("nvidia")

    async def lose_it():
        await report_when(desk, "  executing")
        driver.codes["nvmlDeviceGetMemoryInfo"] = GPU_IS_LOST
        await asyncio.sleep(0.1)
        if not for_good:
            del driver.codes["nvmlDeviceGetMemoryInfo"]

    losing = asyncio.create_task(lose_it())
    _, report = await attempt("nvidia", timeouts={"vram_release_s": 0.5})
    await losing
    said = facts(report)
    before, meanwhile = said["VRAM"][1].split(", ", 1)
    assert before == "300 MiB used before"
    assert re.match(r"300 MiB at most \(\d+ times without an answer: .*GPU is lost", meanwhile)
    assert ("no answer (" in meanwhile.partition("), ")[2]) == for_good
    assert said["Result"], "what became of the job is there in any case"
    assert "this is not the real ComfyUI" in quoted(report)[-1]


async def test_llm_that_does_not_come_back(attempt, monkeypatch):
    class Slow(trial.Orchestrator):
        async def close(self, grace=None):
            await super().close(grace)
            return False

    monkeypatch.setattr(trial, "Orchestrator", Slow)
    worked, report = await attempt("mock")
    assert not worked
    assert facts(report)["Result"] == ["succeeded, simulated"]
    assert facts(report)["Warning"][0].startswith("the LLM is not back yet")


async def test_directory_that_is_gone(attempt, desk):
    desk.rmdir()
    with pytest.raises(OrchestratorError, match=r"the report cannot be written: .*No such file"):
        await attempt("mock")


async def test_directory_where_nothing_can_be_written(attempt, desk, tmp_path):
    desk.chmod(0o500)
    with pytest.raises(OrchestratorError, match="the report cannot be written") as error:
        await attempt("mock")
    desk.chmod(0o700)
    assert error.value.code is ErrorCode.INVALID_REQUEST
    assert not (tmp_path / "state_dir").exists(), "nothing was begun"


async def test_full_disk(attempt, monkeypatch, capsys):
    """The terminal has it all, and the picture is not thrown away."""
    follow = trial._follow

    def follow_without_space(orchestrator, job, report):
        report._file.close()
        report._file = open("/dev/full", "w")  # noqa: SIM115 - the report closes it
        return follow(orchestrator, job, report)

    monkeypatch.setattr(trial, "_follow", follow_without_space)
    worked, report = await attempt("mock")
    shown = capsys.readouterr()
    assert worked
    assert "Result" not in report
    assert facts(shown.out)["Result"] == ["succeeded, simulated"]
    assert shown.err.count("what follows may be missing in the report: [Errno 28] No space left") == 1


async def test_disk_that_is_full_when_the_picture_is_copied(attempt, monkeypatch, desk, tmp_path):
    """It is painted and safe, so all the rest of the report is there as well."""

    def copyfile(source, target):
        Path(target).write_bytes(Path(source).read_bytes()[:4])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("shutil.copyfile", copyfile)
    worked, report = await attempt("mock")
    assert worked, report
    said = facts(report)
    (original,) = tmp_path.glob("artifact_dir/dry-run/job-*/image.png")
    assert re.search(r"^512 x 256, \d+ bytes, only in /", said["Picture"][0])
    assert said["Picture"][0].endswith(str(original.relative_to(tmp_path)))
    assert said["Warning"] == ["it could not be copied to here: [Errno 28] No space left on device"]
    assert (said["Result"], said["LLM"]) == (["succeeded, simulated"], ["restored"])
    assert "Seconds" in said and "Error" not in said
    assert list(desk.glob("*.png")) == []


async def test_linux_without_a_name(attempt, monkeypatch):
    monkeypatch.setattr("platform.freedesktop_os_release", lambda: {"ID": "lfs"})
    _, report = await attempt("mock")
    assert facts(report)["System"][0].startswith("an unknown Linux, Python 3.")


# -- whose computer it is --------------------------------------------------------------------


@pytest.mark.realtime
async def test_nothing_personal(attempt, studio, card):
    card("nvidia")
    says(studio, PERSONAL)
    pytorch(studio, init="raise RuntimeError('look into /home/anna/.nv on KOVACS-LAPTOP')")
    (studio / "app/behaviour").write_text("crashes")
    _, report = await attempt("nvidia")
    assert re.findall(r"(?i)\banna\b|kov[aá]cs|bela", report) == []
    assert facts(report)["PyTorch"][0].endswith("sees no card: look into ~/.nv on HOST")
    expected = [
        "Python: ~/.local/bin/python, cache in ~",
        r"C:\Users\USER\Pictures\x.png, C:/Users/USER/x.png, /mnt/c/Users/USER/x",
        "USER@HOST:~$ and HOST.local, USER, USER, somebody else in /home/USER/x",
        "an innocent savanna and annabel stay",
    ]
    assert quoted(report)[:4] == expected, "with the answer of PyTorch"
    assert quoted(report)[4:8] == expected, "and in the log of ComfyUI"


async def test_secrets_in_the_options(attempt, monkeypatch):
    class Options(MockImage.options_model):
        token: str

    class Painter(MockImage):
        kind, options_model = "painter", Options

    monkeypatch.setitem(registry.BUILT_IN, Painter.kind, Painter)
    backend = {"name": "painter", "kind": "painter", "options": {"token": "s3cr3t"}}
    _, report = await attempt("mock", backends=[backend])
    assert facts(report)["Backend"] == ['painter {"token": "<redacted>"}']


def test_name_of_a_computer_in_a_domain(desk, monkeypatch):
    monkeypatch.setattr("socket.gethostname", lambda: "kovacs-laptop.example.org")
    with closing(trial.Report()) as report:
        assert report.anonymous("KOVACS-LAPTOP is kovacs-laptop.example.org") == "HOST is HOST"


def test_names_with_odd_characters_and_a_home_behind_a_link(desk, tmp_path, monkeypatch):
    (tmp_path / "disk/anna").mkdir(parents=True)
    (tmp_path / "anna").symlink_to(tmp_path / "disk/anna")
    person = pwd.struct_passwd(("anna", "x", 0, 0, "Anna K. (home+", f"{tmp_path}/anna", "/bin/sh"))
    monkeypatch.setattr("pwd.getpwuid", lambda _: person)
    with closing(trial.Report()) as report:
        assert report.anonymous(f"{tmp_path}/anna/x and {tmp_path}/disk/anna/x") == "~/x and ~/x"


def test_last_words_that_are_cut(desk):
    """The beginning may be the rest of a name."""
    said = f"nna/.cache/x is {'y' * 1000}"[:MOST_LAST_WORDS]
    with closing(trial.Report()) as report:
        report.error(OrchestratorError(ErrorCode.BACKEND_FAILED, "failed", details={"last_output": said}))
        report.error(
            OrchestratorError(ErrorCode.BACKEND_FAILED, "failed", details={"last_output": "all of it"})
        )
        first, second = facts(report.path.read_text())["Said"]
        report.error(
            OrchestratorError(ErrorCode.BACKEND_FAILED, "failed", details={"last_output": "x" * 1000})
        )
    assert (first[:4], second) == ("is y", "all of it")
    assert len(facts(report.path.read_text())["Said"]) == 2, "nothing is left of a single word"


def test_names_that_say_nothing(desk, monkeypatch):
    """In a container everybody is root, and may even live in the root directory."""
    nobody = pwd.struct_passwd(("root", "x", 0, 0, "", "/", "/bin/sh"))
    monkeypatch.setattr("pwd.getpwuid", lambda _: nobody)
    monkeypatch.setattr("socket.gethostname", lambda: "localhost")
    monkeypatch.setenv("HOME", "/")
    monkeypatch.delenv("USER", raising=False)
    text = "[Prompt Server] web root: / and /usr/x on http://localhost:8188"
    with closing(trial.Report()) as report:
        assert report.anonymous(text) == text


@pytest.mark.parametrize(
    ("user", "host"), [("s", "x"), ("ubuntu", "Linux"), ("gpu", "NVIDIA"), ("root", "localhost")]
)
def test_names_that_are_words_of_the_report(desk, monkeypatch, user, host):
    """They tell nothing about anybody. In a path, whoever it is stays out of it nevertheless."""
    person = pwd.struct_passwd((user, "x", 1000, 1000, f"{user},,,", f"/home/{user}", "/bin/sh"))
    monkeypatch.setattr("pwd.getpwuid", lambda _: person)
    monkeypatch.setattr("socket.gethostname", lambda: host)
    monkeypatch.setenv("USER", user)
    text = "Ubuntu 24.04, Linux 6.6: 0.5 s, 512 x 256 on an NVIDIA GPU, root of localhost"
    with closing(trial.Report()) as report:
        assert report.anonymous(text) == text
        assert report.anonymous(f"/home/{user}/x, C:\\Users\\{user}\\x") == "~/x, C:\\Users\\USER\\x"


@pytest.mark.realtime
async def test_long_log(attempt, studio, card, monkeypatch):
    """It may be cut in the middle of a name, which nobody could recognise then."""
    card("nvidia")
    lines = [f"{number:04} /home/anna/{'x' * 400}" for number in range(300)]
    says(studio, "\n".join(lines) + "\n")
    whole = len(lines[0]) + 1
    for cut in range(6, 14):
        monkeypatch.setattr(trial, "_LOG_BYTES", 90 * whole + whole - cut)
        end = trial._end_of(studio / "says")
        assert (len(end), end[0]) == (80, lines[-80]), "whole lines only"
    monkeypatch.setattr(trial, "_LOG_BYTES", 10 * whole + whole - 8)
    assert trial._end_of(studio / "says") == lines[-10:]
    _, report = await attempt("nvidia")
    assert {len(line) for line in quoted(report) if "xxx" in line} == {300}
    assert "anna" not in report


# -- the end of the program, and of the computer ---------------------------------------------


@pytest.fixture
def program(tmp_path, desk, studio):
    """The real one, with a simulated card and LLM, and with the stand-in for ComfyUI."""
    file = tmp_path / "config.toml"
    paths = "\n".join(
        f'{name} = "{tmp_path / name}"' for name in ("state_dir", "runtime_dir", "artifact_dir")
    )
    file.write_text(f"""
mode = "live"
limits.min_available_ram_mib = 0

[paths]
{paths}

[[backends]]
name = "comfyui"
kind = "comfyui"
options = {{ directory = "{studio}", ram_mib = 0 }}

[[backends]]
name = "stubborn"
kind = "mock-worker"
options = {{ fault = "ignores_sigterm", stop_grace_s = 25 }}
""")
    command = [sys.executable, "-m", "local_ai_orchestrator", "--config", str(file), "try"]
    started = []

    def start(*arguments, output=subprocess.DEVNULL):
        for old in desk.iterdir():
            old.unlink()
        started.append(subprocess.Popen([*command, *arguments], cwd=desk, stdout=output, stderr=output))
        return started[-1]

    yield start
    for process in started:
        process.kill()
        process.wait()


async def report_when(desk, words):
    for _ in range(1000):
        for file in desk.glob("rondo-*.txt"):
            if words in (text := file.read_text()):
                return text
        await asyncio.sleep(0.02)
    raise AssertionError(f"no report with {words!r}: {[f.read_text() for f in desk.glob('*.txt')]}")


@pytest.mark.realtime
@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
async def test_stopped_from_outside(program, studio, desk, tmp_path, number):
    (studio / "app/behaviour").write_text("hangs")
    process = program()
    await report_when(desk, "executing")
    process.send_signal(number)
    assert await asyncio.to_thread(process.wait, 20) == 1
    said = facts(await report_when(desk, "Result"))
    assert said["Result"] == ["cancelled"]
    assert said["Error"] == [f"cancelled: cancelled by {number.name}"]
    assert said["LLM"] == ["restored"]
    (log,) = tmp_path.glob("state_dir/dry-run/logs/*.comfyui.log")
    assert owned_processes(log.name.removesuffix(".comfyui.log")) == []


@pytest.mark.realtime
async def test_nobody_reads_what_it_says(program, desk):
    """Like after ``| head``, or when the window of the terminal was closed."""
    reader, writer = os.pipe()
    os.close(reader)
    process = program(output=writer)
    os.close(writer)
    assert await asyncio.to_thread(process.wait, 20) == 0
    assert facts(await report_when(desk, "Result"))["Result"] == ["succeeded"]


@pytest.mark.realtime
async def test_stopped_while_the_last_run_is_cleaned_up(attempt, monkeypatch):
    """That is finished first, and then nothing new is begun."""

    class Interrupted(trial.Orchestrator):
        async def start(self):
            os.kill(os.getpid(), signal.SIGINT)
            await asyncio.sleep(0.1)
            await super().start()

    monkeypatch.setattr(trial, "Orchestrator", Interrupted)
    worked, report = await attempt("mock")
    assert not worked
    said = facts(report)
    assert said["Error"] == ["cancelled: cancelled by SIGINT"]
    assert "Card" not in said and "queued" not in report


@pytest.mark.realtime
async def test_stopped_while_it_looks_for_the_card(program, desk, pytorch, tmp_path):
    """Loading PyTorch for the first time can take a minute."""
    torch = pytorch(import_hangs="deaf")
    file = tmp_path / "config.toml"
    paths = file.read_text().partition("[paths]")[2].partition("[[")[0]
    probe = f'[gpu]\nprobe = "torch"\npython = "{torch.python}"\n'
    file.write_text(f'mode = "live"\nservices = []\nbackends = []\n[paths]{paths}\n{probe}')
    process = program()
    while not torch.loaded:
        assert process.poll() is None
        await asyncio.sleep(0.02)
    process.send_signal(signal.SIGINT)
    assert await asyncio.to_thread(process.wait, 10) == 1
    assert facts(await report_when(desk, "Error"))["Error"] == ["cancelled: cancelled by SIGINT"]
    assert gone(*torch.loaded)


@pytest.mark.realtime
async def test_stopped_twice(program, desk):
    """Somebody has no patience. The next start does what is left to do."""
    process = program("--backend", "stubborn", "width=2048", "height=2048")
    await report_when(desk, "executing")
    process.send_signal(signal.SIGINT)
    await report_when(desk, "stopping_backend")
    process.send_signal(signal.SIGINT)
    assert await asyncio.to_thread(process.wait, 5) == 128 + signal.SIGINT
    assert "Result" not in facts(await report_when(desk, "stopping_backend"))
    assert await asyncio.to_thread(program("--backend", "comfyui").wait, 20) == 0


@pytest.mark.realtime
async def test_the_computer_dies(program, studio, desk):
    """The last line tells what it was doing. The next start cleans up and paints."""
    (studio / "app/behaviour").write_text("hangs")
    process = program()
    await report_when(desk, "executing")
    process.kill()
    process.wait()
    assert re.search(r" s  executing\n$", await report_when(desk, "executing"))
    (studio / "app/behaviour").write_text("works")
    assert await asyncio.to_thread(program().wait, 20) == 0
    said = facts(await report_when(desk, "Result"))
    assert (said["Result"], said["LLM"]) == (["succeeded"], ["restored"])


def test_mistake_in_the_command(desk):
    command = [sys.executable, "-m", "local_ai_orchestrator", "try", "width"]
    done = subprocess.run(command, cwd=desk, capture_output=True, text=True)
    assert (done.returncode, done.stderr) == (2, "error: expected NAME=VALUE, got 'width'\n")
    assert list(desk.iterdir()) == []
