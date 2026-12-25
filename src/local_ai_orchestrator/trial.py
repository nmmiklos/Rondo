"""``ai-orchestrator try``: paints one picture with the configuration as it is, and writes a report.

The report is for somebody who does not have this computer, so nothing in it says whose computer it is.
Every line is on the disk before the next step is taken: a driver can take the whole system down with it,
and then the last line is what there is to learn from.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import platform
import pwd
import re
import shutil
import signal
import socket
import sys
import time
import traceback
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import TextIO, cast

from pydantic import ValidationError

from local_ai_orchestrator import __version__, logs
from local_ai_orchestrator.aio import CancelToken, bounded, on_disk
from local_ai_orchestrator.backends.comfyui import ComfyUi, ComfyUiOptions
from local_ai_orchestrator.backends.process import LAST_WORDS, MOST_LAST_WORDS, SupervisedProcess
from local_ai_orchestrator.capabilities import Capability
from local_ai_orchestrator.config import Config
from local_ai_orchestrator.daemon import claim
from local_ai_orchestrator.errors import ErrorCode, JobCancelled, OrchestratorError, describe_exception
from local_ai_orchestrator.journal import TransitionState as S
from local_ai_orchestrator.models import Job, JobState, new_job_id
from local_ai_orchestrator.orchestrator import Orchestrator, find_gpu, paths_for
from local_ai_orchestrator.resources.manager import ResourceManager
from local_ai_orchestrator.resources.probe import ProcMeminfo

_PICTURE = {
    "prompt": "A red fox stands in fresh snow at the edge of a forest and looks into the camera. "
    "A photograph in the light of an early morning.",
    "seed": 1,
}
_AT_WORK = (S.STARTING_BACKEND, S.BACKEND_READY, S.EXECUTING, S.EXECUTED)
_WATCH_S = 0.25
_LONGEST_STEP_S = 86_400.0  # the limits of the configuration are what ends a job
_PYTORCH_S = 180.0  # it is read from the disk for the first time
_KILL_S = 20.0
_LOG_BYTES = 64 * 1024
_LOG_LINES = 80
_LONGEST_LINE = 300
_ESCAPES = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_ANSWER = "PyTorch "
_QUESTION = """
import torch
from torch import cuda, version

if version.hip:
    made_for = f"ROCm {getattr(version, 'rocm', None) or version.hip}"
else:
    made_for = f"CUDA {version.cuda}" if version.cuda else "the processor"
try:
    cuda.init()
    seen = "; ".join(
        f"{card.name}, {card.total_memory // 2**20} MiB, "
        + (card.gcnArchName if version.hip else f"compute capability {card.major}.{card.minor}")
        for card in map(cuda.get_device_properties, range(cuda.device_count()))
    ) or "no card"
except Exception as problem:
    seen = "no card: " + " ".join(str(problem).split())
print(f"PyTorch {torch.__version__} for {made_for} sees {seen}")
"""

_SAYS_NOTHING = {"root", "user", "host", "localhost", "laptop", "linux", "ubuntu", "debian", "wsl"} | {
    "python", "pytorch", "torch", "comfyui", "rondo", "nvidia", "amd", "gpu", "cuda", "rocm"
}  # fmt: skip
"""Nobody can be found by such a name, and without these words the report would be hard to read."""
_SHORTEST_NAME = 3  # "s" is a second everywhere else
_ANYBODY = (
    (re.compile(r"([a-z]:[\\/]+users[\\/]+|/mnt/[a-z]/users/)[^\\/:*?\"<>|\n]+", re.IGNORECASE), r"\1USER"),
    (re.compile(r"(/home/)[^/\s\"':;,()]+"), r"\1USER"),
)


def _identity() -> Iterator[tuple[re.Pattern[str], str]]:
    """What tells whose computer this is, and what the report says instead. The longer ones come
    first, because they may contain a shorter one."""
    homes, people, hosts = {str(Path.home())}, {os.environ.get("USER", "")}, {socket.gethostname()}
    with contextlib.suppress(KeyError):  # a user without an entry has no name either
        person = pwd.getpwuid(os.getuid())
        homes.add(person.pw_dir)
        people |= {person.pw_name, *person.pw_gecos.partition(",")[0].split()}
    homes |= {os.path.realpath(home) for home in homes}
    hosts |= {host.partition(".")[0] for host in hosts}
    for home in sorted(homes - {"", "/"}, key=len, reverse=True):
        yield re.compile(re.escape(home) + r"(?![\w.-])"), "~"
    yield from _ANYBODY
    names = dict.fromkeys(people, "USER") | dict.fromkeys(hosts, "HOST")
    for name in sorted(names, key=len, reverse=True):
        if len(name) >= _SHORTEST_NAME and name.lower() not in _SAYS_NOTHING:
            yield re.compile(rf"(?<![^\W_]){re.escape(name)}(?![^\W_])", re.IGNORECASE), names[name]


class Report:
    """A file in the directory where the user is, and the terminal at once."""

    def __init__(self) -> None:
        self._identity = list(_identity())
        self._is_complete = True
        try:
            self.path = Path.cwd() / time.strftime("rondo-%Y%m%d-%H%M%S.txt")
            self._file = self.path.open("x", encoding="utf-8", errors="replace")
        except OSError as exc:
            raise OrchestratorError(
                ErrorCode.INVALID_REQUEST,
                f"the report cannot be written: {exc}",
                hint="Go to a directory that belongs to you and start this there.",
            ) from None

    def anonymous(self, text: str) -> str:
        for pattern, instead in self._identity:
            text = pattern.sub(instead, text)
        return text

    def write(self, text: str) -> None:
        """Only whole lines, because half a name would not be recognised. The log comes in here too.

        Never raises: a disk that is full is no reason to throw a picture away."""
        text = self.anonymous(text)
        _tell(text, sys.stdout)
        try:
            self._file.write(text)
            self._file.flush()
            os.fsync(self._file.fileno())
        except (OSError, ValueError) as exc:
            if self._is_complete:
                _tell(f"what follows may be missing in the report: {exc}\n")
            self._is_complete = False

    def line(self, name: str, text: str) -> None:
        self.write(f"{name + ':':<10}{text}\n")

    def quote(self, lines: Iterable[str]) -> None:
        self.write("".join(f"  | {self.anonymous(line)[:_LONGEST_LINE]}\n" for line in lines))

    def error(self, error: OrchestratorError, log: Iterable[str] = ()) -> None:
        self.line("Error", f"{error.code}: {error.message}")
        said = str(error.details.get("last_output", ""))
        if len(said) >= MOST_LAST_WORDS:
            said = said.partition(" ")[2]  # it was cut, and may begin with half a name
        if said and said not in " | ".join(line.strip() for line in log):
            self.line("Said", said)
        if error.hint:
            self.line("Hint", error.hint)

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self._file.close()


def _tell(text: str, stream: TextIO | None = None) -> None:
    """The terminal may have been closed, which must not keep the LLM from coming back."""
    with contextlib.suppress(OSError, ValueError):
        print(text, end="", file=stream or sys.stderr, flush=True)


async def run(config: Config, params: dict[str, str], backend: str | None) -> bool:
    """Whether there is a picture now, and everything else is as it was before."""
    os.umask(0o077)  # whether somebody else gets to see the files is up to the user
    with contextlib.closing(Report()) as report:
        logs.configure("warning", cast(TextIO, report))
        try:
            _describe_this_computer(config, report)
            paths = paths_for(config)
            lock = claim(paths)
            try:
                with _interruptible() as cancel:
                    for directory in dict.fromkeys(_installations(config)):
                        await _ask_pytorch(directory, paths.log_dir, report, cancel)
                    return await _paint(config, params, backend, report, cancel)
            finally:
                lock.release()
        except OrchestratorError as exc:
            report.error(exc)
        except Exception as exc:  # noqa: BLE001 - what nobody has thought of belongs into the report most of all
            report.error(describe_exception(exc))
            report.quote(traceback.format_exc().splitlines())
        finally:
            _tell(f"\nThe report is in {report.path}\n")
    return False


@contextmanager
def _interruptible() -> Iterator[CancelToken]:
    """The first signal cancels the job, and everything is put back. A second one ends this at once.
    That is safe: the journal is on the disk, and the next start finishes the work."""
    cancel, loop = CancelToken(), asyncio.get_running_loop()
    numbers = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

    def on_signal(number: signal.Signals) -> None:
        if cancel.cancelled:
            os._exit(128 + number)
        cancel.cancel(f"cancelled by {number.name}")

    for number in numbers:
        loop.add_signal_handler(number, on_signal, number)
    try:
        yield cancel
    finally:
        for number in numbers:
            loop.remove_signal_handler(number)


def _describe_this_computer(config: Config, report: Report) -> None:
    report.write(f"Rondo {__version__}, tried out on {time.strftime('%Y-%m-%d at %H:%M')}\n\n")
    kernel, memory = platform.release(), ProcMeminfo().read()
    system = "an unknown Linux"
    with contextlib.suppress(OSError):
        system = platform.freedesktop_os_release().get("PRETTY_NAME", system)
    report.line("System", f"{system}, Python {platform.python_version()}")
    report.line("WSL", f"{'yes' if 'microsoft' in kernel.lower() else 'no'}, Linux {kernel}")
    ram = f"{memory.total_mib} MiB, {memory.available_mib} MiB of it free"
    report.line("RAM", f"{ram}, {memory.swap_total_mib} MiB of swap")
    services = f"{len(config.services)} LLM service{'s' * (len(config.services) != 1)}"
    report.line("Settings", f"mode = {config.mode}, gpu.probe = {config.gpu.probe}, {services}")
    if config.simulated:
        report.line("Note", "the card and the LLM are simulated")


def _installations(config: Config) -> Iterator[Path]:
    """Of ComfyUI, each with a PyTorch of its own. A simulation must not wake up a real one."""
    for entry in () if config.dry_run else config.backends:
        if entry.enabled and entry.kind == ComfyUi.kind:
            with contextlib.suppress(ValidationError):  # the orchestrator explains that in a moment
                yield ComfyUiOptions.model_validate(entry.options).directory


async def _ask_pytorch(directory: Path, log_dir: Path, report: Report, cancel: CancelToken) -> None:
    """What it sees, by itself: ComfyUI may not even get that far, or may not be started at all.

    An LLM may still be loaded now. PyTorch puts nothing on the card before there is something to calculate
    (measured for ROCm, next to a loaded LLM; read in its source for CUDA)."""
    python = directory / "venv/bin/python"
    if not python.is_file():
        report.line("PyTorch", f"is not installed in {directory}")
        return
    _tell("asking PyTorch what it sees, which can take a minute the first time\n")
    name = new_job_id()
    log_file = log_dir / f"{name}.pytorch.log"
    process = SupervisedProcess(
        [str(python), "-c", _QUESTION],
        owner=name,
        log_file=log_file,
        env={"HOME": str(directory / "home")},
        cwd=directory,
    )

    def too_slow() -> OrchestratorError:
        return OrchestratorError(ErrorCode.BACKEND_START_TIMEOUT, f"nothing within {_PYTORCH_S:g} s")

    try:
        await process.start()
        how = await bounded(
            process.exit_description(), timeout_s=_PYTORCH_S, on_timeout=too_slow, cancel=cancel
        )
    except JobCancelled:
        raise
    except OrchestratorError as exc:
        how = exc.message
    finally:
        with contextlib.suppress(OrchestratorError):  # what hangs in a driver cannot even be killed
            await bounded(process.stop(), timeout_s=_KILL_S, on_timeout=too_slow)
    said = _end_of(log_file)
    answer = next((line for line in said if line.startswith(_ANSWER)), "")
    report.line("PyTorch", answer.removeprefix(_ANSWER) or f"no answer, {how.partition(LAST_WORDS)[0]}")
    report.quote(line for line in said if line != answer)


async def _paint(
    config: Config, params: dict[str, str], backend: str | None, report: Report, cancel: CancelToken
) -> bool:
    orchestrator = Orchestrator(config, gpu=await find_gpu(config, cancel))
    is_clean = True
    try:
        await orchestrator.start()
        cancel.raise_if_cancelled()
        card = await orchestrator.resources.measure(details=True)
        driver = f", driver {card.driver}" if card.driver else ""
        report.line("Card", f"{card.name}, {card.gpu_id}{driver}")
        report.line("VRAM", f"{card.total_mib} MiB, {card.free_mib} MiB of it free")
        report.line("Sensors", f"{json.dumps(card.telemetry)}, {len(card.processes)} programs listed")
        cancel.raise_if_cancelled()
        job = await orchestrator.submit_job(Capability.IMAGE_GENERATE, _PICTURE | params, backend)
        options = next((b.options for b in config.backends if b.name == job.backend), {})
        report.line("Backend", f"{job.backend} {json.dumps(logs.redact(options), ensure_ascii=False)}")
        asked = {name: value for name, value in job.params.items() if name != "prompt" and value is not None}
        report.line("Wanted", ", ".join(f"{name} {value}" for name, value in asked.items()))
        usage = _Usage(orchestrator.resources)
        helpers = [
            asyncio.create_task(usage.watch(job)),
            asyncio.create_task(_cancel_on_request(orchestrator, job, cancel)),
        ]
        try:
            await _follow(orchestrator, job, report)
        finally:
            for helper in helpers:
                helper.cancel()
        await _describe_the_result(job, report)
        report.line("VRAM", f"{card.used_mib} MiB used before, {usage.vram}, {await usage.now()} after")
        report.line("RAM", usage.ram)
        if config.services:
            report.line("LLM", job.llm)
        logs_of_job = sorted(paths_for(config).log_dir.glob(f"{job.id}.*.log"))
        log = [line for file in logs_of_job for line in _end_of(file)]
        if job.error:
            report.error(OrchestratorError.from_dict(job.error), log)
        if log:
            report.write("\nThe end of the log:\n")
            report.quote(log)
    finally:
        if not await orchestrator.close():
            is_clean = False
            report.line(
                "Warning", "the LLM is not back yet, the next start of the orchestrator finishes that"
            )
    return is_clean and job.state is JobState.SUCCEEDED


async def _cancel_on_request(orchestrator: Orchestrator, job: Job, cancel: CancelToken) -> None:
    await cancel.wait()
    orchestrator.scheduler.cancel(job.id, cancel.reason)


async def _follow(orchestrator: Orchestrator, job: Job, report: Report) -> None:
    """Writes down every step when it begins."""
    began, stage = time.monotonic(), ""
    report.write("\n")
    while True:
        if job.stage != stage:
            stage = job.stage
            report.write(f"{time.monotonic() - began:8.1f} s  {stage}\n")
        if job.state.is_final:
            report.write("\n")
            return
        await orchestrator.scheduler.wait(job.id, timeout_s=_LONGEST_STEP_S, revision=job.revision)


async def _describe_the_result(job: Job, report: Report) -> None:
    report.line("Result", job.state + (", simulated" if job.simulated else ""))
    for picture in job.artifacts:
        copy = report.path.with_suffix(".png")
        size = f"{picture.details.get('width')} x {picture.details.get('height')}, {picture.bytes} bytes"
        try:
            await on_disk(partial(shutil.copyfile, picture.path, copy), "the picture was not copied")
        except (OSError, OrchestratorError) as exc:
            with contextlib.suppress(OSError):
                copy.unlink()  # half a picture
            report.line("Picture", f"{size}, only in {picture.path}")
            report.line("Warning", f"it could not be copied to here: {exc}")
        else:
            report.line("Picture", f"{size}, in {copy.name}")
    report.line("Seconds", f"{job.public().get('ran_s')}")
    for warning in job.warnings:
        report.line("Warning", warning)


class _Usage:
    """Of the memory while the backend runs, as far as looking at it four times a second shows it."""

    def __init__(self, resources: ResourceManager) -> None:
        self._resources = resources
        self._memory = ProcMeminfo()
        self._vram: list[int] = []
        self._free_ram: list[int] = []
        self._swap: list[int] = []
        self._problems: list[str] = []

    async def watch(self, job: Job) -> None:
        while True:
            if job.stage in _AT_WORK:  # before that, the card may still hold the LLM
                memory = self._memory.read()
                self._free_ram.append(memory.available_mib)
                self._swap.append(memory.swap_total_mib - memory.swap_free_mib)
                if not self._resources.gpu.takes_vram:
                    await self._look_at_the_card()
            await asyncio.sleep(_WATCH_S)

    async def _look_at_the_card(self) -> None:
        try:
            self._vram.append((await self._resources.measure()).used_mib)
        except OrchestratorError as exc:
            self._problems.append(exc.message)

    async def now(self) -> str:
        try:
            return f"{(await self._resources.measure()).used_mib} MiB"
        except OrchestratorError as exc:
            return f"no answer ({exc.message})"

    @property
    def vram(self) -> str:
        most = f"{max(self._vram)} MiB at most" if self._vram else "not measured meanwhile"
        if not self._problems:
            return most
        return f"{most} ({len(self._problems)} times without an answer: {self._problems[-1]})"

    @property
    def ram(self) -> str:
        if not self._free_ram:
            return "not measured, because the backend was not started"
        return f"{min(self._free_ram)} MiB free at least, {max(self._swap)} MiB of swap used at most"


def _end_of(file: Path) -> list[str]:
    """Without its first line if that is cut, because half a name would not be recognised."""
    try:
        with file.open("rb") as log:
            begin = max(0, log.seek(0, os.SEEK_END) - _LOG_BYTES)
            log.seek(begin)
            text = log.read(_LOG_BYTES).decode("utf-8", "replace")
    except OSError:
        return []
    lines = _ESCAPES.sub("", text).splitlines()[1 if begin else 0 :]
    return [line.rstrip() for line in lines if line.strip()][-_LOG_LINES:]
