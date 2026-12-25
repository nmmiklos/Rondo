"""Read-only views of GPU memory and host memory.

The rest of the orchestrator only sees the ``GpuProbe`` protocol, so every test and the
dry-run mode use ``MockGpu`` and no real hardware.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import select
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Protocol

from local_ai_orchestrator.errors import ErrorCode, OrchestratorError

MIB = 1024 * 1024
AMD_VENDOR = "0x1002"
_LONGEST_TURN_S = 8.0  # less than anybody waits for a measurement


@dataclass(frozen=True)
class GpuProcess:
    pid: int
    name: str
    vram_mib: int

    def to_dict(self) -> dict[str, Any]:
        return {"pid": self.pid, "name": self.name, "vram_mib": self.vram_mib}


@dataclass(frozen=True)
class GpuSnapshot:
    gpu_id: str
    name: str
    total_mib: int
    used_mib: int
    simulated: bool
    processes: tuple[GpuProcess, ...] = ()
    telemetry: dict[str, float] = field(default_factory=dict)
    driver: str = ""
    """Its version, if it has one of its own and not that of the kernel."""

    @property
    def free_mib(self) -> int:
        return max(0, self.total_mib - self.used_mib)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_id": self.gpu_id,
            "name": self.name,
            "total_mib": self.total_mib,
            "used_mib": self.used_mib,
            "free_mib": self.free_mib,
            "processes": [p.to_dict() for p in self.processes],
            "telemetry": self.telemetry,
            "simulated": self.simulated,
            **({"driver": self.driver} if self.driver else {}),
        }


class GpuProbe(Protocol):
    gpu_id: str
    simulated: bool
    takes_vram: bool = False
    """Whether asking takes some of the memory itself for a moment. Then nobody asks out of
    curiosity while a job may need all there is."""

    def snapshot(self, *, details: bool = False) -> GpuSnapshot:
        """Current memory use. ``details`` adds who uses it and what the sensors say, which costs
        more. May block for as long as the driver does, so it is called in a thread."""
        ...

    def close(self) -> None:
        """Ends what the probe has started. It can be asked again nevertheless."""
        return


@contextlib.contextmanager
def _turn(lock: threading.Lock, whom: str) -> Iterator[None]:
    """The threads that measure are few. A driver that hangs keeps one of them, but not those that
    come after it as well."""
    if not lock.acquire(timeout=_LONGEST_TURN_S):
        raise OrchestratorError(
            ErrorCode.GPU_PROBE_FAILED, f"{whom} is still busy with an earlier question", retryable=True
        )
    try:
        yield
    finally:
        lock.release()


class AmdGpuProbe(GpuProbe):
    """AMD GPUs through sysfs. Needs no root, no ROCm libraries and no subprocess."""

    simulated = False

    def __init__(
        self,
        pci_address: str | None = None,
        *,
        sys_root: Path = Path("/sys"),
        proc_root: Path = Path("/proc"),
    ) -> None:
        self._sys = sys_root
        self._proc = proc_root
        self._device, self._pci = self._find(pci_address)
        self.gpu_id = f"amdgpu-{self._pci}"

    def _find(self, wanted: str | None) -> tuple[Path, str]:
        candidates: list[tuple[int, Path, str]] = []
        for card in sorted((self._sys / "class/drm").glob("card*")):
            device = card / "device"
            if "-" in card.name or _text(device / "vendor") != AMD_VENDOR:
                continue  # card1-DP-1 and the like are connectors
            total = _number(device / "mem_info_vram_total")
            address = self._pci_address(device)
            if total and address and wanted in (None, address):
                candidates.append((total, device, address))
        if not candidates:
            raise OrchestratorError(
                ErrorCode.GPU_PROBE_FAILED,
                f"no AMD GPU {wanted or ''} with readable VRAM counters under {self._sys}".replace("  ", " "),
                hint="Check gpu.pci_address, or that the amdgpu driver is loaded.",
            )
        # An integrated GPU has a small carve-out; without an explicit choice the big card is meant.
        _, device, address = max(candidates, key=lambda c: c[0])
        return device, address

    @staticmethod
    def _pci_address(device: Path) -> str | None:
        for line in (_text(device / "uevent") or "").splitlines():
            if line.startswith("PCI_SLOT_NAME="):
                return line.partition("=")[2].strip()
        return None

    def snapshot(self, *, details: bool = False) -> GpuSnapshot:
        total = _number(self._device / "mem_info_vram_total")
        used = _number(self._device / "mem_info_vram_used")
        if total is None or used is None:
            raise OrchestratorError(
                ErrorCode.GPU_PROBE_FAILED,
                f"the VRAM counters of {self.gpu_id} cannot be read",
                retryable=True,
            )
        return GpuSnapshot(
            gpu_id=self.gpu_id,
            name=f"AMD GPU {self._pci}",
            total_mib=total // MIB,
            used_mib=-(-used // MIB),
            simulated=False,
            processes=self._processes() if details else (),
            telemetry=self._telemetry() if details else {},
        )

    def _telemetry(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if (busy := _number(self._device / "gpu_busy_percent")) is not None:
            out["busy_percent"] = busy
        for hwmon in (self._device / "hwmon").glob("hwmon*"):
            for name, file, scale in (
                ("edge_c", "temp1_input", 1000),
                ("junction_c", "temp2_input", 1000),
                ("fan_rpm", "fan1_input", 1),
                ("power_w", "power1_average", 1_000_000),
            ):
                if (value := _number(hwmon / file)) is not None:
                    out[name] = round(value / scale, 1)
        return out

    def _processes(self) -> tuple[GpuProcess, ...]:
        """Who holds VRAM. Compute clients come from KFD (every user's), the rest from DRM
        fdinfo (only our own user's processes are readable). A process in both is counted once."""
        usage: dict[int, int] = {}
        kfd_gpu = self._kfd_gpu_id()
        for entry in (self._sys / "class/kfd/kfd/proc").glob("*"):
            if entry.name.isdigit() and kfd_gpu and (vram := _number(entry / f"vram_{kfd_gpu}")):
                usage[int(entry.name)] = vram
        for entry in self._proc.glob("[0-9]*"):
            pid = int(entry.name)
            usage[pid] = max(usage.get(pid, 0), self._fdinfo_vram(entry))
        found = [GpuProcess(pid, self._name(pid), vram // MIB) for pid, vram in usage.items() if vram >= MIB]
        return tuple(sorted(found, key=lambda p: -p.vram_mib))

    def _kfd_gpu_id(self) -> str | None:
        domain, bus, rest = self._pci.split(":")
        slot, function = rest.split(".")
        location = (int(bus, 16) << 8) | (int(slot, 16) << 3) | int(function, 16)
        for node in (self._sys / "class/kfd/kfd/topology/nodes").glob("*"):
            properties = dict(
                line.split(maxsplit=1)
                for line in (_text(node / "properties") or "").splitlines()
                if " " in line
            )
            if properties.get("location_id") == str(location) and properties.get("domain", "0") == str(
                int(domain, 16)
            ):
                return _text(node / "gpu_id")
        return None

    def _fdinfo_vram(self, process: Path) -> int:
        clients: dict[str, int] = {}
        for text in _fdinfo_texts(process / "fdinfo"):
            fields = dict(
                (key.strip(), value.strip())
                for key, _, value in (line.partition(":") for line in text.splitlines())
            )
            if fields.get("drm-pdev") != self._pci:
                continue
            amount, _, unit = fields.get("drm-memory-vram", "0").partition(" ")
            scale = {"": 1, "KiB": 1024, "MiB": MIB}.get(unit.strip(), 0)
            if amount.isdigit():
                clients[fields.get("drm-client-id", "?")] = int(amount) * scale
        return sum(clients.values())

    def _name(self, pid: int) -> str:
        return _text(self._proc / str(pid) / "comm") or "?"


_NVML = ("/usr/lib/wsl/lib/libnvidia-ml.so.1", "libnvidia-ml.so.1")
"""Under WSL2 the library belongs to the driver of Windows and lies in the first place. A second one
would come from a driver for Linux, which does not work there."""
_NVML_HINT = (
    "Does nvidia-smi work? Under WSL2 the driver is the one of Windows: update it there, then run "
    "'wsl --update' and 'wsl --shutdown' in Windows. No driver may be installed inside WSL2."
)
_NVML_START_S = 30.0
_MOST_PROCESSES = 256
_NO_NUMBER, _NO_AMOUNT = 2**32 - 1, 2**64 - 1  # NVML_VALUE_NOT_AVAILABLE, in the two sizes that are used


class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _NvmlPciInfo(ctypes.Structure):
    _fields_ = [
        ("bus_id_legacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("pci_device_id", ctypes.c_uint),
        ("pci_subsystem_id", ctypes.c_uint),
        ("bus_id", ctypes.c_char * 32),
    ]


class _NvmlProcess(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("used", ctypes.c_ulonglong),
        ("gpu_instance", ctypes.c_uint),
        ("compute_instance", ctypes.c_uint),
    ]


class _Nvml:
    """A session with the driver. Of its library only those functions are called that look at something."""

    def __init__(self) -> None:
        self._library = _nvml_library()
        self.ask("nvmlInit_v2")
        self._is_open = True

    def close(self) -> None:
        if self._is_open:
            self._is_open = False
            with contextlib.suppress(OrchestratorError):
                self.ask("nvmlShutdown")

    def ask(self, function: str, *arguments: Any) -> None:
        """The answer is in the arguments afterwards. Raises if there is none."""
        try:
            if not (code := getattr(self._library, function)(*arguments)):
                return
            in_words = self._library.nvmlErrorString
            in_words.restype = ctypes.c_char_p
            why = (in_words(code) or b"").decode("utf-8", "replace") or f"error {code}"
        except AttributeError:
            why = "it does not have this function"
        raise OrchestratorError(
            ErrorCode.GPU_PROBE_FAILED,
            f"the NVIDIA driver has no answer to {function}: {why}",
            hint=_NVML_HINT,
            retryable=True,
        )

    def text(self, function: str, *arguments: Any) -> str:
        buffer = ctypes.create_string_buffer(96)  # the header promises that nothing asked for here is longer
        self.ask(function, *arguments, buffer, ctypes.c_uint(len(buffer)))
        return buffer.value.decode("utf-8", "replace")


@dataclass(frozen=True)
class _NvidiaCard:
    nvml: _Nvml
    handle: ctypes.c_void_p
    address: str
    name: str
    driver: str

    def memory(self) -> tuple[int, int]:
        """Total and used. What the driver keeps for itself is not free either, so it counts as used."""
        memory = _NvmlMemory()
        self.nvml.ask("nvmlDeviceGetMemoryInfo", self.handle, ctypes.byref(memory))
        if not memory.total:
            raise OrchestratorError(
                ErrorCode.GPU_PROBE_FAILED, f"{self.name} says that it has no memory", retryable=True
            )
        return memory.total, max(memory.used, memory.total - memory.free)


class NvidiaGpuProbe(GpuProbe):
    """NVIDIA GPUs through NVML, the library of the driver that nvidia-smi uses as well.

    Not by running nvidia-smi: what that prints may change with every driver, and if nobody else
    uses the card the driver starts it for each program that asks and stops it again, which can take
    seconds (all of this is in NVIDIA's documentation). So there is one session, and it stays open.

    Not started on an NVIDIA card yet.
    """

    simulated = False

    def __init__(self, pci_address: str | None = None, *, proc_root: Path = Path("/proc")) -> None:
        self._proc = proc_root
        self._one_at_a_time = threading.Lock()  # nobody may renew the session while another one uses it
        self._card = _in_time(partial(self._open, pci_address))
        self.gpu_id = f"nvidia-{self._card.address}"

    @staticmethod
    def _open(wanted: str | None) -> _NvidiaCard:
        nvml = _Nvml()
        try:
            return _nvidia_card(nvml, wanted)
        except BaseException:
            nvml.close()
            raise

    def snapshot(self, *, details: bool = False) -> GpuSnapshot:
        with _turn(self._one_at_a_time, "the NVIDIA driver"):
            try:
                total, used = self._card.memory()
            except OrchestratorError:
                # Perhaps only the session is broken: the driver was started anew, or the computer slept.
                self._card.nvml.close()
                self._card = self._open(self._card.address)
                total, used = self._card.memory()
            return GpuSnapshot(
                gpu_id=self.gpu_id,
                name=self._card.name,
                total_mib=total // MIB,
                used_mib=-(-used // MIB),
                simulated=False,
                processes=self._processes() if details else (),
                telemetry=self._telemetry() if details else {},
                driver=self._card.driver,
            )

    def _telemetry(self) -> dict[str, float]:
        """Whatever there is. The card of a notebook may have no fan of its own, and WSL2 does not say
        everything (NVIDIA names the utilisation)."""
        out: dict[str, float] = {}
        for name, function, arguments, scale in (
            ("busy_percent", "nvmlDeviceGetUtilizationRates", (), 1),
            ("gpu_c", "nvmlDeviceGetTemperature", (0,), 1),
            ("fan_percent", "nvmlDeviceGetFanSpeed", (), 1),
            ("power_w", "nvmlDeviceGetPowerUsage", (), 1000),
        ):
            answer = (ctypes.c_uint * 2)()  # only the utilisation has two parts, and the first one is meant
            with contextlib.suppress(OrchestratorError):
                self._card.nvml.ask(function, self._card.handle, *arguments, ctypes.byref(answer))
                if answer[0] != _NO_NUMBER:
                    out[name] = round(answer[0] / scale, 1)
        return out

    def _processes(self) -> tuple[GpuProcess, ...]:
        """Under WSL2 there is no such list, and with a driver for Windows only the system itself knows
        the amounts."""
        usage: dict[int, int] = {}
        for kind in ("Compute", "Graphics"):
            count, found = ctypes.c_uint(_MOST_PROCESSES), (_NvmlProcess * _MOST_PROCESSES)()
            with contextlib.suppress(OrchestratorError):
                function = f"nvmlDeviceGet{kind}RunningProcesses_v3"
                self._card.nvml.ask(function, self._card.handle, ctypes.byref(count), found)
                for process in found[: count.value]:
                    if process.used != _NO_AMOUNT:  # a process in both lists is counted once
                        usage[process.pid] = max(usage.get(process.pid, 0), process.used)
        users = [
            GpuProcess(pid, _text(self._proc / str(pid) / "comm") or "?", used // MIB)
            for pid, used in usage.items()
            if used >= MIB
        ]
        return tuple(sorted(users, key=lambda p: -p.vram_mib))


def _nvidia_card(nvml: _Nvml, wanted: str | None) -> _NvidiaCard:
    """The one at this address, or the one with the most memory. Of equal ones it is always the same,
    although the driver may count them in another order after a restart."""
    driver, count = nvml.text("nvmlSystemGetDriverVersion"), ctypes.c_uint()
    nvml.ask("nvmlDeviceGetCount_v2", ctypes.byref(count))
    cards: list[tuple[int, str, _NvidiaCard]] = []
    problems: list[str] = []
    for index in range(count.value):
        handle, pci = ctypes.c_void_p(), _NvmlPciInfo()
        try:
            nvml.ask("nvmlDeviceGetHandleByIndex_v2", ctypes.c_uint(index), ctypes.byref(handle))
            nvml.ask("nvmlDeviceGetPciInfo_v3", handle, ctypes.byref(pci))
            address = f"{pci.domain:04x}:{pci.bus:02x}:{pci.device:02x}.0"
            card = _NvidiaCard(nvml, handle, address, nvml.text("nvmlDeviceGetName", handle), driver)
            cards.append((-card.memory()[0], address, card))
        except OrchestratorError as exc:  # says nothing about the other cards
            problems.append(exc.message)
    usable = [card for card in cards if wanted in (None, card[1])]
    if usable:
        return min(usable, key=lambda c: c[:2])[2]
    others = [f"{card.name} is at {address}" for _, address, card in sorted(cards, key=lambda c: c[1])]
    raise OrchestratorError(
        ErrorCode.GPU_PROBE_FAILED,
        "; ".join([f"no NVIDIA GPU {wanted or ''} can be used".replace("  ", " "), *others, *problems]),
        hint="Check gpu.pci_address, or leave it out." if others else _NVML_HINT,
        retryable=bool(problems),
    )


def _nvml_library() -> Any:
    reasons = []
    for name in _NVML:
        try:
            return ctypes.CDLL(name)
        except OSError as exc:
            reasons.append(str(exc))
    raise OrchestratorError(
        ErrorCode.GPU_PROBE_FAILED,
        f"the library of the NVIDIA driver cannot be loaded: {'; '.join(reasons)}",
        hint=_NVML_HINT,
    )


def _in_time[T](work: Callable[[], T]) -> T:
    """For the start, when nobody else looks after the time. A driver that hangs keeps the thread, and
    nobody waits for that one at the end."""
    result: Future[T] = Future()

    def run() -> None:
        try:
            result.set_result(work())
        except BaseException as exc:  # noqa: BLE001 - whoever waits for the result gets it
            result.set_exception(exc)

    threading.Thread(target=run, name="nvml", daemon=True).start()
    try:
        return result.result(_NVML_START_S)
    except TimeoutError:
        raise OrchestratorError(
            ErrorCode.GPU_PROBE_FAILED,
            f"the NVIDIA driver did not answer within {_NVML_START_S:g} s",
            hint=_NVML_HINT,
            retryable=True,
        ) from None


_TORCH_ASKS = """\
import ctypes, json, os, select, signal, sys

system, me, answers = ctypes.CDLL(None), os.getpid(), os.dup(1)
os.dup2(2, 1)  # libraries like to talk, and what they say is no answer


def ends_with(parent):
    system.prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG
    return os.getppid() == parent


def attempt(work):
    try:
        return work()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"[:500]}


def load():
    global torch
    import torch

    return {"torch": torch.__version__}


def ask():
    free, total = torch.cuda.mem_get_info(0)
    return {"free": free, "total": total, "name": torch.cuda.get_device_name(0), "torch": torch.__version__}


def in_a_child(work):
    ours, its = os.pipe()
    child = os.fork()
    if not child:
        if ends_with(me):
            os.write(its, json.dumps(attempt(work)).encode())
        os._exit(0)
    os.close(its)
    answer = os.read(ours, 65536)
    os.close(ours)
    code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
    if not answer:
        end = f"signal {-code}" if code < 0 else f"exit code {code}"
        answer = json.dumps({"error": f"asking the driver ended with {end}"}).encode()
    return answer


if ends_with(int(sys.argv[2])):
    loaded = attempt(load)
else:
    loaded = {"error": "another program has started it, gpu.python has to name the Python itself"}
os.write(answers, json.dumps(loaded).encode())
while "error" not in loaded and select.select([0], [], [], float(sys.argv[1]))[0] and os.read(0, 1):
    os.write(answers, in_a_child(ask))
"""
"""Runs in the Python of ComfyUI. It says once whether PyTorch is there, and then gives one answer to each
byte on its input. That comes when the child that has asked is gone, and with it all that it held on the
card. It ends when nobody has asked for the time that it is given. Linux ends it with the orchestrator, also
while a library is being loaded or a driver hangs, when no code in here could do that."""
_TORCH_INHERITED = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TMPDIR", "XDG_RUNTIME_DIR")
"""What a backend gets as well, so that both see the same cards."""
_TORCH_START_S = 60.0  # the libraries of PyTorch are some gigabytes, and may have to come from the disk
_TORCH_ANSWER_S = 8.0  # less than anybody waits for a measurement, so that the thread comes back
_TORCH_IDLE_S = 1800.0  # longer than a job, which asks before and after it
_TORCH_END_S = 2.0  # what hangs in a driver cannot even be killed
_TORCH_HINT = (
    "gpu.python has to be a Python with PyTorch, by default the one that scripts/install-comfyui.sh "
    "has installed. Does ComfyUI itself start?"
)


class _Gone(Exception):
    """PyTorch has ended instead of answering. The message is how."""


class _PyTorch:
    """The process that has PyTorch ready."""

    def __init__(self, python: Path) -> None:
        started: Future[subprocess.Popen[bytes]] = Future()
        threading.Thread(target=self._keep, args=(python, started), name="pytorch", daemon=True).start()
        try:
            self._process = started.result()
        except OSError as exc:
            raise OrchestratorError(
                ErrorCode.GPU_PROBE_FAILED, f"{python} cannot be started: {exc.strerror}", hint=_TORCH_HINT
            ) from None
        assert self._process.stdin is not None and self._process.stdout is not None
        self._questions, self._answers = self._process.stdin, self._process.stdout
        self._loaded_by = time.monotonic() + _TORCH_START_S
        self._is_loaded = False

    @staticmethod
    def _keep(python: Path, started: Future[subprocess.Popen[bytes]]) -> None:
        """For Linux, the parent of a process is the thread that has started it, and any other thread may
        end before the orchestrator does. This one stays for as long as the process."""
        try:
            process = subprocess.Popen(
                [str(python), "-I", "-c", _TORCH_ASKS, str(_TORCH_IDLE_S), str(os.getpid())],
                bufsize=0,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env={name: value for name in _TORCH_INHERITED if (value := os.environ.get(name)) is not None},
                start_new_session=True,  # Ctrl-C in the orchestrator's terminal is not meant for it
            )
        except Exception as exc:  # noqa: BLE001 - whoever waits for the process gets it
            started.set_exception(exc)
            return
        started.set_result(process)
        with contextlib.suppress(ChildProcessError):  # somebody was faster to ask how it has ended
            os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)

    def ask(self, patience_s: float) -> dict[str, Any]:
        """``patience_s`` is for loading PyTorch, which may take long. The driver has a limit of its own."""
        if not self._is_loaded:
            loaded = self._answer(min(patience_s, self._loaded_by - time.monotonic()))
            if loaded is None and time.monotonic() < self._loaded_by:
                raise _failed("PyTorch is still being loaded")  # it stays, and the next one may find it ready
            if loaded is None:
                self.end()
                raise _failed(f"PyTorch was not loaded within {_TORCH_START_S:g} s")
            if "error" in loaded:
                self.end()
                return loaded
            self._is_loaded = True
        try:
            self._questions.write(b"?")
        except (OSError, ValueError):
            raise _Gone(self._how_it_ended()) from None
        answer = self._answer(_TORCH_ANSWER_S)
        if answer is None:
            self.end()  # with the child that waits for the driver, or the next question would wait as well
            raise _failed("the driver did not tell PyTorch in time how much memory is free")
        return answer

    def _answer(self, limit_s: float) -> dict[str, Any] | None:
        """``None`` if time is up first."""
        if self._answers.closed:
            raise _Gone(self._how_it_ended())
        if not select.select([self._answers], [], [], max(0.0, limit_s))[0]:
            return None
        if not (said := os.read(self._answers.fileno(), 65536)):
            raise _Gone(self._how_it_ended())
        with contextlib.suppress(ValueError):
            if isinstance(answer := json.loads(said), dict):
                return answer
        return {"error": f"it said {said[:200]!r}"}

    def _how_it_ended(self) -> str:
        try:
            code = self._process.wait(_TORCH_END_S)
        except subprocess.TimeoutExpired:
            return "it does not answer any more"
        end = f"signal {-code}" if code < 0 else f"exit code {code}"
        return f"it ended with {end} instead of answering"

    def end(self) -> None:
        """Its child, which is the one that has touched the card, ends with it."""
        self._process.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self._process.wait(_TORCH_END_S)
        self._questions.close()
        self._answers.close()


def _failed(why: str) -> OrchestratorError:
    return OrchestratorError(ErrorCode.GPU_PROBE_FAILED, why, hint=_TORCH_HINT, retryable=True)


class TorchGpuProbe(GpuProbe):
    """Any card that PyTorch can use, asked as ComfyUI asks: ``torch.cuda.mem_get_info``, which is
    the same call for CUDA and for ROCm, in the Python of ComfyUI. So it is always the card that
    ComfyUI takes, and what it finds free is what ComfyUI will find.

    PyTorch is too large for the orchestrator's own process, and what it has once taken on a card it
    gives back only by ending. So a process of its own has PyTorch ready, and for each question a
    child of that asks and ends. Neither stays when nobody has asked for half an hour.

    Tried on the RX 9070 XT with ROCm: there it does not count what the desktop and other graphics
    programs hold, so it finds more free than there is. ARCHITECTURE.md has the numbers. Not started
    on an NVIDIA card yet.
    """

    simulated = False
    gpu_id = "torch-0"  # the first card that PyTorch counts is the one that ComfyUI takes
    takes_vram = True  # with CUDA, for the context of the child

    def __init__(self, python: Path) -> None:
        self._python = python
        self._one_at_a_time = threading.Lock()
        self._pytorch: _PyTorch | None = None
        try:  # whoever cannot be asked now is no probe
            self._ask(_TORCH_START_S)
        except OrchestratorError:
            self.close()
            raise

    def snapshot(self, *, details: bool = False) -> GpuSnapshot:
        """Who uses the memory is not known this way, and no sensor either."""
        answer = self._ask(_TORCH_ANSWER_S)
        total, free = answer["total"], answer["free"]
        return GpuSnapshot(
            gpu_id=self.gpu_id,
            name=str(answer.get("name") or "GPU"),
            total_mib=total // MIB,
            used_mib=-(-max(0, total - free) // MIB),
            simulated=False,
            driver=f"PyTorch {answer.get('torch')}",
        )

    def close(self) -> None:
        """If a question is still open, it ends together with the orchestrator."""
        if self._one_at_a_time.acquire(timeout=_TORCH_END_S):
            if self._pytorch is not None:
                self._pytorch.end()
                self._pytorch = None
            self._one_at_a_time.release()

    def _ask(self, patience_s: float) -> dict[str, Any]:
        with _turn(self._one_at_a_time, "PyTorch"):
            answer = self._answer(patience_s)
        problem = answer.get("error")
        memory = [answer.get(name) for name in ("total", "free")]
        if problem is None and not all(type(amount) is int and amount >= 0 for amount in memory):
            problem = f"it gave {answer} for an answer"
        if problem is None and not memory[0]:
            problem = "it says that the card has no memory"
        if problem is not None:
            raise _failed(f"PyTorch of {self._python} cannot tell how much memory is free: {problem}"[:500])
        return answer

    def _answer(self, patience_s: float) -> dict[str, Any]:
        if self._pytorch is not None:
            with contextlib.suppress(_Gone):  # nobody has asked for long, or it had to be ended the last time
                return self._pytorch.ask(patience_s)
            self._pytorch.end()
        self._pytorch = _PyTorch(self._python)
        try:
            return self._pytorch.ask(patience_s)
        except _Gone as gone:
            self._pytorch.end()  # it may have closed its ways out and gone on
            return {"error": str(gone)}


def _fdinfo_texts(directory: Path) -> Iterator[str]:
    try:
        entries = list(directory.iterdir())
    except OSError:
        return  # another user's process, or one that just ended
    for entry in entries:
        text = _text(entry)
        if text and "drm-pdev" in text:
            yield text


def _text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _number(path: Path) -> int | None:
    text = _text(path)
    return int(text) if text and text.lstrip("-").isdigit() else None


class MockOutOfMemory(Exception):
    """What a real allocation failure looks like to the mock backends."""


class MockGpu(GpuProbe):
    """A pretend GPU. Mock services and backends allocate from it, so running out of
    memory happens for the same reason it would on the real card."""

    simulated = True

    def __init__(self, total_mib: int = 16304, baseline_mib: int = 300, gpu_id: str = "mock-0") -> None:
        self.gpu_id = gpu_id
        self.total_mib = total_mib
        self._allocations: dict[str, int] = {"desktop": baseline_mib}

    def allocate(self, owner: str, mib: int) -> None:
        free = self.total_mib - sum(v for k, v in self._allocations.items() if k != owner)
        if mib > free:
            raise MockOutOfMemory(f"{owner} asked for {mib} MiB, {free} MiB are free")
        self._allocations[owner] = mib

    def release(self, owner: str) -> None:
        self._allocations.pop(owner, None)

    def holds(self, owner: str) -> int:
        return self._allocations.get(owner, 0)

    def snapshot(self, *, details: bool = False) -> GpuSnapshot:
        return GpuSnapshot(
            gpu_id=self.gpu_id,
            name="Simulated GPU",
            total_mib=self.total_mib,
            used_mib=sum(self._allocations.values()),
            simulated=True,
            processes=tuple(GpuProcess(0, k, v) for k, v in list(self._allocations.items()) if v)
            if details
            else (),
        )


@dataclass(frozen=True)
class HostMemory:
    total_mib: int
    available_mib: int
    swap_total_mib: int = 0
    swap_free_mib: int = 0


class HostMemoryProbe(Protocol):
    def read(self) -> HostMemory: ...


class ProcMeminfo:
    def __init__(self, path: Path = Path("/proc/meminfo")) -> None:
        self._path = path

    def read(self) -> HostMemory:
        values: dict[str, int] = {}
        for line in (_text(self._path) or "").splitlines():
            key, _, rest = line.partition(":")
            amount = rest.split()
            if amount and amount[0].isdigit():
                values[key] = int(amount[0]) // 1024
        if "MemTotal" not in values or "MemAvailable" not in values:
            raise OrchestratorError(ErrorCode.INSUFFICIENT_RAM, f"{self._path} cannot be read")
        return HostMemory(
            values["MemTotal"], values["MemAvailable"], values.get("SwapTotal", 0), values.get("SwapFree", 0)
        )


class MockHostMemory:
    def __init__(self, total_mib: int = 32000, available_mib: int = 24000) -> None:
        self.memory = HostMemory(total_mib, available_mib)

    def read(self) -> HostMemory:
        return self.memory
