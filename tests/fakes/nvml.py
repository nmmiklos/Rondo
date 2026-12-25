"""A stand-in for NVML, the library of the NVIDIA driver, made of real C functions.

Names, types and order of the arguments follow NVIDIA's header ``nvml.h`` and not the probe, so that
a mistake in the probe shows. ``codes`` lets a function answer with an error, ``hangs`` lets it
answer only when an event is set, and ``del driver.nvml...`` makes a driver that does not have it.
"""

import threading
from ctypes import (
    CFUNCTYPE,
    Structure,
    addressof,
    byref,
    c_char,
    c_int,
    c_uint,
    c_ulonglong,
    c_void_p,
    create_string_buffer,
    memmove,
    sizeof,
)
from dataclasses import dataclass
from functools import partial

MIB = 1024 * 1024
PCI = "0000:01:00.0"
UNINITIALIZED, INVALID_ARGUMENT, NOT_SUPPORTED, NO_PERMISSION, INSUFFICIENT_SIZE = 1, 2, 3, 4, 7
DRIVER_NOT_LOADED, GPU_IS_LOST, VERSION_MISMATCH = 9, 15, 18
NOT_AVAILABLE = -1
_TEXTS = {
    UNINITIALIZED: "Uninitialized",
    INVALID_ARGUMENT: "Invalid Argument",
    NOT_SUPPORTED: "Not Supported",
    NO_PERMISSION: "Insufficient Permissions",
    INSUFFICIENT_SIZE: "Insufficient Size",
    DRIVER_NOT_LOADED: "Driver Not Loaded",
    GPU_IS_LOST: "GPU is lost",
    VERSION_MISMATCH: "Driver/library version mismatch",
}
ON_WSL2 = dict.fromkeys(
    (
        "nvmlDeviceGetUtilizationRates",
        "nvmlDeviceGetFanSpeed",
        "nvmlDeviceGetPowerUsage",
        "nvmlDeviceGetComputeRunningProcesses_v3",
        "nvmlDeviceGetGraphicsRunningProcesses_v3",
    ),
    NOT_SUPPORTED,
)
"""NVIDIA's guide for WSL names the first one and the list of processes. The others are assumed."""


class Memory(Structure):
    _fields_ = [("total", c_ulonglong), ("free", c_ulonglong), ("used", c_ulonglong)]


class PciInfo(Structure):
    _fields_ = [
        ("busIdLegacy", c_char * 16),
        *((name, c_uint) for name in ("domain", "bus", "device", "pciDeviceId", "pciSubSystemId")),
        ("busId", c_char * 32),
    ]


class ProcessInfo(Structure):
    _fields_ = [
        ("pid", c_uint),
        ("usedGpuMemory", c_ulonglong),
        ("gpuInstanceId", c_uint),
        ("computeInstanceId", c_uint),
    ]


@dataclass
class Card:
    pci: str = PCI
    name: str = "NVIDIA GeForce RTX 3050 Ti Laptop GPU"
    total: int = 4096 * MIB
    used: int = 300 * MIB
    free: int | None = None
    busy_percent: int = 3
    gpu_c: int = 45
    fan_percent: int = 30
    power_mw: int = 14_480
    compute: tuple[tuple[int, int], ...] = ()
    graphics: tuple[tuple[int, int], ...] = ()


class FakeNvml:
    def __init__(self, *cards: Card, driver: str = "595.97") -> None:
        self.cards = list(cards)
        self.driver = driver
        self.codes: dict[str, int] = {}
        self.hangs: dict[str, threading.Event] = {}
        self.calls: list[str] = []
        self.sessions = 0
        self._started = 0
        self._texts = {code: create_string_buffer(text.encode()) for code, text in _TEXTS.items()}
        self._unknown = create_string_buffer(b"Unknown Error")
        text = (c_void_p, c_uint)
        numbers = c_void_p
        for name, types, answer in (
            ("nvmlInit_v2", (), self._init),
            ("nvmlShutdown", (), self._shutdown),
            ("nvmlSystemGetDriverVersion", text, lambda to, size: self._put_text(to, size, self.driver)),
            ("nvmlDeviceGetCount_v2", (numbers,), lambda to: _put(to, c_uint(len(self.cards)))),
            ("nvmlDeviceGetHandleByIndex_v2", (c_uint, c_void_p), self._handle),
            ("nvmlDeviceGetPciInfo_v3", (c_void_p, c_void_p), self._of_card(_pci_info)),
            ("nvmlDeviceGetMemoryInfo", (c_void_p, c_void_p), self._of_card(_memory)),
            ("nvmlDeviceGetName", (c_void_p, *text), self._name),
            ("nvmlDeviceGetUtilizationRates", (c_void_p, numbers), self._of_card(_utilization)),
            ("nvmlDeviceGetTemperature", (c_void_p, c_int, numbers), self._temperature),
            ("nvmlDeviceGetFanSpeed", (c_void_p, numbers), self._of_card(lambda c: c_uint(c.fan_percent))),
            ("nvmlDeviceGetPowerUsage", (c_void_p, numbers), self._of_card(lambda c: c_uint(c.power_mw))),
            *(
                (f"nvmlDeviceGet{kind}RunningProcesses_v3", (c_void_p, numbers, c_void_p), self._list(kind))
                for kind in ("Compute", "Graphics")
            ),
        ):
            setattr(self, name, CFUNCTYPE(c_int, *types)(partial(self._call, name, answer)))
        # A C function that Python has made cannot return a text, but the address of one.
        self.nvmlErrorString = CFUNCTYPE(c_void_p, c_int)(
            lambda code: addressof(self._texts.get(code, self._unknown))
        )

    def start_anew(self) -> None:
        """As after an update of the driver: sessions and handles from before are worth nothing."""
        self.sessions = 0
        self._started += 1

    def _call(self, name, answer, *arguments) -> int:
        self.calls.append(name)
        if goes_on := self.hangs.get(name):
            goes_on.wait(60)
        if name in self.codes:
            return self.codes[name]
        if not self.sessions and name != "nvmlInit_v2":
            return UNINITIALIZED
        return answer(*arguments) or 0

    def _init(self) -> None:
        self.sessions += 1

    def _shutdown(self) -> None:
        self.sessions -= 1

    @staticmethod
    def _put_text(to, size, text) -> int | None:
        if size <= len(text.encode()):
            return INSUFFICIENT_SIZE
        return _put(to, create_string_buffer(text.encode()))

    def _handle(self, index, to) -> int | None:
        if index >= len(self.cards):
            return INVALID_ARGUMENT
        if self.cards[index].name in self.codes:
            return self.codes[self.cards[index].name]
        return _put(to, c_void_p(self._started * 100 + index + 1))

    def _card(self, handle) -> Card | None:
        started, number = divmod(handle or 0, 100)
        return self.cards[number - 1] if started == self._started and 0 < number <= len(self.cards) else None

    def _of_card(self, value):
        def answer(handle, to) -> int | None:
            card = self._card(handle)
            return INVALID_ARGUMENT if card is None else _put(to, value(card))

        return answer

    def _name(self, handle, to, size) -> int | None:
        card = self._card(handle)
        return INVALID_ARGUMENT if card is None else self._put_text(to, size, card.name)

    def _temperature(self, handle, sensor, to) -> int | None:
        return INVALID_ARGUMENT if sensor else self._of_card(lambda c: c_uint(c.gpu_c))(handle, to)

    def _list(self, kind):
        def answer(handle, count, to) -> int | None:
            card = self._card(handle)
            if card is None:
                return INVALID_ARGUMENT
            found = getattr(card, kind.lower())
            room = c_uint.from_address(count).value
            _put(count, c_uint(len(found)))
            if room < len(found):
                return INSUFFICIENT_SIZE
            none = 2**32 - 1
            return _put(to, (ProcessInfo * len(found))(*((pid, used, none, none) for pid, used in found)))

        return answer


def _put(to, value) -> None:
    memmove(to, byref(value), sizeof(value))


def _pci_info(card: Card) -> PciInfo:
    domain, bus, rest = card.pci.split(":")
    device = rest.split(".")[0]
    return PciInfo(
        f"{card.pci}".encode(),
        int(domain, 16),
        int(bus, 16),
        int(device, 16),
        0x25A010DE,
        0,
        f"{domain.zfill(8)}:{bus}:{device}.0".upper().encode(),
    )


def _memory(card: Card) -> Memory:
    free = card.total - card.used if card.free is None else card.free
    return Memory(card.total, free, card.used)


def _utilization(card: Card):
    return (c_uint * 2)(card.busy_percent, 99)
