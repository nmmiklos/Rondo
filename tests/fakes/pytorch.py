"""A stand-in for PyTorch, in a Python of its own as the installation of ComfyUI has one.

It says what the file next to it tells it to, which a test may change at any time, writes down which
process was asked, and never touches a GPU. ``install`` makes the Python that has it."""

import ctypes
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

MIB = 1024 * 1024
RX_9070_XT = {
    "total": 16304 * MIB,
    "free": 16228 * MIB,
    "name": "AMD Radeon RX 9070 XT",
    "version": "2.15.0+rocm10.2.0",
}
"""What the real one said on that card when nothing else used it."""


@dataclass
class PyTorch:
    python: Path
    _says: Path
    _probes: list = field(default_factory=list)

    def probe(self):
        from local_ai_orchestrator.resources.probe import TorchGpuProbe  # not there for the stand-in itself

        self._probes.append(TorchGpuProbe(self.python))
        return self._probes[-1]

    def close(self):
        for probe in self._probes:
            probe.close()

    def say(self, **changes):
        """From the next question on. ``None`` takes something back."""
        now = json.loads(self._says.read_text()) | changes
        new = self._says.with_suffix(".new")
        new.write_text(json.dumps({key: value for key, value in now.items() if value is not None}))
        new.replace(self._says)  # whoever reads it meanwhile gets the old one or the new one

    @property
    def asked(self):
        """The processes that have asked the card, and their parents."""
        return [tuple(numbers) for numbers in self._written("asked")]

    @property
    def loaded(self):
        """The processes that have loaded it, which takes the real one a second or more."""
        return [pid for (pid,) in self._written("loaded")]

    def _written(self, name):
        file = self._says.with_name(name)
        lines = file.read_text().splitlines() if file.exists() else []
        return [[int(number) for number in line.split()] for line in lines]


def install(root, **says):
    """A virtual environment made by hand, so that it costs no time: the real Python, and one module."""
    real = Path(sys.executable).resolve()
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    packages = root / "lib" / version / "site-packages"
    packages.mkdir(parents=True)
    (root / "bin").mkdir()
    (root / "bin/python").symlink_to(real)
    (root / "pyvenv.cfg").write_text(f"home = {real.parent}\n")
    (packages / "torch.py").symlink_to(Path(__file__))
    (packages / "torch.json").write_text(json.dumps(RX_9070_XT | says))
    return PyTorch(root / "bin/python", packages / "torch.json")


def alive(pid):
    """A process that has ended is not alive any more, neither while it waits for its parent to notice (Z)
    nor in the moment after that (X)."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in "ZX"
    except OSError:
        return False


def gone(*pids, within_s=20.0):
    ends_at = time.monotonic() + within_s
    while any(alive(pid) for pid in pids):
        if time.monotonic() > ends_at:
            return False
        time.sleep(0.01)
    return True


if __name__ == "torch":
    _HERE = Path(__file__).parent  # of the link, not of this file

    def _says():
        return json.loads((_HERE / "torch.json").read_text())

    def _talk(text):
        """As libraries do: on every way out, and without an end of the line."""
        for way_out in (1, 2):
            os.write(way_out, text.encode())

    def _hang(how):
        """Until the test says otherwise. A library that is being loaded lets no other thread run."""
        if _says().get(how) == "deaf":
            ctypes.PyDLL(None).sleep(60)
        while _says().get(how):
            time.sleep(0.01)

    _first = _says()
    with (_HERE / "loaded").open("a") as _file:
        _file.write(f"{os.getpid()}\n")
    _talk(_first.get("import_says", ""))
    _hang("import_hangs")
    if "import_dies_of" in _first:
        os.kill(os.getpid(), _first["import_dies_of"])
    if "import_exits_with" in _first:
        sys.exit(_first["import_exits_with"])
    if "import_fails" in _first:
        raise ImportError(_first["import_fails"])
    __version__ = _first["version"]

    class cuda:
        @staticmethod
        def mem_get_info(device=None):
            now = _says()
            with (_HERE / "asked").open("a") as file:
                file.write(f"{os.getpid()} {os.getppid()}\n")
            _talk(now.get("says", ""))
            time.sleep(now.get("takes_s", 0))
            _hang("hangs")
            if "dies_of" in now:
                os.kill(os.getpid(), now["dies_of"])
            if "fails" in now:
                raise RuntimeError(now["fails"])
            return now.get("gives") or (now["free"], now["total"])

        @staticmethod
        def get_device_name(device=None):
            return _says()["name"]
