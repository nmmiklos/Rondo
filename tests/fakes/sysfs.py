"""The parts of ``/sys`` and ``/proc`` that describe an AMD GPU, as plain files."""

from pathlib import Path

MIB = 1024 * 1024
PCI = "0000:03:00.0"
KFD_ID = "22577"


class FakeSysfs:
    def __init__(self, root: Path, *, total_mib=16304, used_mib=300) -> None:
        self.root, self.sys, self.proc = root, root / "sys", root / "proc"
        self.device = self.sys / "class/drm/card1/device"
        self._write(self.device / "vendor", "0x1002")
        self._write(self.device / "uevent", f"DRIVER=amdgpu\nPCI_ID=1002:7550\nPCI_SLOT_NAME={PCI}")
        self._write(self.device / "mem_info_vram_total", total_mib * MIB)
        self._write(self.device / "gpu_busy_percent", 3)
        for name, value in (
            ("temp1_input", 43000),
            ("temp2_input", 46000),
            ("fan1_input", 0),
            ("power1_average", 14000000),
        ):
            self._write(self.device / "hwmon/hwmon5" / name, value)
        self._write(self.sys / "class/drm/card1-DP-1/status", "connected")
        node = self.sys / "class/kfd/kfd/topology/nodes/1"
        self._write(node / "gpu_id", KFD_ID)
        self._write(node / "properties", "vendor_id 4098\nlocation_id 768\ndomain 0")
        self.proc.mkdir(parents=True)
        self.set_used(used_mib)

    @staticmethod
    def _write(path: Path, value) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{value}\n")

    def set_used(self, mib: int) -> None:
        self._write(self.device / "mem_info_vram_used", mib * MIB)

    def add_process(self, pid: int, name: str, *, kfd_mib=0, drm_mib=0, clients=1) -> None:
        self._write(self.proc / str(pid) / "comm", name)
        if kfd_mib:
            self._write(self.sys / f"class/kfd/kfd/proc/{pid}/vram_{KFD_ID}", kfd_mib * MIB)
        for client in range(clients if drm_mib else 0):
            text = f"drm-driver:\tamdgpu\ndrm-pdev:\t{PCI}\ndrm-client-id:\t{client}\n"
            text += f"drm-memory-vram:\t{drm_mib * 1024} KiB"
            # The same client shows up once for every file descriptor that refers to it.
            self._write(self.proc / str(pid) / f"fdinfo/{client * 2}", text)
            self._write(self.proc / str(pid) / f"fdinfo/{client * 2 + 1}", text)
