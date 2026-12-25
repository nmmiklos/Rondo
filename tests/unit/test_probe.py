import pytest

from fakes.sysfs import MIB, PCI, FakeSysfs
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.resources.probe import AmdGpuProbe, MockGpu, MockOutOfMemory, ProcMeminfo


@pytest.fixture
def fake(tmp_path):
    return FakeSysfs(tmp_path)


def probe(fake, pci=None):
    return AmdGpuProbe(pci, sys_root=fake.sys, proc_root=fake.proc)


def test_part_of_a_mebibyte_counts_as_a_whole_one(fake):
    (fake.device / "mem_info_vram_used").write_text(f"{300 * MIB + 1}\n")
    assert probe(fake).snapshot().used_mib == 301


def test_reads_memory_and_sensors(fake):
    fake.set_used(15272)
    snapshot = probe(fake).snapshot(details=True)
    assert snapshot.gpu_id == f"amdgpu-{PCI}"
    assert (snapshot.total_mib, snapshot.used_mib, snapshot.free_mib) == (16304, 15272, 1032)
    assert snapshot.telemetry == {
        "busy_percent": 3,
        "edge_c": 43.0,
        "junction_c": 46.0,
        "fan_rpm": 0.0,
        "power_w": 14.0,
    }
    assert not snapshot.simulated
    brief = probe(fake).snapshot()
    assert (brief.free_mib, brief.telemetry, brief.processes) == (1032, {}, ()), "it is asked for often"


def test_says_who_uses_the_memory(fake):
    fake.add_process(100, "llm-engine", kfd_mib=15000, drm_mib=14900)
    fake.add_process(200, "browser", drm_mib=60, clients=2)
    fake.add_process(300, "shell")
    processes = probe(fake).snapshot(details=True).processes
    assert [(p.pid, p.name, p.vram_mib) for p in processes] == [
        (100, "llm-engine", 15000),
        (200, "browser", 120),
    ]


def test_ignores_other_vendors_and_prefers_the_large_card(fake):
    small = fake.sys / "class/drm/card0/device"
    fake._write(small / "vendor", "0x1002")
    fake._write(small / "uevent", "PCI_SLOT_NAME=0000:00:02.0")
    fake._write(small / "mem_info_vram_total", 512 * 1024 * 1024)
    fake._write(small / "mem_info_vram_used", 0)
    fake._write(fake.sys / "class/drm/card2/device/vendor", "0x10de")
    assert probe(fake).gpu_id == f"amdgpu-{PCI}"
    assert probe(fake, "0000:00:02.0").snapshot().total_mib == 512


def test_missing_gpu_is_an_error_not_a_guess(fake):
    with pytest.raises(OrchestratorError) as error:
        probe(fake, "0000:09:00.0")
    assert error.value.code is ErrorCode.GPU_PROBE_FAILED


def test_unreadable_counter_is_an_error_not_zero(fake):
    p = probe(fake)
    (fake.device / "mem_info_vram_used").unlink()
    with pytest.raises(OrchestratorError) as error:
        p.snapshot()
    assert error.value.code is ErrorCode.GPU_PROBE_FAILED


def test_mock_gpu_runs_out_of_memory_like_a_real_one():
    gpu = MockGpu(total_mib=1000, baseline_mib=100)
    gpu.allocate("a", 600)
    with pytest.raises(MockOutOfMemory):
        gpu.allocate("b", 301)
    gpu.allocate("a", 900)
    assert gpu.snapshot().free_mib == 0
    gpu.release("a")
    gpu.release("a")
    assert gpu.snapshot().free_mib == 900


def test_host_memory(tmp_path):
    file = tmp_path / "meminfo"
    file.write_text(
        "MemTotal:       32652324 kB\nMemFree: 1 kB\nMemAvailable:   25026984 kB\nHugePages_Total: 0\n"
    )
    memory = ProcMeminfo(file).read()
    assert (memory.total_mib, memory.available_mib) == (31887, 24440)
    assert (memory.swap_total_mib, memory.swap_free_mib) == (0, 0), "it has none"
    file.write_text(file.read_text() + "SwapTotal: 8388608 kB\nSwapFree: 8387584 kB\n")
    memory = ProcMeminfo(file).read()
    assert (memory.swap_total_mib, memory.swap_free_mib) == (8192, 8191)
    with pytest.raises(OrchestratorError):
        ProcMeminfo(tmp_path / "missing").read()
