import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from local_ai_orchestrator import gate
from local_ai_orchestrator.cli import main
from local_ai_orchestrator.errors import OrchestratorError
from local_ai_orchestrator.locks import FileLock, is_locked, read_json, write_json_atomic
from local_ai_orchestrator.resources.manager import GpuLease


def test_lock_is_exclusive_until_released(tmp_path):
    first, second = FileLock(tmp_path / "lock"), FileLock(tmp_path / "lock")
    assert first.try_acquire()
    assert not second.try_acquire()
    assert is_locked(tmp_path / "lock")
    first.release()
    first.release()
    assert not is_locked(tmp_path / "lock")
    assert second.try_acquire()
    second.release()


def test_asking_does_not_create_the_lock(tmp_path):
    assert not is_locked(tmp_path / "lock")
    assert list(tmp_path.iterdir()) == []


def test_lock_does_not_follow_a_planted_link(tmp_path):
    (tmp_path / "lock").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(OSError):
        FileLock(tmp_path / "lock").try_acquire()
    assert not (tmp_path / "elsewhere").exists()


def test_json_is_replaced_as_a_whole(tmp_path):
    write_json_atomic(tmp_path / "state", {"n": 1})
    write_json_atomic(tmp_path / "state", {"n": 2})
    assert read_json(tmp_path / "state") == {"n": 2}
    assert os.listdir(tmp_path) == ["state"]
    assert (tmp_path / "state").stat().st_mode & 0o777 == 0o600


def test_long_file_is_not_read_to_the_end(tmp_path):
    """The LLM waits while the gate reads this."""
    write_json_atomic(tmp_path / "state", {"n": "x" * 100_000})
    assert read_json(tmp_path / "state") is None


@pytest.fixture
def lease(tmp_path):
    lock = FileLock(gate.lock_file(tmp_path, "gpu0"))
    assert lock.try_acquire()
    yield lambda **state: write_json_atomic(gate.state_file(tmp_path, "gpu0"), {"job_id": "job-1", **state})
    lock.release()


def test_gate_is_closed_while_a_job_owns_the_gpu(tmp_path, lease, capsys):
    lease(phase="exclusive")
    assert "job-1" in gate.check(tmp_path).reason
    assert not gate.check(tmp_path).is_open
    assert main(["gate", "--runtime-dir", str(tmp_path)]) == 1
    assert "job-1" in capsys.readouterr().out


def test_gate_opens_for_the_restore(tmp_path, lease):
    lease(phase="restoring")
    assert gate.check(tmp_path).is_open


def test_gate_ignores_simulated_jobs(tmp_path, lease):
    lease(phase="exclusive", simulated=True)
    assert gate.check(tmp_path).is_open


def test_state_without_its_lock_means_nothing(tmp_path):
    """The orchestrator was killed: its file is still there, but its lock is not."""
    write_json_atomic(gate.state_file(tmp_path, "gpu0"), {"phase": "exclusive"})
    gate.lock_file(tmp_path, "gpu0").touch()
    assert gate.check(tmp_path).is_open


def test_gate_only_looks_at_the_gpu_it_is_asked_about(tmp_path, lease):
    lease(phase="exclusive")
    assert gate.check(tmp_path, "gpu1").is_open
    assert not gate.check(tmp_path, "gpu0").is_open


@pytest.mark.parametrize("content", ["", "{", "[]", '"exclusive"', "[" * 200_000], ids=lambda c: c[:9])
def test_gate_opens_when_the_state_is_unreadable(tmp_path, lease, content):
    gate.state_file(tmp_path, "gpu0").write_text(content)
    assert gate.check(tmp_path).is_open


def _pipe(path):
    os.mkfifo(path)  # to open it means to wait for somebody who writes


def _endless(path):
    path.symlink_to("/dev/zero")


@pytest.mark.parametrize("strange", [_pipe, _endless])
def test_gate_never_waits_for_a_strange_file(tmp_path, lease, strange):
    strange(gate.state_file(tmp_path, "gpu0"))
    strange(gate.lock_file(tmp_path, "gpu1"))
    assert gate.check(tmp_path).is_open
    assert gate.check(tmp_path, "gpu1").is_open


@pytest.mark.realtime
@pytest.mark.parametrize("phase", ["exclusive", "restoring"])
def test_answer_of_the_gate_is_its_exit_code(tmp_path, lease, phase):
    """Whoever has started it may have closed the other end. Python would then exit with 120."""
    lease(phase=phase)
    command = [sys.executable, "-m", "local_ai_orchestrator", "gate", "--runtime-dir", tmp_path]
    with open("/dev/full", "w") as full:
        assert subprocess.run(command, stdout=full).returncode == (phase == "exclusive")
        broken = [*command[:-2], "--config", tmp_path / "missing.toml"]
        assert subprocess.run(broken, stdout=full, stderr=full).returncode == 0


def test_gate_opens_when_there_is_no_orchestrator_at_all(tmp_path):
    assert main(["gate", "--runtime-dir", str(tmp_path / "missing")]) == 0


def test_gate_opens_when_the_lock_cannot_be_examined(tmp_path):
    (tmp_path / "elsewhere").touch()
    gate.lock_file(tmp_path, "gpu0").symlink_to(tmp_path / "elsewhere")
    assert "cannot be read" in gate.check(tmp_path).reason
    assert main(["gate", "--runtime-dir", str(tmp_path)]) == 0


def test_gate_opens_whatever_is_wrong_with_it(tmp_path, monkeypatch, capsys):
    def broken(*_):
        raise RuntimeError("a bug in the gate")

    monkeypatch.setattr(gate, "check", broken)
    assert main(["gate", "--runtime-dir", str(tmp_path)]) == 0
    assert "a bug in the gate" in capsys.readouterr().err


def test_gate_behind_a_configuration(tmp_path, lease, capsys):
    """All the other commands have ``--config`` in front, so sooner or later somebody writes it here."""
    lease(phase="exclusive")
    file = tmp_path / "config.toml"
    file.write_text(f'mode = "live"\nservices = []\ngpu.probe = "amd"\npaths.runtime_dir = "{tmp_path}"\n')
    for options in (["--config", str(file), "gate"], ["gate", "--config", str(file)]):
        assert main([*options, "--wait", "0.01"]) == 1
        assert "job-1" in capsys.readouterr().out
    assert main(["--config", str(tmp_path / "missing.toml"), "gate"]) == 0


def test_gate_waits_only_as_long_as_told(tmp_path, lease):
    lease(phase="exclusive")
    assert not gate.wait(tmp_path, None, seconds=0.05, interval=0.01).is_open
    assert not gate.wait(tmp_path, None, seconds=float("nan")).is_open


def test_nobody_waits_at_a_gate_that_is_open(tmp_path, lease):
    assert not gate.somebody_is_waiting(tmp_path / "missing")
    lease(phase="restoring")
    gate.wait(tmp_path, None, seconds=1)
    assert not gate.waiting_file(tmp_path).exists()
    lease(phase="exclusive")
    gate.wait(tmp_path, None, seconds=0)
    assert not gate.waiting_file(tmp_path).exists(), "it only asked"


def test_waiting_gate_can_be_seen(tmp_path, lease, monkeypatch):
    lease(phase="exclusive")
    seen = []

    def sleep(_):
        seen.append(gate.somebody_is_waiting(tmp_path))
        if len(seen) == 3:
            lease(phase="restoring")

    monkeypatch.setattr("time.sleep", sleep)
    assert gate.wait(tmp_path, None, seconds=100).is_open
    assert seen == [True] * 3
    assert not gate.somebody_is_waiting(tmp_path)


def test_two_gates_can_wait_and_the_second_one_stays_visible(tmp_path, lease, monkeypatch):
    lease(phase="exclusive")
    first = FileLock(gate.waiting_file(tmp_path))
    assert first.try_acquire()
    seen = []

    def sleep(_):
        seen.append(gate.somebody_is_waiting(tmp_path))
        first.release()
        if len(seen) == 3:
            lease(phase="restoring")

    monkeypatch.setattr("time.sleep", sleep)
    assert gate.wait(tmp_path, None, seconds=100).is_open
    assert seen == [True, True, True]


def test_waiting_gate_does_not_look_like_a_lease(tmp_path):
    sign = FileLock(gate.waiting_file(tmp_path))
    assert sign.try_acquire()
    write_json_atomic(gate.waiting_file(tmp_path).with_suffix(".json"), {"phase": "exclusive"})
    assert gate.check(tmp_path).is_open
    sign.release()


def test_gate_that_cannot_show_that_it_waits_waits_nevertheless(tmp_path, lease):
    lease(phase="exclusive")
    gate.waiting_file(tmp_path).symlink_to(tmp_path / "elsewhere")
    assert not gate.wait(tmp_path, None, seconds=0.05, interval=0.01).is_open
    assert gate.somebody_is_waiting(tmp_path), "nobody can tell, so the LLM is brought back"


@pytest.mark.realtime
def test_gate_that_is_killed_does_not_wait_any_more(tmp_path, lease):
    lease(phase="exclusive")
    command = [sys.executable, "-m", "local_ai_orchestrator", "gate", "--runtime-dir", tmp_path]
    waiting = subprocess.Popen([*command, "--wait", "60"], stdout=subprocess.PIPE)
    try:
        limit = time.monotonic() + 20
        while not gate.somebody_is_waiting(tmp_path) and time.monotonic() < limit:
            time.sleep(0.01)
        assert gate.somebody_is_waiting(tmp_path)
    finally:
        waiting.kill()
        waiting.communicate()
    assert not gate.somebody_is_waiting(tmp_path)


@pytest.mark.parametrize("seconds", ["nan", "inf", "-1", "1e9", "soon"])
def test_patience_of_the_gate_has_to_be_a_sensible_number(tmp_path, seconds, capsys):
    with pytest.raises(SystemExit):
        main(["gate", "--runtime-dir", str(tmp_path), "--wait", seconds])
    assert "--wait" in capsys.readouterr().err


# -- the lease, which is what closes and opens it -------------------------------------------


@pytest.fixture
def take(tmp_path):
    def take_the_gpu(job_id):
        lock = FileLock(gate.lock_file(tmp_path, "gpu0"))
        assert lock.try_acquire()
        lease = GpuLease("gpu0", job_id, lock, gate.state_file(tmp_path, "gpu0"), simulated=False)
        lease.close_gate()
        assert job_id in gate.check(tmp_path).reason
        return lease, lock

    return take_the_gpu


def _no_space(*_, **__):
    raise OSError(28, "No space left on device")


def test_only_the_exclusive_phase_closes_the_gate(tmp_path, take):
    lease, _ = take("job-1")
    for phase in (gate.WAITING, gate.RESTORING):
        lease.open_gate(phase)
        assert gate.check(tmp_path).is_open
        assert read_json(gate.state_file(tmp_path, "gpu0"))["phase"] == phase
        lease.close_gate()
        assert not gate.check(tmp_path).is_open
    lease.release()
    assert gate.check(tmp_path).is_open


def test_gate_opens_even_if_that_cannot_be_written_down(tmp_path, take, monkeypatch):
    lease, lock = take("job-1")
    monkeypatch.setattr("local_ai_orchestrator.resources.manager.write_json_atomic", _no_space)
    lease.open_gate(gate.RESTORING)
    assert gate.check(tmp_path).is_open
    assert lock.held, "removing the state was enough"
    monkeypatch.undo()

    lease.close_gate()
    monkeypatch.setattr("local_ai_orchestrator.resources.manager.write_json_atomic", _no_space)
    monkeypatch.setattr(Path, "unlink", _no_space)
    lease.open_gate(gate.RESTORING)
    assert gate.check(tmp_path).is_open
    monkeypatch.undo()
    with pytest.raises(OrchestratorError, match="given up"):
        lease.close_gate()


def test_lease_that_was_given_up_leaves_the_next_one_alone(tmp_path, take):
    former, lock = take("job-1")
    lock.release()
    current, _ = take("job-2")
    former.release()
    assert "job-2" in gate.check(tmp_path).reason
    current.release()
    assert gate.check(tmp_path).is_open


def test_borrowed_lease_names_whoever_uses_it(tmp_path, take):
    lease, _ = take("job-1")
    with pytest.raises(RuntimeError), lease.lent_to("job-2"):
        assert "job-1" in gate.check(tmp_path).reason, "it has not said anything yet"
        lease.close_gate()
        assert "job-2" in gate.check(tmp_path).reason
        raise RuntimeError
    assert not gate.check(tmp_path).is_open
    lease.close_gate()
    assert "job-1" in gate.check(tmp_path).reason
    lease.release()
