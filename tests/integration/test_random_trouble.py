"""Combinations that nobody thought of. See tests/support/trouble.py, which also runs by hand."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

PROGRAM = Path(__file__).parents[1] / "support/trouble.py"


@pytest.mark.parametrize("first_seed", [1, 1001])
def test_llm_is_back_at_the_end_of_every_story(first_seed):
    done = subprocess.run(
        [sys.executable, "-B", PROGRAM, str(first_seed), "30"], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "30 stories, 0 with a bad end" in done.stdout


def test_stories_leave_nothing_behind_even_if_they_are_ended_early(tmp_path):
    """The temporary directory is in memory here, and the LLM server had to make room for it."""
    command = [sys.executable, "-B", PROGRAM, "1", "100000"]
    running = subprocess.Popen(command, env=os.environ | {"TMPDIR": str(tmp_path)}, stdout=subprocess.PIPE)
    try:
        for _ in range(400):
            if told := list(tmp_path.glob("ao-trouble-*/4")):
                break
            time.sleep(0.05)
        assert told, "it does not get on with the stories"
        assert not list(tmp_path.glob("ao-trouble-*/1")), "the files of the first story are still there"
        running.terminate()
        assert running.wait(timeout=20) == 128 + signal.SIGTERM
    finally:
        running.kill()
        running.communicate()
    assert list(tmp_path.iterdir()) == []
