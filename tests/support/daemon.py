"""A daemon in a process of its own, always in dry-run mode, with everything in one directory."""

import asyncio
import json
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from local_ai_orchestrator import config as configuration
from local_ai_orchestrator import ipc
from local_ai_orchestrator.errors import OrchestratorError
from local_ai_orchestrator.orchestrator import paths_for

PROGRAM = [sys.executable, "-m", "local_ai_orchestrator"]
CONFIG = """
[paths]
state_dir = "{root}/state"
runtime_dir = "{run}"
artifact_dir = "{root}/out"

[[services]]
name = "llm"
kind = "mock"
expected_vram_mib = 15000

[[backends]]
name = "fast"
kind = "mock-image"
options = {{ start_delay_s = 0, job_delay_s = 0 }}

[[backends]]
name = "slow"
kind = "mock-image"
options = {{ start_delay_s = 0, job_delay_s = 60 }}

[[backends]]
name = "stubborn"
kind = "mock-worker"
options = {{ fault = "ignores_sigterm", stop_grace_s = 25 }}

[[backends]]
name = "speech"
kind = "mock-speech"
options = {{ start_delay_s = 0, job_delay_s = 0 }}

[[backends]]
name = "music"
kind = "music"
"""
IMAGE = {"prompt": "a red fox", "width": 256, "height": 256}


class Daemon:
    def __init__(self, root, extra=""):
        self.root = root
        self.file = root / "config.toml"
        # A socket address has room for 107 bytes, and the directories of tests have long names.
        self.run = Path(tempfile.mkdtemp(prefix="ao-", dir="/tmp"))
        self.file.write_text(CONFIG.format(root=root, run=self.run) + extra)
        self.paths = paths_for(configuration.load(self.file))
        self.process = None

    def command(self, *arguments):
        return [*PROGRAM, "--config", str(self.file), *arguments]

    def launch(self):
        with (self.root / "daemon.log").open("ab") as log:
            self.process = subprocess.Popen(self.command("daemon"), stderr=log)

    async def start(self):
        self.launch()
        for _ in range(500):
            assert self.process.poll() is None, self.log()
            try:
                if (await self.ask("get_status"))["recovery"]["state"] == "ok":
                    return self
            except OrchestratorError:
                pass
            await asyncio.sleep(0.02)
        raise AssertionError(f"the daemon did not start: {self.log()}")

    def log(self):
        return (self.root / "daemon.log").read_text()

    def events(self):
        return [json.loads(line)["event"] for line in self.log().splitlines()]

    async def ask(self, method, **params):
        return await ipc.call(self.paths.socket, method, params)

    async def submit(self, backend="slow", capability="image.generate", params=None):
        return await self.ask("submit_job", capability=capability, params=params or IMAGE, backend=backend)

    async def reach(self, job, stage):
        while job["stage"] != stage:
            assert job["state"] in ("queued", "running"), job
            job = await self.ask("wait_job", job_id=job["job_id"], revision=job["revision"], timeout_s=20)
        return job

    async def finish(self, job):
        return await self.ask("wait_job", job_id=job["job_id"], timeout_s=10)

    def cli(self, *arguments):
        return subprocess.run(self.command(*arguments), capture_output=True, text=True, timeout=30)

    async def stop(self, *signals):
        for number in signals or (signal.SIGTERM,):
            self.process.send_signal(number)
            await asyncio.sleep(0.2 if len(signals) > 1 else 0)
        return await asyncio.to_thread(self.process.wait, 30)

    def clean_up(self):
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        shutil.rmtree(self.run)
