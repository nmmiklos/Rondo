"""Run one job in an orchestrator of its own, and die by SIGKILL at a chosen point.

Usage: one_job.py <config.toml> <fake sysfs root> <state> <before|after> [recover|first|second]
The states are those of the journal, which begins with ``planned``.
With ``recover`` it does not submit a job, but dies while it recovers the last one. The other two
submit a pair at the same moment, of which the second one runs while the LLM is away for the first
one, and tell which of them has to be at that point.
"""

import asyncio
import os
import signal
import sys
from pathlib import Path

from local_ai_orchestrator import config as configuration
from local_ai_orchestrator.journal import Journal, Transition
from local_ai_orchestrator.orchestrator import Orchestrator
from local_ai_orchestrator.resources.probe import AmdGpuProbe, MockHostMemory


def build(config_file, sysfs_root):
    root = Path(sysfs_root)
    gpu = AmdGpuProbe(sys_root=root / "sys", proc_root=root / "proc")
    return Orchestrator(configuration.load(Path(config_file)), gpu=gpu, memory=MockHostMemory())


jobs = []


async def main(config_file, sysfs_root, count):
    orchestrator = build(config_file, sysfs_root)
    await orchestrator.start()
    for _ in range(count):
        params = {"prompt": "x", "width": 256, "height": 256}
        jobs.append(orchestrator.scheduler.submit("image.generate", params))
    for job in jobs:
        await orchestrator.scheduler.wait(job.id, timeout_s=30)


if __name__ == "__main__":
    config_file, sysfs_root, state, moment, *rest = sys.argv[1:]
    how = rest[0] if rest else "alone"
    victim = {"first": 0, "second": 1}.get(how)
    begin, write = Journal.begin, Transition._write_state

    def or_die(transition_id, to, step):
        is_it = to == state and (victim is None or transition_id == jobs[victim].id)
        if is_it and moment == "before":
            os.kill(os.getpid(), signal.SIGKILL)
        result = step()
        if is_it:
            os.kill(os.getpid(), signal.SIGKILL)
        return result

    Journal.begin = lambda self, id, **header: or_die(id, "planned", lambda: begin(self, id, **header))
    Transition._write_state = lambda self, to, data: or_die(self.id, to, lambda: write(self, to, data))
    asyncio.run(main(config_file, sysfs_root, {"alone": 1, "recover": 0}.get(how, 2)))
