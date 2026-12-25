"""The long-running process. It has to be independent of whoever asks for a job.

T3 and OpenCode end their MCP servers together with themselves, and the model that calls
is unloaded while its job runs. Whatever puts it back must therefore outlive all of them.
"""

from __future__ import annotations

import asyncio
import os
import signal

from local_ai_orchestrator.aio import CancelToken, Deadline
from local_ai_orchestrator.api import Api
from local_ai_orchestrator.config import Config
from local_ai_orchestrator.errors import ErrorCode, JobCancelled, OrchestratorError
from local_ai_orchestrator.ipc import IpcServer
from local_ai_orchestrator.locks import FileLock
from local_ai_orchestrator.logs import Log
from local_ai_orchestrator.orchestrator import Orchestrator, find_gpu, paths_for
from local_ai_orchestrator.paths import Paths

log = Log(__name__)


def claim(paths: Paths) -> FileLock:
    """For one process at a time: a second one would take the jobs of the first for leftovers of a crash."""
    paths.create()
    lock = FileLock(paths.daemon_lock)
    if not lock.try_acquire():
        raise OrchestratorError(
            ErrorCode.ALREADY_RUNNING,
            f"another orchestrator is already using {paths.state_dir}",
            hint="Stop it first, or use a configuration with another state_dir.",
        )
    return lock


async def serve(config: Config) -> bool:
    """Run until SIGTERM or SIGINT. ``False`` means that the clean-up did not finish in time.

    A second signal ends the process at once. That is safe: the journal is on disk, and
    the next start finishes the work.
    """
    os.umask(0o077)  # prompts and results are private, also those written by backends
    paths = paths_for(config)
    lock = claim(paths)
    stop = CancelToken()

    def on_signal(number: signal.Signals) -> None:
        if stop.cancelled:
            log.error("daemon.killed_by_second_signal", signal=number.name)
            os._exit(128 + number)
        log.info("daemon.stopping", signal=number.name)
        stop.cancel(f"stopped by {number.name}")

    loop = asyncio.get_running_loop()
    for number in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(number, on_signal, number)

    try:
        gpu = await find_gpu(config, stop)
    except JobCancelled:
        lock.release()
        log.info("daemon.stopped", clean=False)
        return False  # what the last run may have left is still to be done
    orchestrator = Orchestrator(config, gpu=gpu)
    server = IpcServer(paths.socket, Api(orchestrator).call)
    # Listening comes first, so that "what is going on?" has an answer during a long recovery.
    await server.start()
    log.info("daemon.listening", socket=str(paths.socket), mode=config.mode, pid=os.getpid())
    starting = asyncio.create_task(orchestrator.start())
    stopping = asyncio.create_task(stop.wait())
    try:
        await asyncio.wait({starting, stopping}, return_when=asyncio.FIRST_COMPLETED)
        if starting.done():
            starting.result()
            log.info("daemon.ready")
        await stopping
        grace = Deadline(config.timeouts.shutdown_grace_s)
        # The start may be bringing back the LLM of the last run at this moment.
        await asyncio.wait({starting}, timeout=grace.remaining())
        has_started = starting.done() and starting.exception() is None
        starting.cancel()
        clean = await orchestrator.close(grace) and has_started
    finally:
        stopping.cancel()
        await server.close()
        lock.release()
    log.info("daemon.stopped", clean=clean)
    return clean
