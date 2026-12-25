"""JSON-RPC 2.0 over a Unix socket: one JSON object per line, answered in order.

A socket in the user's private runtime directory needs no port, no token and no TLS, and
web pages cannot reach it. The kernel vouches for who is at the other end.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import struct
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from local_ai_orchestrator import wire
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError, describe_exception
from local_ai_orchestrator.logs import Log

log = Log(__name__)
_MAX_REQUEST = 1024 * 1024
_MAX_REPLY = 16 * 1024 * 1024
_MAX_CONNECTIONS = 64
_IDLE_S = 60.0
_GOODBYE_S = 1.0
_PARSE_ERROR, _BAD_REQUEST, _FAILED = -32700, -32600, -32000
Handler = Callable[[str, Any], Awaitable[dict[str, Any]]]


class IpcServer:
    def __init__(self, path: Path, handler: Handler) -> None:
        self._path = path
        self._handler = handler
        self._server: asyncio.Server | None = None
        self._connections: set[asyncio.Task[None]] = set()
        self._is_closing = False

    async def start(self) -> None:
        """The caller holds the daemon lock, so a socket file that exists is a dead one."""
        if len(os.fsencode(self._path)) > 107:
            raise OrchestratorError(
                ErrorCode.INVALID_CONFIG,
                f"{self._path} is too long for a socket address (107 bytes at most)",
                hint="Choose a shorter paths.runtime_dir.",
            )
        self._path.unlink(missing_ok=True)
        previous = os.umask(0o177)
        try:
            self._server = await asyncio.start_unix_server(self._accept, self._path, limit=_MAX_REQUEST)
        finally:
            os.umask(previous)

    async def close(self) -> None:
        self._is_closing = True
        if self._server is not None:
            self._server.close()
            for task in self._connections:
                task.cancel()
            if self._connections:
                await asyncio.wait(self._connections, timeout=2 * _GOODBYE_S)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._server.wait_closed(), _GOODBYE_S)
        self._path.unlink(missing_ok=True)

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._connections.add(task)
        try:
            # A connection can still get here after ``close`` has looked for those to cancel. And
            # every one costs a file handle, which the journal must never be short of.
            if self._is_closing or _peer_uid(writer) != os.getuid():
                return
            if len(self._connections) > _MAX_CONNECTIONS:
                full = OrchestratorError(
                    ErrorCode.DAEMON_UNAVAILABLE,
                    f"the orchestrator has {_MAX_CONNECTIONS} connections already",
                    hint="Some program opens them and does not close them. Idle ones end after a minute.",
                    retryable=True,
                )
                await _send(writer, _error(None, _FAILED, full.message, full.to_dict()))
                return
            await self._serve(reader, writer)
        except (ConnectionError, TimeoutError, asyncio.CancelledError):
            pass  # the client left or does nothing, or the daemon is closing: nobody is listening
        finally:
            self._connections.discard(task)
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), _GOODBYE_S)
            except (TimeoutError, ConnectionError, asyncio.CancelledError):
                writer.transport.abort()  # the client does not read; nobody waits for that

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while True:
            try:
                line = await asyncio.wait_for(reader.readline(), _IDLE_S)
            except ValueError:
                await _send(writer, _error(None, _BAD_REQUEST, "the request is too long"))
                return
            if not line:
                return
            await _send(writer, await self._answer(line))

    async def _answer(self, line: bytes) -> dict[str, Any]:
        try:
            request = json.loads(line)
        except (ValueError, RecursionError):
            return _error(None, _PARSE_ERROR, "the request is not valid JSON")
        if not isinstance(request, dict) or not isinstance(request.get("method"), str):
            return _error(None, _BAD_REQUEST, "expected a JSON-RPC 2.0 request object")
        request_id, method, params = request.get("id"), request["method"], request.get("params")
        if not isinstance(request_id, str | int | None):
            return _error(None, _BAD_REQUEST, "an id has to be a text or a whole number")
        try:
            result = await self._handler(method, {} if params is None else params)
        except Exception as exc:
            error = describe_exception(exc)
            if error.code is ErrorCode.INTERNAL:
                log.exception("ipc.internal_error", method=method)
            return _error(request_id, _FAILED, error.message, error.to_dict())
        return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _error(request_id: Any, code: int, message: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"code": code, "message": message}
    if data:
        body["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": body}


async def _send(writer: asyncio.StreamWriter, message: dict[str, Any]) -> None:
    writer.write(wire.encode(message) + b"\n")
    await asyncio.wait_for(writer.drain(), _IDLE_S)  # the other side may have stopped reading


def _peer_uid(writer: asyncio.StreamWriter) -> int:
    connection = writer.get_extra_info("socket")
    credentials = connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    uid: int = struct.unpack("3i", credentials)[1]
    return uid


async def call(
    path: Path, method: str, params: dict[str, Any] | None = None, *, timeout_s: float = 30
) -> dict[str, Any]:
    """Ask the daemon one question. ``timeout_s`` is on top of what a waiting method waits."""
    unavailable = OrchestratorError(
        ErrorCode.DAEMON_UNAVAILABLE,
        f"the orchestrator does not answer at {path}",
        hint="Start it with `ai-orchestrator daemon`, using the same configuration file.",
        retryable=True,
    )
    request = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    if (size := len(wire.encode(request))) >= _MAX_REQUEST:
        message = f"the request has {size} bytes; less than {_MAX_REQUEST} are accepted"
        raise OrchestratorError(ErrorCode.INVALID_REQUEST, message)
    line = b""
    writer: asyncio.StreamWriter | None = None
    try:
        async with asyncio.timeout(timeout_s):
            reader, writer = await asyncio.open_unix_connection(path, limit=_MAX_REPLY)
            await _send(writer, request)
            line = await reader.readline()
    except TimeoutError:
        raise OrchestratorError(
            ErrorCode.DAEMON_UNAVAILABLE,
            f"the orchestrator did not answer {method} within {timeout_s:g} s",
            hint="It is running, but something keeps it busy. Its log may tell what.",
            retryable=True,
        ) from None
    except (OSError, ValueError):
        if writer is None:
            raise unavailable from None
    finally:
        if writer is not None:
            writer.close()
    if not line.endswith(b"\n"):
        raise OrchestratorError(
            ErrorCode.DAEMON_UNAVAILABLE,
            f"the orchestrator ended the connection without an answer to {method}",
            hint="It may have been stopped just now. Its log tells more. If it is not running any more, "
            "start it with `ai-orchestrator daemon`.",
            retryable=True,
        )
    reply = json.loads(line)
    if "error" in reply:
        raise OrchestratorError.from_dict(reply["error"].get("data") or reply["error"])
    result: dict[str, Any] = reply["result"]
    return result
