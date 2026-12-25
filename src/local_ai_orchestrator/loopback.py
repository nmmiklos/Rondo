"""JSON over HTTP to servers on this machine, and only to those.

``http.client`` knows neither proxies nor redirects, so a request goes to the loopback
port it names or nowhere.
"""

from __future__ import annotations

import asyncio
import contextlib
import http.client
import ipaddress
import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

_MAX_REPLY = 1024 * 1024
_THREADS = ThreadPoolExecutor(max_workers=16, thread_name_prefix="loopback")
"""Not the pool that everybody shares: that may be full of threads which wait for a broken disk,
and the request that brings the LLM back must not queue up behind them."""


class Unreachable(Exception):
    """No usable answer. Whether the request had an effect is unknown."""


class NobodyThere(Unreachable):
    """Nothing listens at that port, so the request has reached nobody."""


async def call_json(
    port: int,
    method: str,
    path: str,
    *,
    host: str = "127.0.0.1",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout_s: float,
) -> tuple[int, dict[str, Any]]:
    """Giving up, after ``timeout_s`` or because the caller is cancelled, hangs up. It does not
    take the request back: the server may well finish what it was asked to do."""
    if host != "localhost" and not ipaddress.ip_address(host).is_loopback:
        raise ValueError(f"{host} is not a loopback address")
    exchange = _Exchange(host, port, timeout_s)
    loop = asyncio.get_running_loop()
    try:
        async with asyncio.timeout(timeout_s):
            return await loop.run_in_executor(_THREADS, exchange.run, method, path, body, headers or {})
    except (TimeoutError, asyncio.CancelledError) as exc:
        exchange.hang_up()
        if isinstance(exc, TimeoutError):
            raise Unreachable(f"no complete answer within {timeout_s:g} s") from None
        raise


class _Exchange:
    """One request and its answer, in a thread of their own."""

    def __init__(self, host: str, port: int, timeout_s: float) -> None:
        self._connection = http.client.HTTPConnection(host, port, timeout=timeout_s)
        self._socket: socket.socket | None = None
        self._gave_up = threading.Event()

    def hang_up(self) -> None:
        """Wakes the thread, which would otherwise wait for the answer and hold up our own exit."""
        self._gave_up.set()
        if self._socket is not None:
            with contextlib.suppress(OSError):
                self._socket.shutdown(socket.SHUT_RDWR)

    def run(
        self, method: str, path: str, body: dict[str, Any] | None, headers: dict[str, str]
    ) -> tuple[int, dict[str, Any]]:
        payload = None if body is None else json.dumps(body).encode()
        sent = {"Accept": "application/json", **headers}
        if payload is not None:
            sent["Content-Type"] = "application/json"
        try:
            self._connection.connect()
            # The connection forgets its socket before the answer is read to the end.
            self._socket = self._connection.sock
            if self._gave_up.is_set():
                raise Unreachable("nobody is waiting for the answer any more")
            self._connection.request(method, path, body=payload, headers=sent)
            response = self._connection.getresponse()
            raw = response.read(_MAX_REPLY)
        except (OSError, http.client.HTTPException) as exc:
            kind = NobodyThere if isinstance(exc, ConnectionRefusedError) else Unreachable
            raise kind(f"{type(exc).__name__}: {exc}") from None
        finally:
            self._connection.close()
        try:
            reply = json.loads(raw) if raw else {}
        except ValueError:
            reply = {}
        return response.status, reply if isinstance(reply, dict) else {}


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port
