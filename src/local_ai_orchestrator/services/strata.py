"""Strata's lazy-loading HTTP server.

Verified by reading the source of the installed release, 0.1.90: ``POST /unload`` checks
for running requests and unloads in one atomic step (409 if busy). It answers when the engine
process has ended, up to 47 s later, and carries on if nobody waits for the answer; until then
``GET /health`` still says ``loaded``. ``POST /load`` waits for its turn and answers only once
the engine is ready. ``GET /health`` needs no key, never touches the model, and says ``loaded``
only after the engine has reported that it is ready.

While it loads its model for somebody's request, ``GET /health`` says "not loaded" and
``GET /status`` "not busy". Only ``POST /unload`` tells the truth then: 409. If nothing is loaded
or loading, that request does nothing.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from local_ai_orchestrator import loopback
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.logs import redact, register_secret
from local_ai_orchestrator.services.base import (
    ManagedService,
    OutcomeUnknown,
    ServiceState,
    UnloadResult,
)

_READ_TIMEOUT_S = 5.0
_LOAD_POLL_S = 0.5


class StrataService(ManagedService):
    def __init__(
        self,
        name: str,
        *,
        base_url: str,
        model: str,
        api_key_file: Path | None = None,
        expected_vram_mib: int = 0,
        control_allowed: bool = False,
        unload_timeout_s: float = 60,
        load_timeout_s: float = 180,
    ) -> None:
        super().__init__(
            name,
            model=model,
            expected_vram_mib=expected_vram_mib,
            control_allowed=control_allowed,
            simulated=False,
        )
        parts = urlsplit(base_url)
        self._host, self._port = parts.hostname or "127.0.0.1", parts.port or 80
        self._api_key_file = api_key_file
        self._unload_timeout_s = unload_timeout_s
        self._load_timeout_s = load_timeout_s

    async def inspect(self) -> ServiceState:
        try:
            status, health = await self._call("GET", "/health", _READ_TIMEOUT_S, authorize=False)
        except OrchestratorError as exc:
            return ServiceState(False, detail=exc.message, silent=isinstance(exc, OutcomeUnknown))
        if status != 200 or health.get("service") != "strata":
            return ServiceState(False, detail=f"port {self._port} answers, but not as a Strata server")
        if health.get("model") != self.model:
            return ServiceState(
                False, detail=f"port {self._port} serves {health.get('model')!r}, not {self.model!r}"
            )
        loaded = health.get("loaded")
        if not isinstance(loaded, bool):
            return ServiceState(False, detail=f"port {self._port} does not say whether its model is loaded")
        if self._api_key_file is None and health.get("api_key"):
            return ServiceState(
                True, loaded=loaded, obstacle="it wants an API key, but services.api_key_file is not set"
            )
        busy, obstacle = False, ""
        try:
            status, queue = await self._call("GET", "/status", _READ_TIMEOUT_S)
        except OutcomeUnknown:
            pass  # which is fine: /unload checks for itself
        except OrchestratorError as exc:
            obstacle = exc.message
        else:
            busy = status == 200 and bool(queue.get("busy") or queue.get("queued"))
            if status in (401, 403):
                obstacle = "it does not accept the key in services.api_key_file"
        return ServiceState(True, loaded=loaded, busy=busy, obstacle=obstacle)

    async def unload(self) -> UnloadResult:
        await self._require_control()
        status, reply = await self._call("POST", "/unload", self._unload_timeout_s)
        if status == 409:
            return UnloadResult.BUSY
        if status == 200 and reply.get("status") == "unloaded":
            return UnloadResult.UNLOADED
        if status == 200 and reply.get("status") == "not loaded":
            return UnloadResult.NOT_LOADED
        raise self._refused("unload", status, reply)

    async def load(self) -> None:
        """Chat requests that came first are answered before /load is. The first of them has
        already loaded the model, so watch for that instead of waiting for all the answers."""
        await self._require_control()
        request = asyncio.create_task(self._call("POST", "/load", self._load_timeout_s))
        has_ended = False
        try:
            while not has_ended:
                await asyncio.wait({request}, timeout=_LOAD_POLL_S)
                has_ended = request.done()  # before the look, so that the last one comes after the answer
                if (await self.inspect()).loaded:
                    return
            status, reply = request.result()
        finally:
            request.cancel()
            await asyncio.wait({request})
        if status != 200:
            raise self._refused("load", status, reply)
        raise OrchestratorError(
            ErrorCode.SERVICE_ERROR,
            f"{self.name} reported success, but its model is not loaded",
            retryable=True,
        )

    async def _require_control(self) -> None:
        """The last check before every change: allowed, and really the server that is meant."""
        if not self.control_allowed:
            raise OrchestratorError(
                ErrorCode.SERVICE_CONTROL_DISABLED,
                f"changing {self.name} is not allowed by the configuration",
            )
        state = await self.inspect()
        if not state.reachable:
            raise OrchestratorError(
                ErrorCode.SERVICE_UNREACHABLE, f"{self.name}: {state.detail}", retryable=True
            )

    def _refused(self, action: str, status: int, reply: dict[str, Any]) -> OrchestratorError:
        error = reply.get("error")
        reason = error.get("message") if isinstance(error, dict) else error or reply.get("status")
        reason = redact(str(reason or "without a readable answer"))[:300]
        # Only 4xx says that nothing was done. 503 also means "still ending the engine", and a 200
        # whose rest was lost on the way may have been the confirmation.
        kind = OrchestratorError if 400 <= status < 500 else OutcomeUnknown
        return kind(
            ErrorCode.SERVICE_ERROR,
            f"{self.name} did not {action}: HTTP {status}, {reason}",
            details={"service": self.name, "http_status": status},
            hint="Check paths and permissions of services.api_key_file." if status in (401, 403) else None,
            retryable=status >= 500,
        )

    async def _call(
        self, method: str, path: str, timeout_s: float, *, authorize: bool = True
    ) -> tuple[int, dict[str, Any]]:
        headers = {}
        if authorize and self._api_key_file is not None:
            headers["Authorization"] = f"Bearer {self._api_key(self._api_key_file)}"
        try:
            return await loopback.call_json(
                self._port,
                method,
                path,
                host=self._host,
                body={} if method == "POST" else None,
                headers=headers,
                timeout_s=timeout_s,
            )
        except loopback.Unreachable as exc:
            kind = OrchestratorError if isinstance(exc, loopback.NobodyThere) else OutcomeUnknown
            raise kind(
                ErrorCode.SERVICE_UNREACHABLE,
                f"{self.name} did not answer {method} {path}: {exc}",
                details={"service": self.name, "address": f"{self._host}:{self._port}"},
                retryable=True,
            ) from None

    @staticmethod
    def _api_key(file: Path) -> str:
        """Read every time, so a changed key works without a restart."""
        try:
            key = file.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise OrchestratorError(
                ErrorCode.INVALID_CONFIG, f"services.api_key_file cannot be read: {exc.strerror}"
            ) from None
        register_secret(key)
        return key
