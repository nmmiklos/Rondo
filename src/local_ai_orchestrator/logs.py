"""Structured logging: one JSON object per line on stderr.

Prompts and texts are the user's private data, so they are never logged; neither are
secrets. Both are enforced here instead of relying on every call site.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Any, TextIO

from local_ai_orchestrator import wire

_SECRETS: set[str] = set()
_PRIVATE_KEYS = frozenset(
    {"prompt", "negative_prompt", "text", "params", "api_key", "authorization", "token", "password", "secret"}
)
_REDACTED = "<redacted>"


def register_secret(value: str) -> None:
    """Make sure ``value`` never appears in a log line, whatever it is embedded in."""
    if len(value) >= 4:
        _SECRETS.add(value)


def redact(value: Any, key: str = "") -> Any:
    if key.lower() in _PRIVATE_KEYS:
        return _REDACTED
    if isinstance(value, dict):
        return {str(k): redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [redact(v) for v in value]
    if isinstance(value, str):
        for secret in _SECRETS:
            value = value.replace(secret, _REDACTED)
        return value
    if value is None or isinstance(value, bool | int | float):
        return value
    return redact(str(value))


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created))
            + f".{int(record.msecs):03d}"
            + time.strftime("%z", time.localtime(record.created)),
            "level": record.levelname.lower(),
            "logger": record.name.removeprefix("local_ai_orchestrator."),
            "event": redact(record.getMessage()),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            line.update(redact(fields))
        if record.exc_info:
            line["traceback"] = redact(self.formatException(record.exc_info))
        return wire.encode(line).decode()


class Log:
    """``log.info("backend.started", backend="mock-image", elapsed_s=1.2)``"""

    def __init__(self, name: str) -> None:
        self._logger = logging.getLogger(name)

    def _emit(self, level: int, event: str, fields: dict[str, Any], *, exc_info: bool = False) -> None:
        self._logger.log(level, event, extra={"fields": fields}, exc_info=exc_info)

    def debug(self, event: str, **fields: Any) -> None:
        self._emit(logging.DEBUG, event, fields)

    def info(self, event: str, **fields: Any) -> None:
        self._emit(logging.INFO, event, fields)

    def warning(self, event: str, **fields: Any) -> None:
        self._emit(logging.WARNING, event, fields)

    def error(self, event: str, **fields: Any) -> None:
        self._emit(logging.ERROR, event, fields)

    def exception(self, event: str, **fields: Any) -> None:
        self._emit(logging.ERROR, event, fields, exc_info=True)


def configure(level: str = "info", stream: TextIO | None = None) -> None:
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("local_ai_orchestrator")
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    root.propagate = False
