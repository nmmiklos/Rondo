"""Files that a job reads. Which ones is up to the client, so it is up to a model.

They are checked twice: when the job is submitted, so that a mistake is noticed at once, and
when it begins, because a file can be exchanged while the job waits for its turn. What the
backend gets is a private copy of exactly the file that has passed.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from local_ai_orchestrator.capabilities import Params
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError

_CHUNK = 1024 * 1024
_BEGINNING = 16


@dataclass(frozen=True)
class InputFiles:
    directories: tuple[Path, ...]
    max_bytes: int

    def check(self, params: Params) -> None:
        for field in params.input_files:
            self._open(params, field).close()

    def copy(self, params: Params, target: Path) -> Params:
        """``params`` with the paths of copies in ``target`` instead."""
        copies: dict[str, Path] = {}
        for field in params.input_files:
            with self._open(params, field) as source:
                copies[field] = target / f"{field}{getattr(params, field).suffix.lower()}"
                left = os.fstat(source.fileno()).st_size  # it might be growing at this moment
                with copies[field].open("xb") as copy:
                    while left and (part := source.read(min(left, _CHUNK))):
                        copy.write(part)
                        left -= len(part)
        return params.model_copy(update=copies)

    def _open(self, params: Params, field: str) -> BinaryIO:
        path: Path = getattr(params, field)
        try:
            real = path.resolve(strict=True)
            exists = path.is_absolute() and real.is_file()
        except (OSError, ValueError):  # ValueError: names cannot contain a zero byte
            exists = False
        if not exists:
            raise _rejected(f"{field} must be the absolute path of an existing file")
        if not any(_is_visible_in(directory.resolve(), real) for directory in self.directories):
            raise OrchestratorError(
                ErrorCode.INVALID_REQUEST,
                f"{field} is outside the directories that may be read, or hidden there",
                details={"allowed": [str(d) for d in self.directories]},
                hint="Copy the file there, or add its directory to paths.input_dirs in the configuration.",
            )
        kind = params.input_files[field]
        if path.suffix.lower() not in kind.suffixes or real.suffix.lower() not in kind.suffixes:
            raise _rejected(f"{field} must be a file of one of these kinds: {', '.join(kind.suffixes)}")
        try:
            fd = os.open(real, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as exc:
            raise _rejected(f"{field} cannot be read: {exc.strerror}") from None
        file = os.fdopen(fd, "rb")
        # Only now it cannot be exchanged any more, so this is what counts.
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or Path(f"/proc/self/fd/{fd}").readlink() != real:
            file.close()
            raise _rejected(f"{field} was replaced while it was being checked")
        if info.st_size > self.max_bytes:
            file.close()
            raise _rejected(f"{field} is larger than {self.max_bytes // (1024 * 1024)} MiB")
        beginning = file.read(_BEGINNING)
        file.seek(0)
        if not kind.beginning.match(beginning):
            file.close()
            raise _rejected(f"{field} has the name of such a file, but its content is something else")
        return file


def _is_visible_in(directory: Path, file: Path) -> bool:
    """Hidden are settings, keys, and in the artifact directory the unfinished work of others."""
    if not file.is_relative_to(directory):
        return False
    return not any(part.startswith(".") for part in file.relative_to(directory).parts)


def _rejected(message: str) -> OrchestratorError:
    return OrchestratorError(ErrorCode.INVALID_REQUEST, message)
