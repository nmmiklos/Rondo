"""Output files are checked before anyone is told that they exist.

A backend writes into a private staging directory. Only files that turn out to be what
the backend says they are get moved, in one rename, to the directory clients see.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import stat
import struct
import wave
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.models import Artifact, Job
from local_ai_orchestrator.wire import plain

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
_PNG_DEPTHS = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
_PNG_MAX_SIDE = 16_384
_ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))
"""Interlaced images are seven small ones: first column and row of each, and the distances."""
_ACCEPTED = ".accepted"
TIDYING_S = 5.0
"""So long anybody waits for the removal of old files. It goes on without them."""
_MAX_OUTPUT_BYTES = 1024 * 1024
_MAX_OUTPUT_DEPTH = 50  # pydantic, which reads it again from the database, gives up at 200


@dataclass(frozen=True)
class Draft:
    """A file a backend claims to have produced."""

    path: Path
    media_type: str
    expect: dict[str, Any] | None = None
    """Properties the file must have, for example ``{"width": 1024, "height": 1024}``."""


class _Invalid(Exception):
    pass


def _check_png(file: BinaryIO, size: int) -> dict[str, Any]:
    if file.read(8) != _PNG_SIGNATURE:
        raise _Invalid("it does not start like a PNG file")
    header: tuple[int, ...] | None = None
    pixels = zlib.decompressobj()
    unpacked = expected = 0
    while True:
        start = file.read(8)
        if len(start) != 8:
            raise _Invalid("it ends before the IEND chunk")
        length, kind = struct.unpack(">I4s", start)
        if length > size - file.tell():
            raise _Invalid(f"its {kind!r} chunk is longer than the file")
        body = file.read(length)
        if file.read(4) != struct.pack(">I", zlib.crc32(kind + body)):
            raise _Invalid(f"its {kind!r} chunk has a wrong checksum")
        if header is None:
            if kind != b"IHDR" or length != 13:
                raise _Invalid("its first chunk is not IHDR")
            header = struct.unpack(">IIBBBBB", body)
            if not (0 < header[0] <= _PNG_MAX_SIDE and 0 < header[1] <= _PNG_MAX_SIDE):
                raise _Invalid("its size is not plausible")
            if header[2] not in _PNG_DEPTHS.get(header[3], ()):
                raise _Invalid("its combination of colour type and bit depth does not exist")
            if header[4] != 0 or header[5] != 0 or header[6] not in (0, 1):
                raise _Invalid("its compression, filter or interlace method does not exist")
            expected = _png_bytes(*header[:4], interlaced=bool(header[6]))
        elif kind == b"IDAT":
            while body:  # in small steps, so a decompression bomb stays harmless
                unpacked += len(pixels.decompress(body, 1 << 20))
                body = pixels.unconsumed_tail
                if unpacked > expected:
                    raise _Invalid("it has more pixel data than its size allows")
        elif kind == b"IEND":
            break
    if not pixels.eof or unpacked != expected:
        raise _Invalid("its pixel data is incomplete")
    return {"width": header[0], "height": header[1]}


def _png_bytes(width: int, height: int, depth: int, colour: int, *, interlaced: bool) -> int:
    """How long the pixel data is when it is unpacked: every row starts with one extra byte."""
    total = 0
    for left, top, across, down in _ADAM7 if interlaced else ((0, 0, 1, 1),):
        columns, rows = (width - left + across - 1) // across, (height - top + down - 1) // down
        if columns > 0 and rows > 0:
            total += rows * ((columns * _PNG_CHANNELS[colour] * depth + 7) // 8 + 1)
    return total


def _check_wav(file: BinaryIO, size: int) -> dict[str, Any]:
    with wave.open(file) as audio:
        frames, rate, channels = audio.getnframes(), audio.getframerate(), audio.getnchannels()
        if not frames or not rate:
            raise _Invalid("it contains no sound")
        frame = channels * audio.getsampwidth()
        found = 0
        first = b""
        heard = False
        while part := audio.readframes(1 << 16):
            found += len(part)
            first = first or part[:frame]
            # The same value everywhere cannot be heard, whatever it is. Broken numbers end like that.
            heard = heard or part != first * (len(part) // frame)
        if found != frames * frame:
            raise _Invalid("it is shorter than its header says")
        if not heard:
            raise _Invalid("it is silent")
    return {"duration_s": round(frames / rate, 3), "sample_rate": rate, "channels": channels}


VALIDATORS: dict[str, tuple[str, Callable[[BinaryIO, int], dict[str, Any]]]] = {
    "image/png": (".png", _check_png),
    "audio/wav": (".wav", _check_wav),
}


class ArtifactStore:
    def __init__(self, directory: Path, staging: Path, *, max_bytes: int) -> None:
        self.directory = directory
        self._staging = staging
        self._max_bytes = max_bytes

    def open_staging(self, job_id: str) -> Path:
        path = self._staging / job_id
        self.discard(job_id)
        path.mkdir(mode=0o700)
        return path

    def discard(self, job_id: str) -> None:
        """As far as possible. The next start tries again."""
        path = self._staging / job_id
        shutil.rmtree(path, ignore_errors=True)
        if path.is_dir() and not path.is_symlink():
            _make_writable(path)
            shutil.rmtree(path, ignore_errors=True)

    def discard_leftovers(self, is_in_use: Callable[[str], bool]) -> None:
        for leftover in self._staging.iterdir():
            if not is_in_use(leftover.name):
                self.discard(leftover.name)

    def check(self, job: Job, drafts: tuple[Draft, ...]) -> list[Artifact]:
        """Validate everything, or nothing is accepted. Can take long, so it runs in a thread. That
        may go on after the job has given up on it, which is why it does not publish anything."""
        staging = self._staging / job.id
        target = self.directory / job.id
        checked = [self._validate(draft, staging) for draft in drafts]
        if len({draft.path.name for draft in drafts}) != len(drafts):
            raise _rejected("the backend named the same file twice")
        if not checked:
            return []
        accepted = staging / _ACCEPTED  # what else a backend has left in there is not published
        try:
            accepted.mkdir(mode=0o700)
        except FileExistsError:
            raise _rejected(f"{_ACCEPTED} is not a name for a backend to use") from None
        for draft in drafts:
            draft.path.rename(accepted / draft.path.name)
        artifacts = [
            Artifact(path=str(target / draft.path.name), media_type=draft.media_type, **facts)
            for draft, facts in zip(drafts, checked, strict=True)
        ]
        manifest = {
            "job_id": job.id,
            "capability": job.capability.value,
            "backend": job.backend,
            "simulated": job.simulated,
            "params": job.params,
            "artifacts": [a.model_dump() for a in artifacts],
        }
        how = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW
        with os.fdopen(os.open(accepted / "manifest.json", how, 0o600), "w", encoding="utf-8") as file:
            file.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        return artifacts

    def publish(self, job: Job) -> None:
        """All that was checked, in one step."""
        (self._staging / job.id / _ACCEPTED).rename(self.directory / job.id)

    def _validate(self, draft: Draft, staging: Path) -> dict[str, Any]:
        name = draft.path.name
        if draft.path.parent != staging:
            raise _rejected(f"{name} is not in the staging directory of the job")
        if draft.media_type not in VALIDATORS:
            raise _rejected(f"{name} is {draft.media_type}, for which there is no validator")
        suffix, check = VALIDATORS[draft.media_type]
        if draft.path.suffix.lower() != suffix or name.startswith(".") or name != plain(name):
            raise _rejected(f"{name} should be called something{suffix}")
        try:
            fd = os.open(draft.path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as exc:
            raise _rejected(f"{name} cannot be opened: {exc.strerror}") from None
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            os.close(fd)
            raise _rejected(f"{name} is not a regular file")
        with os.fdopen(fd, "rb") as file:
            if not 0 < info.st_size <= self._max_bytes:
                raise _rejected(f"{name} has {info.st_size} bytes; 1 to {self._max_bytes} are accepted")
            try:
                details = check(file, info.st_size)
            except (_Invalid, zlib.error, wave.Error, EOFError, struct.error, RuntimeError) as exc:
                reason = str(exc) or "one of its parts is longer than the file"  # says ``wave`` like that
                raise _rejected(f"{name} is not a valid {draft.media_type} file: {reason}") from None
            for key, wanted in (draft.expect or {}).items():
                if details.get(key) != wanted:
                    raise _rejected(f"{name} has {key} {details.get(key)}, expected {wanted}")
            file.seek(0)
            digest = hashlib.file_digest(file, "sha256").hexdigest()
            os.fchmod(fd, 0o600)
        return {"bytes": info.st_size, "sha256": digest, "details": details}


def _make_writable(directory: Path) -> None:
    """Some programs leave read-only directories behind. Links are left alone, because what they
    point to belongs to somebody else."""
    with contextlib.suppress(OSError):
        directory.chmod(0o700)
    for path, names, _ in os.walk(directory):  # looks into them only after this has seen their names
        for inside in (Path(path, name) for name in names):
            if not inside.is_symlink():
                with contextlib.suppress(OSError):
                    inside.chmod(0o700)


def check_output(output: Any) -> dict[str, Any]:
    """What is not a file is stored and passed on as JSON, so it has to be that, and not huge."""
    try:
        text = json.dumps(output, allow_nan=False, ensure_ascii=False).encode()
        checked = json.loads(text)
    except (TypeError, ValueError, RecursionError) as exc:
        raise _rejected(f"its structured part is not JSON: {exc}") from None
    if len(text) > _MAX_OUTPUT_BYTES:
        raise _rejected(f"its structured part has {len(text)} bytes and should be a file instead")
    if not isinstance(checked, dict):
        raise _rejected("its structured part is not an object with names and values")
    if _is_deeper_than(_MAX_OUTPUT_DEPTH, checked):
        raise _rejected(f"its structured part is nested more than {_MAX_OUTPUT_DEPTH} levels deep")
    return checked


def _is_deeper_than(levels: int, value: Any) -> bool:
    if not isinstance(value, dict | list):
        return False
    inside = value.values() if isinstance(value, dict) else value
    return levels == 0 or any(_is_deeper_than(levels - 1, v) for v in inside)


def _rejected(reason: str) -> OrchestratorError:
    return OrchestratorError(ErrorCode.INVALID_ARTIFACT, f"the output was rejected: {reason}")
