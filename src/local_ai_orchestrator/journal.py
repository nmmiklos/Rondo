"""The recovery journal: what was about to be done to which service, on disk before it is done.

One append-only file per transition, one JSON object per line, flushed to the disk
before the action it announces. After a crash the last line tells how far things got.
The files hold no prompts and can be read with any pager.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from local_ai_orchestrator import wire
from local_ai_orchestrator.logs import Log

log = Log(__name__)
FORMAT = 1
_SUFFIX = ".jsonl"
_BOOT_ID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")


class TransitionState(StrEnum):
    PLANNED = "planned"
    RELEASING_SERVICES = "releasing_services"
    SERVICES_RELEASED = "services_released"
    STARTING_BACKEND = "starting_backend"
    BACKEND_READY = "backend_ready"
    EXECUTING = "executing"
    EXECUTED = "executed"
    STOPPING_BACKEND = "stopping_backend"
    BACKEND_STOPPED = "backend_stopped"
    RESTORING_SERVICES = "restoring_services"
    RESTORE_FAILED = "restore_failed"
    RECOVERING = "recovering"
    COMPLETED = "completed"


S = TransitionState
UNLOADED, NOT_LOADED, KEPT, LOADED = "unloaded", "not_loaded", "kept", "loaded"
"""The ``result`` in a note about a ``service``: what is known about it for certain."""
FREE_VRAM = "free_vram_mib"
AWAY_FOR = "llm_is_away_for"
"""In the header: the job that had already unloaded the LLM, and brings it back."""
_CLEAN_UP = {S.STOPPING_BACKEND, S.RECOVERING}

ALLOWED: dict[TransitionState, frozenset[TransitionState]] = {
    S.PLANNED: frozenset({S.RELEASING_SERVICES, S.STARTING_BACKEND, S.COMPLETED, S.RECOVERING}),
    S.RELEASING_SERVICES: frozenset({S.SERVICES_RELEASED, S.RESTORING_SERVICES, S.RECOVERING}),
    S.SERVICES_RELEASED: frozenset({S.STARTING_BACKEND, S.RESTORING_SERVICES, S.RECOVERING}),
    S.STARTING_BACKEND: frozenset({S.BACKEND_READY, *_CLEAN_UP}),
    S.BACKEND_READY: frozenset({S.EXECUTING, *_CLEAN_UP}),
    S.EXECUTING: frozenset({S.EXECUTED, *_CLEAN_UP}),
    S.EXECUTED: frozenset(_CLEAN_UP),
    S.STOPPING_BACKEND: frozenset({S.BACKEND_STOPPED, S.RECOVERING}),
    S.BACKEND_STOPPED: frozenset({S.STARTING_BACKEND, S.RESTORING_SERVICES, S.COMPLETED, S.RECOVERING}),
    S.RESTORING_SERVICES: frozenset({S.COMPLETED, S.RESTORE_FAILED, S.RECOVERING}),
    S.RESTORE_FAILED: frozenset({S.RESTORING_SERVICES, S.COMPLETED, S.RECOVERING}),
    S.RECOVERING: frozenset({S.RECOVERING, S.RESTORING_SERVICES, S.COMPLETED}),
    S.COMPLETED: frozenset(),
}


class IllegalTransition(Exception):
    """A bug in the caller: the journal would no longer describe reality."""


@dataclass(frozen=True)
class Entry:
    at: float
    state: TransitionState | None
    note: str | None
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"at": round(self.at, 3)}
        if self.state is not None:
            out["state"] = self.state.value
        if self.note is not None:
            out["note"] = self.note
        if self.data:
            out["data"] = self.data
        return out


class Transition:
    """One journal file. ``record`` announces a step, ``note`` adds a fact."""

    def __init__(self, path: Path, entries: list[Entry], *, torn: bool = False, damage: str = "") -> None:
        self.path = path
        self.entries = entries
        self.damage = damage
        """What is wrong with the file, if something that was once written cannot be read."""
        self._torn = torn
        """The file may end in the middle of a line, which must not swallow the next one."""

    @property
    def id(self) -> str:
        return self.path.name.removesuffix(_SUFFIX)

    @property
    def state(self) -> TransitionState:
        return next(e.state for e in reversed(self.entries) if e.state is not None)

    @property
    def is_finished(self) -> bool:
        return self.state is S.COMPLETED

    @property
    def header(self) -> dict[str, Any]:
        return self.entries[0].data

    @property
    def announced_services(self) -> list[str]:
        """Every service that was going to be unloaded.

        If the file is damaged, that line may be the missing one. The later steps repeat the
        names, the notes tell what was done to each of them, and the plan lists every service
        that was going to be told to unload when the job began.
        """
        names: list[str] = []
        for entry in self.entries:
            if entry.state in (S.RELEASING_SERVICES, S.RESTORING_SERVICES):
                names += entry.data.get("services", [])
            elif "service" in entry.data:
                names.append(entry.data["service"])
        if self.damage and "plan" in self.header:
            names += _planned_services(self.header["plan"])
        return list(dict.fromkeys(names))

    @property
    def released_services(self) -> list[str]:
        """What has to be put back: everything announced, except what certainly was not
        unloaded by us. Without a note about it, it may have been."""
        untouched = self._services_with((KEPT, NOT_LOADED))
        return [name for name in self.announced_services if name not in untouched]

    @property
    def unanswered_services(self) -> list[str]:
        """Told to unload, without a word about how that ended: it may still happen."""
        answered = self._services_with((KEPT, NOT_LOADED, UNLOADED, LOADED))
        return [name for name in self.announced_services if name not in answered]

    def _services_with(self, results: tuple[str, ...]) -> set[str]:
        return {e.data["service"] for e in self.entries if e.data.get("result") in results}

    @property
    def lost_track(self) -> bool:
        """Damaged so badly that it does not tell any more which services were unloaded."""
        return bool(self.damage) and "plan" not in self.header and not self.announced_services

    def model_of(self, service: str) -> str | None:
        """Which model ``service`` had when it was told to unload it."""
        for entry in self.entries:
            if isinstance(models := entry.data.get("models"), dict) and models.get(service):
                return str(models[service])
        return None

    @property
    def backend(self) -> str | None:
        """Named at the beginning and again when it is started."""
        return next((str(e.data["backend"]) for e in self.entries if "backend" in e.data), None)

    @property
    def backend_was_started(self) -> bool:
        return bool(self.damage) or any(e.state is S.STARTING_BACKEND for e in self.entries)

    @property
    def is_from_another_boot(self) -> bool:
        """Only if that is certain. Otherwise it is better to look for leftovers and to load the
        LLM without need than to leave both undone."""
        before, now = self.header.get("boot_id"), boot_id()
        return isinstance(before, str) and bool(_BOOT_ID.fullmatch(before)) and now not in (None, before)

    @property
    def is_away_for(self) -> str | None:
        owner = self.header.get(AWAY_FOR)
        return owner if isinstance(owner, str) else None

    @property
    def llm(self) -> str | None:
        """What had become of the LLM when this was completed."""
        llm = self.entries[-1].data.get("llm")
        return llm if self.is_finished and isinstance(llm, str) else None

    @property
    def free_vram_mib(self) -> dict[str, int]:
        """What was free when each step was written down, as far as it was measured."""
        measured = {e.state.value: e.data.get(FREE_VRAM) for e in self.entries if e.state is not None}
        if isinstance(plan := self.header.get("plan"), dict):
            measured[S.PLANNED.value] = plan.get(FREE_VRAM)
        return {state: mib for state, mib in measured.items() if isinstance(mib, int)}

    def record(self, state: TransitionState, **data: Any) -> None:
        """Write ``state`` durably. Raises if that fails, so the announced action must not follow."""
        if state not in ALLOWED[self.state]:
            raise IllegalTransition(f"{self.id}: {self.state} -> {state}")
        self._write_state(state, data)

    def record_if_possible(self, state: TransitionState, **data: Any) -> bool:
        """For clean-up. Never raises: putting the LLM back matters more than writing down that
        it happens, and more than the order of the steps, although a wrong one is a bug.
        Returns whether it is on the disk."""
        if self.is_finished:
            log.error("journal.already_finished", transition=self.id, state=state.value)
            return False
        if state not in ALLOWED[self.state]:
            log.error("journal.wrong_order", transition=self.id, before=self.state.value, state=state.value)
        try:
            self._write_state(state, data)
        except OSError as exc:
            self.entries.append(Entry(time.time(), state, None, data))
            log.error("journal.write_failed", transition=self.id, state=state.value, error=str(exc))
            return False
        return True

    def _write_state(self, state: TransitionState, data: dict[str, Any]) -> None:
        # A copy: what the caller does with its lists afterwards must not change what was said.
        self._append(Entry(time.time(), state, None, wire.plain(data)))
        log.info("transition.state", transition=self.id, state=state.value, **data)

    def note(self, text: str, **data: Any) -> None:
        """Never raises. A fact that cannot be written down still counts in this process."""
        entry = Entry(time.time(), None, text, data)
        try:
            self._append(entry)
        except OSError as exc:
            self.entries.append(entry)
            log.error("journal.write_failed", transition=self.id, note=text, error=str(exc))
        log.info("transition.note", transition=self.id, note=text, **data)

    def _append(self, entry: Entry) -> None:
        line = wire.encode(entry.to_dict()) + b"\n"
        if self._torn:
            line = b"\n" + line
        self._torn = True  # until it is known to be complete
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        try:
            if os.write(fd, line) != len(line):
                raise OSError(f"{self.path}: only part of the line could be written")
            self._torn = False
            os.fsync(fd)
        finally:
            os.close(fd)
        self.entries.append(entry)

    def to_dict(self, *, entries: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "transition_id": self.id,
            "state": self.state.value,
            "finished": self.is_finished,
            "released_services": self.released_services,
            "started_at": self.entries[0].at,
            "updated_at": self.entries[-1].at,
        }
        if free := self.free_vram_mib:
            out[FREE_VRAM] = free
        if self.damage:
            out["damage"] = self.damage
        if entries:
            out["entries"] = [e.to_dict() for e in self.entries]
        return out


class Journal:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def begin(self, transition_id: str, **header: Any) -> Transition:
        path = self.directory / f"{transition_id}{_SUFFIX}"
        if path.exists():
            raise IllegalTransition(f"{transition_id} already has a journal")
        transition = Transition(path, [])
        try:
            transition._append(
                Entry(time.time(), S.PLANNED, None, {"format": FORMAT, "boot_id": boot_id(), **header})
            )
            directory = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                os.fsync(directory)  # the new file name itself must survive, too
            finally:
                os.close(directory)
        except OSError:
            with contextlib.suppress(OSError):
                path.unlink()  # nothing has been done yet, so nothing is left to finish
            raise
        return transition

    def load(self, transition_id: str) -> Transition | None:
        path = self.directory / f"{transition_id}{_SUFFIX}"
        return self._read(path) if path.parent == self.directory else None

    def __iter__(self) -> Iterator[Transition]:
        """All readable transitions, oldest first (identifiers start with the time)."""
        for path in sorted(self.directory.glob(f"*{_SUFFIX}")):
            if (transition := self._read(path)) is not None:
                yield transition

    def unfinished(self) -> list[Transition]:
        return [t for t in self if not t.is_finished]

    def set_aside(self, transition: Transition) -> None:
        """Out of the way, but still there to be looked at. Works even if it cannot be read."""
        transition.path.rename(transition.path.with_suffix(".damaged"))

    def prune(self, keep: int) -> None:
        finished = [t for t in self if t.is_finished]
        for transition in finished[: max(0, len(finished) - keep)]:
            transition.path.unlink(missing_ok=True)

    @staticmethod
    def _read(path: Path) -> Transition | None:
        """``None`` if nothing can have happened, because ``begin`` did not finish its only line.

        Whatever else is wrong with a file, it is never passed over: an LLM may be waiting for
        it. What can still be read counts, and ``damage`` says what is missing.
        """
        entries: list[Entry] = []
        state: TransitionState | None = None
        damage = ""
        try:
            content = path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError as exc:
            log.error("journal.unreadable", path=str(path), error=str(exc))
            reason = f"it cannot be read: {exc.strerror}"
            return Transition(path, [Entry(0.0, S.PLANNED, None)], torn=True, damage=reason)
        lines = content.split(b"\n")
        for number, line in enumerate(lines, start=1):
            if not line:
                continue
            try:
                entry = _parse(line)
            except Exception as exc:  # noqa: BLE001 - whatever is wrong with it, the others count
                log.warning("journal.bad_line", path=str(path), line=number, error=str(exc))
                # The last line may be cut off: the power went while it was being written, so
                # what it announces was never started. Every other line was once complete.
                if number < len(lines):
                    damage = damage or f"line {number} is not a journal entry"
                continue
            if not entries and entry.state is not S.PLANNED:
                damage = damage or "its first line is missing"
                entries.append(Entry(entry.at, S.PLANNED, None))
            elif not _can_follow(entry, state):
                damage = damage or f"a step is missing before line {number}"
            entries.append(entry)
            state = entry.state or state
        if not entries:
            if sum(map(bool, lines)) <= 1:
                log.warning("journal.empty", path=str(path))
                return None
            entries.append(Entry(0.0, S.PLANNED, None))
        return Transition(path, entries, torn=not content.endswith(b"\n"), damage=damage)


def _parse(line: bytes) -> Entry:
    """Checks the shape of what the recovery relies on, not only that it is JSON."""
    raw = json.loads(line)
    if not isinstance(raw, dict) or not isinstance(data := raw.get("data", {}), dict):
        raise TypeError("not an object")
    state = TransitionState(raw["state"]) if "state" in raw else None
    if state is S.RELEASING_SERVICES or "services" in data:
        _check_names(data["services"])
    if "result" in data or "service" in data:
        _check_names([data["service"]])
    if state is S.PLANNED and "plan" in data:
        _check_names(data["plan"]["services_to_unload"])
        _check_names(data["plan"].get("services_to_ask", []))
    return Entry(float(raw["at"]), state, raw.get("note"), data)


def _planned_services(plan: dict[str, Any]) -> list[Any]:
    return [*plan["services_to_unload"], *plan.get("services_to_ask", [])]


def _can_follow(entry: Entry, state: TransitionState | None) -> bool:
    if entry.state is None:  # what is done to a service has been announced before
        return state is not S.PLANNED or "service" not in entry.data
    return state is None or entry.state in ALLOWED[state]


def _check_names(value: Any) -> None:
    if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
        raise ValueError("not a list of services")


def boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    except OSError:
        return None
