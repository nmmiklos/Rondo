"""Where things live. XDG locations, private to the user."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

from local_ai_orchestrator.errors import ErrorCode, OrchestratorError

APP = "local-ai-orchestrator"


def _xdg(variable: str, fallback: str) -> Path:
    value = os.environ.get(variable, "")
    # The XDG specification says relative values must be ignored.
    return Path(value) if value.startswith("/") else Path.home() / fallback


def absolute(value: Path) -> Path:
    """For paths in the configuration."""
    expanded = value.expanduser()
    if not expanded.is_absolute():
        raise ValueError("must be an absolute path or start with ~")
    return expanded


def default_config_file() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config") / APP / "config.toml"


def default_state_dir() -> Path:
    return _xdg("XDG_STATE_HOME", ".local/state") / APP


def default_data_dir() -> Path:
    return _xdg("XDG_DATA_HOME", ".local/share") / APP


def default_artifact_dir() -> Path:
    return default_data_dir() / "artifacts"


def default_runtime_dir() -> Path:
    """Locks and the socket. ``$XDG_RUNTIME_DIR`` is private, local and empty after a reboot."""
    value = os.environ.get("XDG_RUNTIME_DIR", "")
    return Path(value) / APP if value.startswith("/") else default_state_dir() / "run"


@dataclass(frozen=True)
class Paths:
    state_dir: Path
    runtime_dir: Path
    artifact_dir: Path

    @property
    def database(self) -> Path:
        return self.state_dir / "jobs.sqlite3"

    @property
    def journal_dir(self) -> Path:
        return self.state_dir / "journal"

    @property
    def log_dir(self) -> Path:
        """Output of backend processes."""
        return self.state_dir / "logs"

    @property
    def daemon_lock(self) -> Path:
        return self.state_dir / "daemon.lock"

    @property
    def socket(self) -> Path:
        return self.runtime_dir / "orchestrator.sock"

    @property
    def staging_dir(self) -> Path:
        """Inside the artifact directory, so accepting a file is an atomic rename."""
        return self.artifact_dir / ".staging"

    def create(self) -> None:
        for directory in (
            self.state_dir,
            self.journal_dir,
            self.log_dir,
            self.runtime_dir,
            self.artifact_dir,
            self.staging_dir,
        ):
            ensure_private_dir(directory)


def ensure_private_dir(path: Path) -> None:
    """Create ``path`` as 0700 and refuse one that somebody else controls."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise OrchestratorError(ErrorCode.INVALID_CONFIG, f"{path} is not a directory")
    if info.st_uid != os.getuid():
        raise OrchestratorError(ErrorCode.INVALID_CONFIG, f"{path} belongs to another user")
    if stat.S_IMODE(info.st_mode) & 0o077:
        path.chmod(0o700)
