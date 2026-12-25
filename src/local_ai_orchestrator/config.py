"""One TOML file, validated completely before anything is touched.

Touching a real LLM service takes two separate decisions: ``mode = "live"`` for the
whole program, and ``allow_control = true`` for that service. Without a configuration
file the result is a self-contained simulation.
"""

from __future__ import annotations

import ipaddress
import re
import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from local_ai_orchestrator import paths
from local_ai_orchestrator.capabilities import Name, explain
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError

Seconds = Annotated[float, Field(gt=0, le=86_400)]
SecondsOrNever = Annotated[float, Field(ge=0, le=86_400)]
Mib = Annotated[int, Field(ge=0, le=1_048_576)]
Attempts = Annotated[int, Field(ge=1, le=10)]


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(Section):
    state_dir: Path = Field(default_factory=paths.default_state_dir)
    runtime_dir: Path = Field(default_factory=paths.default_runtime_dir)
    artifact_dir: Path = Field(default_factory=paths.default_artifact_dir)
    input_dirs: tuple[Path, ...] = ()
    """Where clients may name input files. Finished artifacts can always be used."""

    @field_validator("state_dir", "runtime_dir", "artifact_dir")
    @classmethod
    def _expand(cls, value: Path) -> Path:
        return paths.absolute(value)

    @field_validator("input_dirs")
    @classmethod
    def _expand_all(cls, value: tuple[Path, ...]) -> tuple[Path, ...]:
        return tuple(paths.absolute(p) for p in value)


class GpuConfig(Section):
    probe: Literal["mock", "amd", "nvidia", "torch"] = "mock"
    """``amd`` and ``nvidia`` ask the driver. ``torch`` asks PyTorch, which is there wherever ComfyUI
    paints, whoever has made the card."""
    pci_address: str | None = Field(None, pattern=r"^[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
    python: Path | None = None
    """For ``torch``: a Python that has PyTorch. Without it, the one of the ComfyUI that
    scripts/install-comfyui.sh has installed."""
    safety_margin_mib: Mib = 512
    mock_total_mib: Annotated[int, Field(ge=1, le=1_048_576)] = 16_304
    mock_baseline_mib: Mib = 300

    @field_validator("pci_address", mode="before")
    @classmethod
    def _as_linux_writes_it(cls, value: object) -> object:
        """nvidia-smi fills the first number up to eight digits, and uses capitals."""
        return re.sub("^0+(?=[0-9a-f]{4,}:)", "", value.lower()) if isinstance(value, str) else value

    @field_validator("python")
    @classmethod
    def _expand(cls, value: Path | None) -> Path | None:
        return value and paths.absolute(value)

    @model_validator(mode="after")
    def _one_way_to_choose_the_card(self) -> Self:
        if self.probe == "torch" and self.pci_address:
            raise ValueError(
                "pci_address is not used with probe = 'torch': PyTorch takes the card that ComfyUI takes"
            )
        if self.probe != "torch" and self.python:
            raise ValueError(f"python is only used with probe = 'torch', not with {self.probe!r}")
        return self


class LimitsConfig(Section):
    max_queued_jobs: int = Field(16, ge=1, le=1000)
    cpu_slots: int = Field(1, ge=1, le=64)
    min_available_ram_mib: Mib = 2048
    max_artifact_mib: int = Field(512, ge=1, le=16_384)
    keep_jobs: int = Field(500, ge=10, le=100_000)


class TimeoutsConfig(Section):
    resource_wait_s: Seconds = 900
    llm_idle_wait_s: Seconds = 120
    llm_unload_s: Seconds = 60
    llm_load_s: Seconds = 180
    llm_away_s: SecondsOrNever = 300
    """While the LLM is away, jobs that wait for the GPU run one after another. None begins any more
    when it has been away for this long. 0 brings it back after every job."""
    vram_release_s: Seconds = 30
    backend_start_s: Seconds = 180
    job_s: Seconds = 900
    backend_stop_s: Seconds = 30
    shutdown_grace_s: Seconds = 240


class RetriesConfig(Section):
    llm_load_attempts: Attempts = 3
    llm_load_backoff_s: Seconds = 3
    backend_start_attempts: Attempts = 2
    recovery_delays_s: tuple[Seconds, ...] = (30, 60, 120, 300, 600)
    """Pauses between background attempts after an LLM could not be restored."""


class ServiceConfig(Section):
    name: Name
    kind: Literal["strata", "mock"]
    model: str | None = Field(None, min_length=1, max_length=200)
    base_url: str | None = None
    api_key_file: Path | None = None
    expected_vram_mib: Mib = 0
    """What unloading frees. Lets a hopeless job fail before the LLM is touched. 0 = unknown."""
    allow_control: bool = False

    @field_validator("base_url")
    @classmethod
    def _loopback_only(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parts = urlsplit(value)
        host = parts.hostname or ""
        try:
            loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
            port = parts.port
        except ValueError:
            loopback, port = False, None
        extras = parts.username or parts.password or parts.query or parts.fragment or parts.path.strip("/")
        if parts.scheme != "http" or not loopback or not port or extras:
            raise ValueError("must look like http://127.0.0.1:8082 (loopback address and port, nothing else)")
        return f"http://{parts.netloc}"

    @field_validator("api_key_file")
    @classmethod
    def _expand(cls, value: Path | None) -> Path | None:
        return None if value is None else paths.absolute(value)

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if self.kind == "strata" and not (self.base_url and self.model):
            raise ValueError(
                "a strata service needs base_url and model; the model name proves it is the right server"
            )
        return self


class BackendConfig(Section):
    name: Name
    kind: Name
    enabled: bool = True
    start_timeout_s: Seconds | None = None
    job_timeout_s: Seconds | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    """Checked by the backend's own options model."""


def _demo_services() -> tuple[ServiceConfig, ...]:
    return (
        ServiceConfig(
            name="mock-llm", kind="mock", model="mock-llm", expected_vram_mib=15_000, allow_control=True
        ),
    )


def _demo_backends() -> tuple[BackendConfig, ...]:
    return (
        BackendConfig(name="mock-image", kind="mock-image"),
        BackendConfig(name="mock-speech", kind="mock-speech"),
        BackendConfig(name="comfyui", kind="comfyui"),
        BackendConfig(name="speech", kind="speech"),
        BackendConfig(name="music", kind="music"),
    )


class Config(Section):
    mode: Literal["dry-run", "live"] = "dry-run"
    log_level: Literal["debug", "info", "warning", "error"] = "info"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    gpu: GpuConfig = Field(default_factory=GpuConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    timeouts: TimeoutsConfig = Field(default_factory=TimeoutsConfig)
    retries: RetriesConfig = Field(default_factory=RetriesConfig)
    services: tuple[ServiceConfig, ...] = Field(default_factory=_demo_services)
    backends: tuple[BackendConfig, ...] = Field(default_factory=_demo_backends)

    @property
    def dry_run(self) -> bool:
        return self.mode == "dry-run"

    @property
    def simulated(self) -> bool:
        """GPU and LLM are not real. That is also possible in live mode, to try a real backend."""
        return self.dry_run or self.gpu.probe == "mock"

    @model_validator(mode="before")
    @classmethod
    def _no_demo_on_a_real_card(cls, data: Any) -> Any:
        """Whoever has a real card and names no LLM has none, and may want to paint only."""
        gpu = data.get("gpu") if isinstance(data, dict) and data.get("mode") == "live" else None
        if isinstance(gpu, dict) and gpu.get("probe", "mock") != "mock":
            return {"services": (), **data}
        return data

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        for what, names in (
            ("service", [s.name for s in self.services]),
            ("backend", [b.name for b in self.backends]),
        ):
            if repeated := sorted({n for n in names if names.count(n) > 1}):
                raise ValueError(f"{what} names must be unique: {', '.join(repeated)}")
        if self.mode == "live":
            simulated_gpu = self.gpu.probe == "mock"
            for service in self.services:
                if (service.kind == "mock") != simulated_gpu:
                    raise ValueError(
                        f"in live mode a {service.kind} service cannot be combined with gpu.probe = "
                        f"{self.gpu.probe!r}: unloading {service.name!r} would not change the measured VRAM"
                    )
        return self


def parse(data: dict[str, Any], source: str = "configuration") -> Config:
    try:
        return Config.model_validate(data)
    except ValidationError as exc:
        raise OrchestratorError(ErrorCode.INVALID_CONFIG, f"{source}: {explain(exc)}") from None


def load(path: Path | None = None) -> Config:
    """Read ``path``, or the default file. No default file means the built-in simulation."""
    file = path or paths.default_config_file()
    try:
        with file.open("rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError:
        if path is None:
            return Config()
        raise OrchestratorError(ErrorCode.INVALID_CONFIG, f"{file} does not exist") from None
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise OrchestratorError(ErrorCode.INVALID_CONFIG, f"{file}: {exc}") from None
    return parse(data, str(file))
