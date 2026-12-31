"""Running ComfyUI locally, and the FLUX.2 [klein] 4B image backend.

Every job gets a ComfyUI of its own, which ends with it. That costs a few seconds each time. In
return nothing of it stays on the card, whatever state it was in.
"""

from __future__ import annotations

import asyncio
import os
import re
from functools import partial
from pathlib import Path
from typing import Annotated, Any, ClassVar

from pydantic import Field, field_validator

from local_ai_orchestrator import loopback, paths
from local_ai_orchestrator.aio import on_disk
from local_ai_orchestrator.artifacts import Draft
from local_ai_orchestrator.backends.base import (
    Availability,
    Backend,
    BackendContext,
    JobRun,
    Options,
    Result,
    failed,
)
from local_ai_orchestrator.backends.process import SupervisedProcess
from local_ai_orchestrator.capabilities import Capability, ImageEdit, ImageGenerate, Params
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.resources.manager import Requirements
from local_ai_orchestrator.resources.probe import NvidiaGpuProbe

_PYTHON = "venv/bin/python"
_PROGRAM = "app/main.py"
_FLAGS = (
    "--disable-all-custom-nodes",
    "--offline",
    "--disable-auto-launch",
    "--disable-assets",
    "--disable-product-tips",
    "--disable-metadata",  # otherwise the prompt is in every picture that is passed on
    "--database-url=sqlite:///:memory:",
    "--preview-method=none",
    "--cache-none",
)
_SWITCHES = (
    "cpu-vae",
    "disable-comfy-compiler",
    "disable-cuda-graphs",
    "disable-cuda-malloc",
    "disable-dynamic-vram",
    "disable-pinned-memory",
    "fast-disk",
    "lowvram",
    "novram",
)
_AMOUNTS = ("reserve-vram", "vram-headroom")
_SMALL_FILES = ("flux-2-klein-4b-fp8.safetensors", "qwen_3_4b_fp4_flux2.safetensors")
"""What the installer brings with ``--small``."""
_INSTALLED_PYTORCH = re.compile(r"^torch==([A-Za-z0-9.+!_-]{1,60})$", re.MULTILINE)
_MOST_PACKAGES = 64 * 1024
_HAS_PAINTED = "+rocm"
"""The PyTorch that this backend has painted with, on the RX 9070 XT. Nobody has seen another one do it."""
_STEPS = 4  # what this model was distilled for
_EDITED_MEGAPIXELS = 1.0
_JOB = re.compile(r"[0-9a-f-]{36}")  # these two are all that is taken from an answer into a path
_PICTURE = re.compile(r"image_\d+_\.png")
_POLL_S = 0.25
_ANSWER_S = 30.0  # ComfyUI also answers late while it loads a model
_BLANK = 100
"""Fewer bytes than one for so many pixels means a single colour: broken numbers end as black."""
_WITH_LESS = (
    "A smaller card needs other files and other options of this backend, and less RAM goes with them: "
    "docs/backends/comfyui.md, Smaller cards."
)


ModelFile = Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*\.safetensors$", max_length=200)]
MemoryFlag = Annotated[
    str, Field(pattern=rf"^--(({'|'.join(_SWITCHES)})|({'|'.join(_AMOUNTS)})=[0-9]{{1,3}}(\.[0-9]+)?)$")
]


class ComfyOptions(Options):
    directory: Path = Field(default_factory=lambda: paths.default_data_dir() / "comfyui")
    """Where ``scripts/install-comfyui.sh`` has put everything."""
    memory_flags: tuple[MemoryFlag, ...] = (
        "--disable-dynamic-vram",
        "--disable-cuda-graphs",
        "--reserve-vram=1.0",  # for the desktop
    )
    ram_mib: int = Field(9_000, ge=0)

    @field_validator("directory")
    @classmethod
    def _expand(cls, value: Path) -> Path:
        return paths.absolute(value)

    @property
    def files(self) -> tuple[str, ...]:
        """What has to be in the directory."""
        return (_PYTHON, _PROGRAM, "installed.txt")

    def denied(self) -> Path | None:
        root = self.directory
        rights = [
            (root, os.W_OK),
            (root / _PYTHON, os.X_OK),
            *((root / part, os.R_OK) for part in self.files),
        ]
        return next((path for path, right in rights if not os.access(path, right)), None)


class ComfyUiOptions(ComfyOptions):
    """The defaults are what was tried on the RX 9070 XT. For a smaller card see docs/backends/comfyui.md, and
    for one of NVIDIA docs/nvidia.md."""

    diffusion_model: ModelFile = "flux-2-klein-4b.safetensors"
    text_encoder: ModelFile = "qwen_3_4b.safetensors"
    vae: ModelFile = "flux2-vae.safetensors"
    vram_mib: int = Field(11_000, ge=1)
    """Enough for the largest picture. ComfyUI takes up to 14 GB if they are free."""

    @property
    def files(self) -> tuple[str, ...]:
        return (
            *super().files,
            f"models/diffusion_models/{self.diffusion_model}",
            f"models/text_encoders/{self.text_encoder}",
            f"models/vae/{self.vae}",
        )


class ComfyBackend(Backend):
    """One local server per job. Subclasses supply the workflow and check its outputs."""

    options: ComfyOptions

    def __init__(self, name: str, options: Any, context: BackendContext) -> None:
        super().__init__(name, options, context)
        self._process: SupervisedProcess | None = None
        self._port = 0
        self._arguments: list[str] = []

    async def start(self, run: JobRun) -> None:
        root, staging = self.options.directory, run.staging_dir
        home = root / "home"  # the drivers keep compiled kernels there, which makes the next start faster
        await on_disk(partial(home.mkdir, exist_ok=True), f"{home} could not be made")
        self._port = loopback.free_port()
        self._arguments = [
            str(root / _PROGRAM),
            "--listen=127.0.0.1",
            f"--port={self._port}",
            f"--models-directory={root / 'models'}",
            f"--user-directory={home}",
            *(f"--{kind}-directory={staging}" for kind in ("input", "output", "temp")),
            *_FLAGS,
            *self.options.memory_flags,
        ]
        self._process = SupervisedProcess(
            [str(root / _PYTHON), *self._arguments],
            owner=run.job_id,
            log_file=self.context.log_dir / f"{run.job_id}.{self.name}.log",
            env={"HOME": str(home), "TMPDIR": str(staging), "HF_HUB_OFFLINE": "1"},
            cwd=root / "app",
        )
        await self._process.start()

    async def is_ready(self) -> bool:
        """Somebody else may have taken the port in the meantime. Ours tells how it was started."""
        try:
            _, reply = await loopback.call_json(self._port, "GET", "/api/system_stats", timeout_s=2)
        except loopback.Unreachable:
            return False
        match reply:
            case {"system": {"argv": arguments}} if arguments == self._arguments:
                return True
        return False

    async def unexpected_exit(self) -> str:
        assert self._process is not None
        return await self._process.exit_description()

    async def _outputs(self, workflow: Workflow) -> dict[str, Any]:
        """The job timeout also bounds polling when ComfyUI stops answering."""
        try:
            status, reply = await loopback.call_json(
                self._port, "POST", "/api/prompt", body={"prompt": workflow}, timeout_s=_ANSWER_S
            )
        except loopback.Unreachable as exc:
            raise failed(self.name, "did not take the job", str(exc)) from None
        job = str(reply.get("prompt_id"))
        if not _JOB.fullmatch(job):
            raise failed(self.name, f"refused the job with status {status}", str(reply))
        while True:
            await asyncio.sleep(_POLL_S)
            try:
                _, history = await loopback.call_json(
                    self._port, "GET", f"/api/history/{job}", timeout_s=_ANSWER_S
                )
            except loopback.Unreachable:
                continue  # busy, or dead, and then unexpected_exit() knows
            match history.get(job):
                case None:
                    continue
                case {"status": {"status_str": "success"}, "outputs": dict() as outputs}:
                    return outputs
                case {"status": {"messages": [*_, ["execution_error", {**error}]]}}:
                    where = f"{error.get('exception_type')} in {error.get('node_type')}"
                    raise failed(self.name, f"gave up: {where}", str(error.get("exception_message")))
                case other:
                    raise failed(self.name, "did not complete the workflow", str(other))

    async def stop(self) -> None:
        if self._process is not None:
            await self._process.stop()


class ComfyUi(ComfyBackend):
    kind = "comfyui"
    capabilities: ClassVar = frozenset({Capability.IMAGE_GENERATE, Capability.IMAGE_EDIT})
    options_model = ComfyUiOptions
    summary = "New pictures and changes to existing ones, with ComfyUI and FLUX.2 [klein] 4B."
    options: ComfyUiOptions

    def availability(self) -> tuple[Availability, str]:
        root, files = self.options.directory, self.options.files
        if missing := [part for part in files if not (root / part).is_file()]:
            script = "scripts/install-comfyui.sh"
            script += " --nvidia" * isinstance(self.context.gpu, NvidiaGpuProbe)
            script += " --small" * any(Path(part).name in _SMALL_FILES for part in files)
            what = f"{missing[0]} is missing in {root}"
            return Availability.UNAVAILABLE, f"{what}; {script} installs everything"
        if closed := self.options.denied():
            return Availability.UNAVAILABLE, f"this user is not allowed to use {closed}"
        pytorch = _installed_pytorch(root)
        if _HAS_PAINTED not in pytorch:
            what = f"PyTorch {pytorch}" if pytorch else "a PyTorch that installed.txt does not name"
            guide = "docs/nvidia.md" if "+cu" in pytorch else "docs/backends/comfyui.md"
            return Availability.UNTRIED, f"nobody has seen it paint with {what} yet, see {guide}"
        return Availability.AVAILABLE, ""

    def requirements(self, capability: Capability, params: Params) -> Requirements:
        assert isinstance(params, ImageGenerate | ImageEdit)
        if params.workflow is not None:
            raise _unsupported(f"{self.name} has no workflows to choose from", "Leave out workflow.")
        if isinstance(params, ImageEdit) and params.strength is not None:
            raise _unsupported(
                f"{self.name} cannot be told by a number how much to change",
                "Leave out strength, and say in the prompt what changes and what stays as it is.",
            )
        return Requirements(self.options.vram_mib, self.options.ram_mib, with_less=_WITH_LESS)

    async def execute(self, run: JobRun) -> Result:
        params = run.params
        assert isinstance(params, ImageGenerate | ImageEdit)
        outputs = await self._outputs(_workflow(params, self.options))
        match outputs:
            case {"save": {"images": [{"filename": str(name)}]}} if _PICTURE.fullmatch(name):
                found = run.staging_dir / name
            case _:
                raise failed(self.name, "ended without a picture", str(outputs))
        picture = run.staging_dir / "image.png"
        try:
            size = await on_disk(partial(_take, found, picture), "the picture could not be read")
        except OSError as exc:
            raise failed(self.name, "named a picture that cannot be read", str(exc)) from None
        if isinstance(params, ImageGenerate):
            pixels, expect = params.width * params.height, {"width": params.width, "height": params.height}
        else:
            pixels, expect = int(_EDITED_MEGAPIXELS * 1024 * 1024), None
        if size < pixels / _BLANK:
            raise OrchestratorError(
                ErrorCode.INVALID_ARTIFACT, f"{self.name} made a picture of a single colour", retryable=True
            )
        return Result((Draft(picture, "image/png", expect),))


def _installed_pytorch(root: Path) -> str:
    """Its version, as the installer has written it down. Which kind of card it is made for is part of it, and
    that is all there is to know about the card without asking a driver."""
    try:
        with (root / "installed.txt").open(encoding="utf-8", errors="replace") as packages:
            found = _INSTALLED_PYTORCH.search(packages.read(_MOST_PACKAGES))
    except OSError:
        return ""
    return found[1] if found else ""


def _take(found: Path, picture: Path) -> int:
    found.rename(picture)
    return picture.stat().st_size


def _unsupported(message: str, hint: str) -> OrchestratorError:
    return OrchestratorError(ErrorCode.INVALID_REQUEST, message, hint=hint)


Link = list[Any]
"""The name of a node and the number of its output."""


class Workflow(dict[str, dict[str, Any]]):
    """Named nodes in the format of ComfyUI's API."""

    def add(self, name: str, kind: str, **inputs: Any) -> Link:
        self[name] = {"class_type": kind, "inputs": inputs}
        return [name, 0]


def _workflow(params: ImageGenerate | ImageEdit, files: ComfyUiOptions) -> Workflow:
    """ComfyUI's own templates for this model. What a client has said only appears as the value of
    an input, and which nodes run does not depend on it."""
    flow = Workflow()
    model = flow.add("model", "UNETLoader", unet_name=files.diffusion_model, weight_dtype="default")
    clip = flow.add(
        "text encoder", "CLIPLoader", clip_name=files.text_encoder, type="flux2", device="default"
    )
    vae = flow.add("vae", "VAELoader", vae_name=files.vae)
    wanted = flow.add("prompt", "CLIPTextEncode", clip=clip, text=params.prompt)
    unwanted = flow.add("nothing", "ConditioningZeroOut", conditioning=wanted)
    width: int | Link
    height: int | Link
    if isinstance(params, ImageEdit):
        file = flow.add("file", "LoadImage", image=params.input_image.name)
        frame = flow.add("first frame", "ImageFromBatch", image=file, batch_index=0, length=1)
        original = flow.add(
            "original",
            "ImageScaleToTotalPixels",
            image=_on_white(flow, frame, transparency=[file[0], 1]),
            upscale_method="lanczos",
            megapixels=_EDITED_MEGAPIXELS,
            resolution_steps=16,
        )
        size, _ = flow.add("size", "GetImageSize", image=original)
        width, height = [size, 0], [size, 1]
        seen = flow.add("seen", "VAEEncode", pixels=original, vae=vae)
        wanted = flow.add("change", "ReferenceLatent", conditioning=wanted, latent=seen)
        unwanted = flow.add("no change", "ReferenceLatent", conditioning=unwanted, latent=seen)
    else:
        width, height = params.width, params.height
    canvas = flow.add("canvas", "EmptyFlux2LatentImage", width=width, height=height, batch_size=1)
    painted = flow.add(
        "painted",
        "SamplerCustomAdvanced",
        noise=flow.add("noise", "RandomNoise", noise_seed=params.seed),
        guider=flow.add("guider", "CFGGuider", model=model, positive=wanted, negative=unwanted, cfg=1.0),
        sampler=flow.add("sampler", "KSamplerSelect", sampler_name="euler"),
        sigmas=flow.add("steps", "Flux2Scheduler", steps=params.steps or _STEPS, width=width, height=height),
        latent_image=canvas,
    )
    picture = flow.add("picture", "VAEDecode", samples=painted, vae=vae)
    flow.add("save", "SaveImage", images=picture, filename_prefix="image")
    return flow


def _on_white(flow: Workflow, picture: Link, *, transparency: Link) -> Link:
    """The model does not know transparency, and what is hidden under it is black in most files."""
    size, _ = flow.add("size of the file", "GetImageSize", image=picture)
    white = flow.add("white", "EmptyImage", width=[size, 0], height=[size, 1], batch_size=1, color=0xFFFFFF)
    return flow.add(
        "on white",
        "ImageCompositeMasked",
        destination=picture,
        source=white,
        x=0,
        y=0,
        resize_source=False,
        mask=transparency,
    )
