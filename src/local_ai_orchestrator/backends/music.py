"""Original music with ACE Music V1 Flash in a local ComfyUI."""

from __future__ import annotations

import re
import shutil
from functools import partial
from pathlib import Path
from typing import ClassVar

from pydantic import Field

from local_ai_orchestrator.aio import on_disk
from local_ai_orchestrator.artifacts import Draft
from local_ai_orchestrator.backends.base import Availability, JobRun, Result, failed
from local_ai_orchestrator.backends.comfyui import ComfyBackend, ComfyOptions, ModelFile, Workflow
from local_ai_orchestrator.backends.process import SupervisedProcess
from local_ai_orchestrator.capabilities import Capability, MusicGenerate, Params
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.resources.manager import Requirements

_CHECKPOINT = "ace_music_v1_flash_int8_convrot.safetensors"
_URL = f"https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/resolve/main/checkpoints/{_CHECKPOINT}"
_NO_FFMPEG = "needs ffmpeg on PATH to convert FLAC to WAV"
_FLAC = re.compile(r"music_[0-9]{5}\.flac")


class MusicOptions(ComfyOptions):
    checkpoint: ModelFile = _CHECKPOINT
    vram_mib: int = Field(13_500, ge=1)
    ram_mib: int = Field(10_000, ge=0)

    @property
    def files(self) -> tuple[str, ...]:
        return (*super().files, f"models/checkpoints/{self.checkpoint}")


class Music(ComfyBackend):
    kind = "music"
    capabilities: ClassVar = frozenset({Capability.MUSIC_GENERATE})
    options_model = MusicOptions
    summary = "Original instrumental music and songs with ACE Music V1 Flash and ComfyUI."
    options: MusicOptions

    def availability(self) -> tuple[Availability, str]:
        root = self.options.directory
        for part in self.options.files:
            if not (root / part).is_file():
                return Availability.UNAVAILABLE, f"{part} is missing in {root}. Default checkpoint: {_URL}"
        if closed := self.options.denied():
            return Availability.UNAVAILABLE, f"this user is not allowed to use {closed}"
        if not _ffmpeg():
            return Availability.UNAVAILABLE, _NO_FFMPEG
        return (
            Availability.UNTRIED,
            "ACE Music V1 Flash has run live trials, but stays untried until a listener confirms the vocals",
        )

    def requirements(self, capability: Capability, params: Params) -> Requirements:
        assert isinstance(params, MusicGenerate)
        if not params.prompt.strip():
            raise OrchestratorError(ErrorCode.INVALID_REQUEST, "music needs a non-empty caption in prompt")
        if len(params.prompt) + len(params.lyrics) > 4075:
            raise OrchestratorError(
                ErrorCode.INVALID_REQUEST,
                "prompt and lyrics together exceed 4075 characters "
                "(the model truncates at 4096 with a header)",
            )
        # MusicGenerate already caps duration_s at 300, so no further length check is needed here.
        return Requirements(self.options.vram_mib, self.options.ram_mib)

    async def execute(self, run: JobRun) -> Result:
        assert isinstance(run.params, MusicGenerate)
        ffmpeg = _ffmpeg()
        if not ffmpeg:
            raise failed(self.name, _NO_FFMPEG, "")
        workflow = _music_workflow(run.params, self.options)
        outputs = await self._outputs(_api_prompt(workflow))
        name = _flac_name(outputs)
        if not name:
            raise failed(self.name, "ended without a FLAC recording", str(outputs))
        source = run.staging_dir / name
        wav = run.staging_dir / "audio.wav"
        if not await on_disk(partial(_safe_files, source, wav), "could not check the staged audio"):
            raise failed(self.name, "cannot safely convert the staged FLAC recording", name)

        # The same job marker lets stop() reap both programs if conversion is cancelled.
        converter = SupervisedProcess(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "flac",
                "-i",
                str(source),
                "-map_metadata",
                "-1",
                "-c:a",
                "pcm_s16le",
                "-ac",
                "2",
                "-ar",
                "48000",
                str(wav),
            ],
            owner=run.job_id,
            log_file=self.context.log_dir / f"{run.job_id}.{self.name}.ffmpeg.log",
        )
        await converter.start()
        if await converter.wait() != 0:
            raise failed(self.name, "could not convert FLAC to WAV with ffmpeg", converter.tail())
        return Result((Draft(wav, "audio/wav"),))


def _ffmpeg() -> str | None:
    program = shutil.which("ffmpeg")
    return program if program and Path(program).is_absolute() else None


def _safe_files(source: Path, wav: Path) -> bool:
    return (
        not source.parent.is_symlink()
        and not source.is_symlink()
        and source.is_file()
        and not wav.is_symlink()
        and not wav.exists()
    )


def _flac_name(value: object) -> str | None:
    """Only take the basename produced by our fixed prefix, never a directory from history."""
    if isinstance(value, str):
        match = _FLAC.fullmatch(value)
        return match.group(0) if match else None
    if isinstance(value, dict | list):
        for item in value.values() if isinstance(value, dict) else value:
            if name := _flac_name(item):
                return name
    return None


def _music_workflow(params: MusicGenerate, options: MusicOptions) -> Workflow:
    flow = Workflow()
    model = flow.add("model", "CheckpointLoaderSimple", ckpt_name=options.checkpoint)
    song = dict(
        clip=["model", 1],
        caption=params.prompt,
        lyrics=params.lyrics,
        duration=params.duration_s,
        seed=params.seed,
    )
    abc = flow.add("score", "AceMusicFlashGenerateABC", **song, plan_mode={"plan_mode": "generate"})
    positive = flow.add(
        "music",
        "TextEncodeAceMusicFlash",
        **song,
        use_abc=False,
        plan_mode={"plan_mode": "use supplied plan"},
        plan=["score", 1],
        abc=abc,
    )
    latent = flow.add("latent", "EmptyAceMusicFlashLatentAudio", seconds=["music", 1], batch_size=1)
    negative = flow.add("nothing", "ConditioningZeroOut", conditioning=positive)
    samples = flow.add(
        "sample",
        "KSampler",
        model=model,
        seed=params.seed,
        steps=15,
        sampler_name="ab3",
        scheduler="simple",
        cfg=1.0,
        positive=positive,
        negative=negative,
        latent_image=latent,
        denoise=1.0,
    )
    # Without tiles this wanted 12.25 GiB at once on the RX 9070 XT, with tiles of 64 it was 6.12 GiB, and
    # both ran out of memory. That is 49 times what goes into the decoder's last layer, a 7x7 convolution,
    # so it depends on the tile and not on the length of the song. ComfyUI takes no tiles below 32, and the
    # overlap has to be smaller than the tile, or the step from one to the next is zero.
    audio = flow.add(
        "decode", "VAEDecodeAudioTiled", samples=samples, vae=["model", 2], tile_size=32, overlap=16
    )
    flow.add("save", "SaveAudioAdvanced", audio=audio, filename_prefix="music", format={"format": "flac"})
    return flow


def _api_prompt(flow: Workflow) -> Workflow:
    """ComfyUI v3 builds the DynamicCombo dictionaries from flat API inputs at execution time."""
    score, music, save = (flow[node]["inputs"] for node in ("score", "music", "save"))
    score["plan_mode"] = score["plan_mode"]["plan_mode"]
    score["max_abc_tokens"] = 8192  # required by prompt validation despite its Python default
    music["plan_mode"] = music["plan_mode"]["plan_mode"]
    music["plan_mode.plan"] = music.pop("plan")
    save["format"] = save["format"]["format"]
    return flow
