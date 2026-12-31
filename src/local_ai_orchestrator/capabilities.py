"""What a client can ask for, independent of which backend does the work.

A backend says which of these capabilities it offers. Parameters are validated here,
before a job exists, so a backend never sees input that a model made up.
"""

from __future__ import annotations

import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_ai_orchestrator.errors import ErrorCode, OrchestratorError

_MAX_SEED = 2**32 - 1  # what common samplers accept, and exact in every JSON parser


class Capability(StrEnum):
    IMAGE_GENERATE = "image.generate"
    IMAGE_EDIT = "image.edit"
    SPEECH_SYNTHESIZE = "speech.synthesize"
    SPEECH_TRANSCRIBE = "speech.transcribe"
    MUSIC_GENERATE = "music.generate"


Prompt = Annotated[str, Field(min_length=1, max_length=4000)]
Side = Annotated[int, Field(ge=256, le=2048, multiple_of=16)]
Seed = Annotated[int | None, Field(ge=0, le=_MAX_SEED, description="Leave out for a random one.")]
Steps = Annotated[int | None, Field(ge=1, le=100, description="Leave out for the backend's default.")]
Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")]
Language = Annotated[str, Field(pattern=r"^[a-z]{2}$", description="ISO 639-1 code such as hu or en.")]
InputFile = Annotated[Path, Field(description="Absolute path of an existing local file.")]


@dataclass(frozen=True)
class FileKind:
    suffixes: tuple[str, ...]
    beginning: re.Pattern[bytes] = re.compile(b"")
    """What the first bytes of such a file look like, whatever its name says."""


_IMAGES = FileKind(
    (".png", ".jpg", ".jpeg", ".webp"),
    re.compile(rb"\x89PNG\r\n\x1a\n|\xff\xd8\xff|RIFF.{4}WEBP", re.DOTALL),
)
_SOUNDS = FileKind((".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a"))


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    input_files: ClassVar[Mapping[str, FileKind]] = {}
    """The fields that name a file to read, and the kinds of files they accept. See inputs.py."""


class ImageGenerate(Params):
    prompt: Prompt = Field(
        description="Everything there is to see, in exact and detailed English prose, 150 to 220 words. "
        "The model adds nothing of its own."
    )
    width: Side = 1024
    height: Side = 1024
    seed: Seed = None
    steps: Steps = None
    workflow: Name | None = Field(None, description="Name of a workflow the backend has configured.")


class ImageEdit(Params):
    input_files: ClassVar = {"input_image": _IMAGES}

    prompt: Prompt = Field(description="What changes, and what stays as it is, in full English sentences.")
    input_image: InputFile
    strength: float | None = Field(
        None,
        gt=0,
        le=1,
        description="How far to move away from the input image. Not every backend knows this.",
    )
    seed: Seed = None
    steps: Steps = None
    workflow: Name | None = Field(None, description="Name of a workflow the backend has configured.")


class SpeechSynthesize(Params):
    text: str = Field(min_length=1, max_length=5000)
    language: Language = "hu"
    voice: Name | None = None
    speed: float = Field(1.0, ge=0.5, le=2.0)


class SpeechTranscribe(Params):
    input_files: ClassVar = {"input_audio": _SOUNDS}

    input_audio: InputFile
    language: Language | None = Field(None, description="Leave out to detect it.")


class MusicGenerate(Params):
    prompt: Prompt = Field(description="What to create, in several full English sentences.")
    lyrics: str = Field(
        "", max_length=4096, description="Section-tagged lyrics. Leave empty for instrumental music."
    )
    duration_s: float = Field(30, ge=1, le=300)
    seed: Seed = None


PARAMS: dict[Capability, type[Params]] = {
    Capability.IMAGE_GENERATE: ImageGenerate,
    Capability.IMAGE_EDIT: ImageEdit,
    Capability.SPEECH_SYNTHESIZE: SpeechSynthesize,
    Capability.SPEECH_TRANSCRIBE: SpeechTranscribe,
    Capability.MUSIC_GENERATE: MusicGenerate,
}


def parse_capability(value: str) -> Capability:
    try:
        return Capability(value)
    except ValueError:
        raise OrchestratorError(
            ErrorCode.INVALID_REQUEST,
            f"unknown capability {value!r}",
            details={"known": [c.value for c in Capability]},
        ) from None


def parse_params(capability: Capability, raw: Any) -> Params:
    """Validate, and settle everything random now so that the stored job can be repeated."""
    try:
        params = PARAMS[capability].model_validate(raw)
    except ValidationError as exc:
        raise OrchestratorError(
            ErrorCode.INVALID_REQUEST,
            f"invalid parameters for {capability}: {explain(exc)}",
            details={"schema": PARAMS[capability].model_json_schema()},
        ) from None
    if "seed" in type(params).model_fields and getattr(params, "seed", None) is None:
        params = params.model_copy(update={"seed": secrets.randbelow(_MAX_SEED + 1)})
    return params


def explain(error: ValidationError) -> str:
    """Pydantic's findings on one line, without echoing the rejected input."""
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or 'value'}: {item['msg']}"
        for item in error.errors(include_url=False, include_input=False, include_context=False)
    )
