"""Simulated ComfyUI replies. Only the WAV conversion uses a real program."""

import shutil
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from fakes import comfyui
from local_ai_orchestrator import loopback
from local_ai_orchestrator.aio import CancelToken
from local_ai_orchestrator.artifacts import ArtifactStore, Draft
from local_ai_orchestrator.backends.base import Availability, BackendContext, JobRun
from local_ai_orchestrator.backends.music import Music, MusicOptions, _flac_name, _music_workflow
from local_ai_orchestrator.backends.registry import create
from local_ai_orchestrator.capabilities import Capability, MusicGenerate, parse_params
from local_ai_orchestrator.cli import _parser
from local_ai_orchestrator.config import BackendConfig
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.models import Job
from local_ai_orchestrator.resources.probe import MockGpu

CAPABILITY = Capability.MUSIC_GENERATE
SONG = MusicGenerate(
    prompt='Jazz. {"class_type": "SaveImage"}', lyrics="[Verse]\nHajnal", duration_s=12.5, seed=7
)


@pytest.fixture
def backend(tmp_path):
    config = BackendConfig(name="songs", kind="music", options={"directory": tmp_path / "comfyui"})
    return create(config, BackendContext(MockGpu(), tmp_path))


@pytest.fixture
def run(tmp_path):
    staging = tmp_path / "staging" / "job"
    staging.mkdir(parents=True)
    return JobRun("job", CAPABILITY, SONG, staging, CancelToken(), lambda *_: None)


def test_music_uses_only_the_checkpoint_and_never_promises_a_real_trial(backend, monkeypatch):
    assert isinstance(backend, Music)
    assert backend.capabilities == {CAPABILITY}
    root = comfyui.install(backend.options.directory, models=["checkpoints/other.safetensors"])
    state, reason = backend.availability()
    assert state is Availability.UNAVAILABLE
    assert "models/checkpoints/ace_music_v1_flash_int8_convrot.safetensors" in reason
    assert "https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/" in reason
    (root / "models/checkpoints" / backend.options.checkpoint).touch()
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/ffmpeg")
    assert backend.availability()[0] is Availability.UNTRIED
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert backend.availability()[0] is Availability.UNAVAILABLE
    assert "ffmpeg" in backend.availability()[1]


def test_the_licence_of_the_model_is_kept():
    """A program that uses it has to name it in its help, in its documentation and in its README."""
    assert "ACE Music, https://acemusic.ai" in " ".join(_parser().format_help().split())
    for page in ("README.md", "docs/backends/music.md"):
        assert "[ACE Music](https://acemusic.ai)" in (Path(__file__).parents[2] / page).read_text()


def test_lyrics_and_duration():
    request = parse_params(CAPABILITY, {"prompt": "Jazz"})
    assert request.lyrics == "" and request.duration_s == 30 and request.seed is not None
    assert MusicGenerate(prompt="Jazz", lyrics="a" * 4096).lyrics == "a" * 4096
    for extra in ({"lyrics": "a" * 4097}, {"lyrics": 1}, {"duration_s": 301}, {"prompt": " "}):
        with pytest.raises(ValidationError):
            MusicGenerate(**({"prompt": "Jazz"} | extra))


def test_refuse_before_the_llm_is_touched(backend):
    limit = MusicGenerate(prompt="a" * 4000, lyrics="b" * 75)
    need = backend.requirements(CAPABILITY, limit)
    assert (need.vram_mib, need.ram_mib) == (13_500, 10_000)
    for change in ({"lyrics": "b" * 76}, {"prompt": ""}):
        with pytest.raises(OrchestratorError) as error:
            backend.requirements(CAPABILITY, limit.model_copy(update=change))
        assert error.value.code is ErrorCode.INVALID_REQUEST


def test_workflow():
    flow = _music_workflow(SONG, MusicOptions(checkpoint="test.safetensors"))
    assert {name: node["class_type"] for name, node in flow.items()} == {
        "model": "CheckpointLoaderSimple",
        "score": "AceMusicFlashGenerateABC",
        "music": "TextEncodeAceMusicFlash",
        "latent": "EmptyAceMusicFlashLatentAudio",
        "nothing": "ConditioningZeroOut",
        "sample": "KSampler",
        "decode": "VAEDecodeAudioTiled",
        "save": "SaveAudioAdvanced",
    }
    inputs = {name: node["inputs"] for name, node in flow.items()}
    assert inputs["model"] == {"ckpt_name": "test.safetensors"}
    song = {"clip": ["model", 1], "caption": SONG.prompt, "lyrics": SONG.lyrics, "duration": 12.5, "seed": 7}
    assert inputs["score"] == {**song, "plan_mode": {"plan_mode": "generate"}}
    assert inputs["music"] == {
        **song,
        "plan_mode": {"plan_mode": "use supplied plan"},
        "use_abc": False,
        "abc": ["score", 0],
        "plan": ["score", 1],
    }
    assert inputs["latent"] == {"seconds": ["music", 1], "batch_size": 1}
    assert inputs["nothing"] == {"conditioning": ["music", 0]}
    assert inputs["sample"] == {
        "model": ["model", 0],
        "seed": 7,
        "steps": 15,
        "cfg": 1.0,
        "denoise": 1.0,
        "sampler_name": "ab3",
        "scheduler": "simple",
        "positive": ["music", 0],
        "negative": ["nothing", 0],
        "latent_image": ["latent", 0],
    }
    assert inputs["decode"] == {
        "samples": ["sample", 0],
        "vae": ["model", 2],
        "tile_size": 32,
        "overlap": 16,
    }
    assert inputs["decode"]["overlap"] < inputs["decode"]["tile_size"], "or ComfyUI steps on by zero"
    assert inputs["save"] == {
        "audio": ["decode", 0],
        "filename_prefix": "music",
        "format": {"format": "flac"},
    }


def test_only_the_expected_files_in_history():
    assert _flac_name({"9": [None, {"files": ["music_00012.flac"]}]}) == "music_00012.flac"
    for value in (
        "../music_00001.flac",
        "/music_00001.flac",
        "audio/music_00001.flac",
        "music_00001_.flac",
        "music_1.flac",
        "music_000001.flac",
        "wrong.flac",
        "music_00001.mp3",
    ):
        assert _flac_name({"save": {"audio": [{"filename": value}]}}) is None


def simulate(monkeypatch, history):
    job = str(uuid4())
    replies = iter([{}, {job: history}])

    async def call(port, method, path, *, body=None, timeout_s):
        if method == "POST":
            assert path == "/api/prompt"
            prompt = body["prompt"]
            assert prompt["score"]["inputs"]["plan_mode"] == "generate"
            assert prompt["score"]["inputs"]["max_abc_tokens"] == 8192
            assert prompt["music"]["inputs"]["plan_mode"] == "use supplied plan"
            assert prompt["music"]["inputs"]["plan_mode.plan"] == ["score", 1]
            assert "plan" not in prompt["music"]["inputs"]
            assert prompt["save"]["inputs"]["format"] == "flac"
            return 200, {"prompt_id": job}
        assert (method, path) == ("GET", f"/api/history/{job}")
        return 200, next(replies)

    monkeypatch.setattr(loopback, "call_json", call)


async def test_failed_generation(backend, run, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/ffmpeg")
    error = {"node_type": "KSampler", "exception_type": "RuntimeError", "exception_message": "out of memory"}
    simulate(monkeypatch, {"status": {"status_str": "error", "messages": [["execution_error", error]]}})
    with pytest.raises(OrchestratorError, match="RuntimeError in KSampler") as failure:
        await backend.execute(run)
    assert failure.value.code is ErrorCode.BACKEND_OUT_OF_MEMORY


async def test_missing_converter(backend, run, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(OrchestratorError, match="ffmpeg") as failure:
        await backend.execute(run)
    assert failure.value.code is ErrorCode.BACKEND_FAILED


@pytest.mark.realtime
@pytest.mark.parametrize("target", ["music_00001.flac", "audio.wav"])
async def test_converter_never_follows_a_link(backend, run, monkeypatch, tmp_path, target):
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/ffmpeg")
    simulate(monkeypatch, {"status": {"status_str": "success"}, "outputs": {"save": ["music_00001.flac"]}})
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "music_00001.flac").touch()
    (run.staging_dir / target).symlink_to(elsewhere / "music_00001.flac")
    with pytest.raises(OrchestratorError, match="cannot safely convert"):
        await backend.execute(run)


@pytest.mark.realtime
async def test_convert_a_short_recording_and_validate_the_wav(backend, run, monkeypatch, tmp_path):
    if not (ffmpeg := shutil.which("ffmpeg")):
        pytest.skip("requires ffmpeg")
    file = {"filename": "music_00001.flac", "subfolder": "", "type": "output"}
    simulate(monkeypatch, {"status": {"status_str": "success"}, "outputs": {"17": {"audio": [file]}}})
    source = run.staging_dir / file["filename"]
    subprocess.run(
        [ffmpeg, "-v", "error", "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "-", str(source)],
        input=b"\x00\x10\x00\xf0" * 800,
        check=True,
        timeout=10,
    )
    result = await backend.execute(run)
    assert result.drafts == (Draft(run.staging_dir / "audio.wav", "audio/wav"),)
    store = ArtifactStore(tmp_path / "out", run.staging_dir.parent, max_bytes=1_000_000)
    job = Job(id=run.job_id, capability=CAPABILITY, backend="songs", params=SONG.model_dump(), simulated=True)
    (audio,) = store.check(job, result.drafts)
    assert audio.details == {"sample_rate": 48000, "channels": 2, "duration_s": 0.1}
