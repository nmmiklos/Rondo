"""Whole jobs of the music backend, against stand-ins for ComfyUI and ffmpeg that are real processes."""

import asyncio
import json
import os
from pathlib import Path

import pytest

from fakes import comfyui, ffmpeg
from local_ai_orchestrator.backends.process import SupervisedProcess, owned_processes
from local_ai_orchestrator.errors import ErrorCode
from local_ai_orchestrator.models import JobState, LlmState

pytestmark = pytest.mark.realtime
SONG = {"prompt": "Folk with Hungarian-language vocals", "lyrics": "[Verse]\nHajnal", "duration_s": 20}


@pytest.fixture
def studio(world, tmp_path, monkeypatch):
    """A world with this backend and nothing else: ``w = await studio("crashes", converter="fails")``."""

    async def open_studio(behaviour="works", converter="works", **config):
        root = comfyui.install(tmp_path / "comfyui", behaviour, comfyui.MUSIC_MODELS)
        programs = ffmpeg.install(tmp_path / "bin", converter)
        monkeypatch.setenv("PATH", f"{programs}:{os.environ['PATH']}")
        backend = {"name": "music", "kind": "music", "options": {"directory": str(root)}}
        return await world(backends=[backend], mode="live", **config)

    return open_studio


async def test_a_new_song(studio, tmp_path):
    w = await studio()
    job = await w.run("music.generate", SONG)
    assert (job.state, job.llm, job.warnings) == (JobState.SUCCEEDED, LlmState.RESTORED, [])
    (song,) = job.artifacts
    assert song.path == str(w.o.paths.artifact_dir / job.id / "audio.wav")
    assert song.details["duration_s"] == 1
    assert {file.name for file in Path(song.path).parent.iterdir()} == {"audio.wav", "manifest.json"}
    received = json.loads((tmp_path / "comfyui/app/received.json").read_text())
    assert received["workflow"]["music"]["inputs"]["lyrics"] == SONG["lyrics"]
    assert not [a for a in received["argv"] if "Folk" in a or "Hajnal" in a]
    assert owned_processes(job.id) == []
    w.assert_as_before()


@pytest.mark.parametrize(
    ("behaviour", "converter", "code", "said"),
    [
        ("runs out of memory", "works", ErrorCode.BACKEND_OUT_OF_MEMORY, "Tried to allocate"),
        ("crashes", "works", ErrorCode.BACKEND_CRASHED, "killed by signal 11"),
        ("crashes afterwards", "hangs", ErrorCode.BACKEND_CRASHED, "killed by signal 11"),
        ("works", "fails", ErrorCode.BACKEND_FAILED, "Invalid data found"),
        ("plays nothing", "works", ErrorCode.INVALID_ARTIFACT, "silent"),
    ],
)
async def test_what_can_go_wrong(studio, behaviour, converter, code, said):
    w = await studio(behaviour, converter)
    job = await w.run("music.generate", SONG)
    assert (job.state, job.llm, job.warnings, job.artifacts) == (JobState.FAILED, LlmState.RESTORED, [], [])
    assert job.error["code"] == code
    assert said in json.dumps(job.error)
    assert owned_processes(job.id) == []
    w.assert_as_before()


@pytest.mark.parametrize("how", ["cancelled", "time is up", "the orchestrator stops"])
@pytest.mark.parametrize(
    ("behaviour", "converter", "programs"),
    [("hangs", "works", 1), ("works", "hangs", 2), ("is deaf", "is deaf", 2)],
    ids=["generation", "conversion", "conversion, and nobody listens"],
)
async def test_ended_in_the_middle(studio, tmp_path, monkeypatch, behaviour, converter, programs, how):
    stop = SupervisedProcess.stop
    monkeypatch.setattr(SupervisedProcess, "stop", lambda self: stop(self, grace_s=0.5))  # not 10 s
    w = await studio(behaviour, converter, timeouts={"job_s": 3 if how == "time is up" else 60})
    job = w.submit("music.generate", SONG)
    converted = w.o.paths.staging_dir / job.id / "audio.wav"
    async with asyncio.timeout(20):
        while not (converted if programs == 2 else tmp_path / "comfyui/app/received.json").exists():
            await asyncio.sleep(0.02)
    running = owned_processes(job.id)
    assert len(running) == programs, "ComfyUI, and then ffmpeg as well"

    if how == "cancelled":
        w.o.scheduler.cancel(job.id)
    if how == "the orchestrator stops":
        assert await w.o.close()
    else:
        await w.finish(job)
    code = ErrorCode.JOB_TIMEOUT if how == "time is up" else ErrorCode.CANCELLED
    assert (job.error["code"], job.llm, job.artifacts) == (code, LlmState.RESTORED, [])
    assert job.warnings == [], "the backend has ended them itself"
    assert [pid for pid in running if Path(f"/proc/{pid}").exists()] == [], "and nobody has to fetch them"
    w.assert_as_before()
