import os
import struct
import wave
import zlib
from functools import reduce

import pytest

from local_ai_orchestrator.artifacts import ArtifactStore, Draft, check_output
from local_ai_orchestrator.backends.testdata import write_png, write_wav
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.models import Job


@pytest.fixture
def store(tmp_path):
    (tmp_path / "out/.staging").mkdir(parents=True)
    return ArtifactStore(tmp_path / "out", tmp_path / "out/.staging", max_bytes=1_000_000)


@pytest.fixture
def job():
    return Job(id="job-1", capability="image.generate", backend="b", params={"prompt": "x"}, simulated=True)


@pytest.fixture
def staging(store, job):
    return store.open_staging(job.id)


def rejected(store, job, *drafts):
    with pytest.raises(OrchestratorError) as error:
        store.check(job, drafts)
    assert error.value.code is ErrorCode.INVALID_ARTIFACT
    assert not (store.directory / job.id).exists()
    return error.value.message


def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def png(width=16, height=16, *, pixels=None, colour=2, depth=8, methods=(0, 0, 0), tail=b""):
    raw = pixels if pixels is not None else (b"\0" + b"\1" * width * 3) * height
    header = struct.pack(">IIBBBBB", width, height, depth, colour, *methods)
    parts = chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return b"\x89PNG\r\n\x1a\n" + parts + tail


def test_valid_files_are_published_together(store, job, staging):
    write_png(staging / "a.png", 64, 32, seed=1)
    write_wav(staging / "b.wav", seconds=0.5)
    (staging / "scratch.tmp").write_text("left over")
    (staging / "scratch").mkdir()
    first, second = store.check(
        job,
        (Draft(staging / "a.png", "image/png", {"width": 64}), Draft(staging / "b.wav", "audio/wav")),
    )
    assert not (store.directory / job.id).exists(), "to check is one thing, to publish another"
    store.publish(job)
    assert first.details == {"width": 64, "height": 32}
    assert second.details == {"duration_s": 0.5, "sample_rate": 22050, "channels": 1}
    target = store.directory / job.id
    assert sorted(os.listdir(target)) == ["a.png", "b.wav", "manifest.json"]
    assert first.path == str(target / "a.png")
    assert (target / "a.png").stat().st_mode & 0o777 == 0o600
    assert sorted(os.listdir(staging)) == ["scratch", "scratch.tmp"]
    store.discard(job.id)
    assert not staging.exists()


def test_leftovers_that_cannot_be_removed_do_not_cost_the_result(store, job, staging):
    """Some programs unpack read-only directories. Neither a result nor the disk may suffer from it."""
    write_png(staging / "a.png", 16, 16, seed=1)
    (staging / "cache/inside").mkdir(parents=True)
    (staging / "cache/inside/file").touch()
    (staging / "cache/link").symlink_to(store.directory, target_is_directory=True)
    store.directory.chmod(0o750)
    (staging / "cache/inside").chmod(0)
    (staging / "cache").chmod(0o500)
    store.check(job, (Draft(staging / "a.png", "image/png"),))
    store.publish(job)
    assert sorted(os.listdir(store.directory / job.id)) == ["a.png", "manifest.json"]
    staging.chmod(0o500)
    store.discard(job.id)
    assert not staging.exists()

    staging.symlink_to(store.directory, target_is_directory=True)
    store.discard(job.id)
    assert store.directory.stat().st_mode & 0o777 == 0o750, "a link is not followed"
    assert (store.directory / job.id / "a.png").exists()


def test_one_bad_file_rejects_all(store, job, staging):
    write_png(staging / "a.png", 64, 32, seed=1)
    (staging / "b.png").write_bytes(b"")
    assert "0 bytes" in rejected(store, job, *(Draft(staging / n, "image/png") for n in ("a.png", "b.png")))


SIGNATURE = b"\x89PNG\r\n\x1a\n"
BROKEN = {
    "another format": (b"GIF89a", "does not start like a PNG"),
    "cut in the last checksum": (png()[:-2], "checksum"),
    "cut before the last chunk": (png()[:-12], "ends before"),
    "cut in the pixels": (png()[:50], "longer than the file"),
    "one flipped byte": (png()[:45] + b"X" + png()[46:], "checksum"),
    "too few pixels": (png(pixels=b"\0" * 10), "pixel data is incomplete"),
    "too many pixels": (png(pixels=b"\0" * 10_000), "more pixel data"),
    "too few interlaced pixels": (png(pixels=b"\0" * 797, methods=(0, 0, 1)), "pixel data is incomplete"),
    "too many interlaced pixels": (png(pixels=b"\0" * 799, methods=(0, 0, 1)), "more pixel data"),
    "too wide": (png(width=20_000, pixels=b""), "size is not plausible"),
    "no width": (png(width=0, pixels=b""), "size is not plausible"),
    "impossible colour type": (png(colour=5), "colour type"),
    "impossible depth": (png(depth=3), "colour type"),
    "depth of another colour type": (png(colour=2, depth=4), "colour type"),
    "unknown compression": (png(methods=(1, 0, 0)), "compression"),
    "unknown filter": (png(methods=(0, 1, 0)), "compression"),
    "unknown interlacing": (png(methods=(0, 0, 2)), "compression"),
    "no header": (SIGNATURE + chunk(b"IDAT", b""), "first chunk"),
    "pixels that are not compressed": (
        SIGNATURE + chunk(b"IHDR", png()[16:29]) + chunk(b"IDAT", b"junk"),
        "not a valid",
    ),
}


@pytest.mark.parametrize(("content", "reason"), BROKEN.values(), ids=BROKEN)
def test_broken_images(store, job, staging, content, reason):
    (staging / "a.png").write_bytes(content)
    assert reason in rejected(store, job, Draft(staging / "a.png", "image/png"))


@pytest.mark.parametrize(("width", "height", "size"), [(16, 16, 768 + 30), (1, 1, 3 + 1), (5, 3, 45 + 7)])
def test_interlaced_images_have_seven_parts(store, job, staging, width, height, size):
    """``size`` is three bytes for every pixel and one for every row of every part."""
    (staging / "a.png").write_bytes(png(width, height, pixels=b"\0" * size, methods=(0, 0, 1)))
    (artifact,) = store.check(job, (Draft(staging / "a.png", "image/png"),))
    assert artifact.details == {"width": width, "height": height}


def test_decompression_bomb_is_refused_without_exploding(store, job, staging):
    """100 MB of zeros in 100 kB. It is unpacked in pieces, and only until it is too much."""
    (staging / "a.png").write_bytes(png(pixels=b"\0" * 100_000_000))
    assert "more pixel data" in rejected(store, job, Draft(staging / "a.png", "image/png"))


def test_wrong_size_is_noticed(store, job, staging):
    write_png(staging / "a.png", 64, 32, seed=1)
    message = rejected(store, job, Draft(staging / "a.png", "image/png", {"width": 1024}))
    assert "width 64, expected 1024" in message


def test_broken_sound(store, job, staging):
    path = staging / "a.wav"
    write_wav(path, seconds=0.5)
    whole = path.read_bytes()
    for missing in (1, 40, len(whole) - 1000):
        path.write_bytes(whole[:-missing])
        assert "shorter than its header" in rejected(store, job, Draft(path, "audio/wav"))
    write_wav(path, seconds=0)
    assert "no sound" in rejected(store, job, Draft(path, "audio/wav"))
    write_wav(path, seconds=0.5)
    whole = path.read_bytes()
    path.write_bytes(whole[:36] + b"LIST" + struct.pack("<I", 100_000) + whole[36:])
    assert "longer than the file" in rejected(store, job, Draft(path, "audio/wav"))
    path.write_bytes(b"RIFF....")
    assert "not a valid" in rejected(store, job, Draft(path, "audio/wav"))


@pytest.mark.parametrize(("left", "right"), [(0, 0), (1, 1), (-32768, -32768), (5, -5)])
def test_a_recording_in_which_nothing_can_be_heard(store, job, staging, left, right):
    """Silence, and what becomes of broken numbers. A single other value makes a recording of it."""
    path = staging / "a.wav"

    def record(samples):
        with wave.open(str(path), "wb") as audio:
            audio.setparams((2, 2, 48_000, 0, "NONE", ""))
            audio.writeframes(samples)

    samples = struct.pack("<hh", left, right) * 100_000
    record(samples)
    assert "silent" in rejected(store, job, Draft(path, "audio/wav"))
    record(samples[:-2] + b"\x07\x00")
    (artifact,) = store.check(job, (Draft(path, "audio/wav"),))
    assert artifact.details == {"duration_s": 2.083, "sample_rate": 48_000, "channels": 2}


def test_only_regular_files_from_the_staging_directory(store, job, staging, tmp_path):
    outside = tmp_path / "private.png"
    write_png(outside, 16, 16, seed=1)
    (staging / "link.png").symlink_to(outside)
    os.mkfifo(staging / "pipe.png")
    (staging / "directory.png").mkdir()
    (staging / "sub").mkdir()
    write_png(staging / "sub/a.png", 16, 16, seed=1)

    assert "not in the staging directory" in rejected(store, job, Draft(outside, "image/png"))
    assert "not in the staging directory" in rejected(store, job, Draft(staging / "sub/a.png", "image/png"))
    assert "cannot be opened" in rejected(store, job, Draft(staging / "link.png", "image/png"))
    assert "cannot be opened" in rejected(store, job, Draft(staging / "missing.png", "image/png"))
    for name in ("pipe.png", "directory.png"):
        assert "not a regular file" in rejected(store, job, Draft(staging / name, "image/png"))


def test_limits_and_names(store, job, staging):
    write_png(staging / "a.png", 16, 16, seed=1)
    (staging / "big.png").write_bytes(b"x" * 1_000_001)
    (staging / "a.exe").write_bytes(png())
    assert "1000001 bytes" in rejected(store, job, Draft(staging / "big.png", "image/png"))
    assert "no validator" in rejected(store, job, Draft(staging / "a.exe", "application/x-executable"))
    assert "something.png" in rejected(store, job, Draft(staging / "a.exe", "image/png"))
    undecodable = staging / "caf\udce9.png"
    write_png(undecodable, 16, 16, seed=1)
    assert "something.png" in rejected(store, job, Draft(undecodable, "image/png"))
    twice = Draft(staging / "a.png", "image/png")
    assert "twice" in rejected(store, job, twice, twice)


def test_name_that_is_needed_here(store, job, staging):
    write_png(staging / "a.png", 16, 16, seed=1)
    (staging / ".accepted").mkdir()
    assert "not a name for a backend" in rejected(store, job, Draft(staging / "a.png", "image/png"))


def test_nothing_to_publish_is_no_mistake(store, job, staging):
    """The conductor decides whether an output without files is one."""
    assert store.check(job, ()) == []


@pytest.mark.parametrize(
    ("output", "words"),
    [
        ({"text": {1, 2}}, "not JSON"),
        ({"score": float("nan")}, "not JSON"),
        ({"text": "half a character: \ud83d"}, "not JSON"),
        ({"text": "x" * 2_000_000}, "should be a file"),
        (["Jó reggelt!"], "not an object"),
        ({"tree": reduce(lambda inside, _: [inside], range(220), 0)}, "nested"),
        ({"tree": reduce(lambda inside, _: [inside], range(100_000), 0)}, "not JSON"),
    ],
)
def test_output_that_is_not_a_file_has_to_be_small_json(output, words):
    good = check_output({"text": "Jó reggelt!", "segments": ({"from": 0.5},), 1: None})
    assert good == {"text": "Jó reggelt!", "segments": [{"from": 0.5}], "1": None}, "as it is stored"
    with pytest.raises(OrchestratorError, match=words) as error:
        check_output(output)
    assert error.value.code is ErrorCode.INVALID_ARTIFACT
