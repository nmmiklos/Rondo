"""Files a job may read: which ones, and what a backend gets to see of them."""

import io
import os

import pytest

from local_ai_orchestrator import inputs
from local_ai_orchestrator.capabilities import Capability, parse_params
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.inputs import InputFiles


def transcribe(path):
    return parse_params(Capability.SPEECH_TRANSCRIBE, {"input_audio": str(path)})


@pytest.fixture
def allowed(tmp_path):
    (tmp_path / "allowed").mkdir()
    (tmp_path / "allowed/good.wav").write_text("sound")
    (tmp_path / "secret.wav").write_text("secret")
    return tmp_path / "allowed"


def refused(files, path):
    with pytest.raises(OrchestratorError) as error:
        files.check(transcribe(path))
    assert error.value.code is ErrorCode.INVALID_REQUEST
    return error.value.message


def test_only_files_in_an_allowed_directory(allowed):
    files = InputFiles((allowed,), 100)
    (allowed / "link.wav").symlink_to(allowed.parent / "secret.wav")
    (allowed / "directory.wav").mkdir()
    files.check(transcribe(allowed / "good.wav"))
    for path in (allowed.parent / "secret.wav", allowed / "link.wav", allowed / "../secret.wav"):
        assert "outside" in refused(files, path)
    for path in (allowed / "missing.wav", allowed / "directory.wav", "good.wav", f"{allowed}/a\0.wav"):
        assert "existing file" in refused(files, path)


def test_hidden_files_stay_hidden(allowed):
    """In a home directory these are keys and settings, and next to the results other jobs."""
    (allowed / ".staging").mkdir()
    for hidden in (allowed / ".staging/a.wav", allowed / ".a.wav"):
        hidden.write_text("x")
        assert "hidden" in refused(InputFiles((allowed,), 100), hidden)


def test_only_kinds_of_files_that_make_sense(allowed):
    """The manifest next to a result contains the prompt."""
    files = InputFiles((allowed,), 100)
    (allowed / "manifest.json").write_text("{}")
    (allowed / "disguise.wav").symlink_to(allowed / "manifest.json")
    for path in (allowed / "manifest.json", allowed / "disguise.wav"):
        assert ".wav" in refused(files, path)
    (allowed / "LOUD.WAV").write_text("x")
    files.check(transcribe(allowed / "LOUD.WAV"))


@pytest.mark.parametrize(
    ("content", "is_one"),
    [
        (b"\x89PNG\r\n\x1a\n....", True),
        (b"\xff\xd8\xff\xe0....", True),
        (b"RIFF\n\0\0\0WEBPVP8 ", True),
        (b"RIFF\n\0\0\0WAVEfmt ", False),
        (b"<svg xmlns=", False),
        (b"", False),
    ],
)
def test_picture_has_to_be_one(tmp_path, content, is_one):
    """The LLM would be sent away for nothing. The kind of picture may differ from the name."""
    (tmp_path / "a.png").write_bytes(content)
    asked = parse_params(Capability.IMAGE_EDIT, {"prompt": "x", "input_image": str(tmp_path / "a.png")})
    files = InputFiles((tmp_path,), 100)
    if is_one:
        (tmp_path / "copies").mkdir()
        assert files.copy(asked, tmp_path / "copies").input_image.read_bytes() == content
        return
    with pytest.raises(OrchestratorError, match="something else") as error:
        files.check(asked)
    assert error.value.code is ErrorCode.INVALID_REQUEST


def test_files_that_are_too_large_or_cannot_be_read(allowed, monkeypatch):
    assert "larger" in refused(InputFiles((allowed,), 4), allowed / "good.wav")

    def no(*_):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("local_ai_orchestrator.inputs.os.open", no)
    assert "Permission denied" in refused(InputFiles((allowed,), 100), allowed / "good.wav")


def test_file_that_is_exchanged_between_the_check_and_the_opening(allowed, monkeypatch):
    for directory, content in ((allowed / "sub", "sound"), (allowed.parent / "outside", "secret")):
        directory.mkdir()
        (directory / "a.wav").write_text(content)
    really_open = os.open

    def exchange_and_open(path, *how):
        (allowed / "sub").rename(allowed / "before")
        (allowed / "sub").symlink_to(allowed.parent / "outside")
        return really_open(path, *how)

    monkeypatch.setattr("local_ai_orchestrator.inputs.os.open", exchange_and_open)
    assert "replaced" in refused(InputFiles((allowed,), 100), allowed / "sub/a.wav")


def test_backend_gets_a_private_copy(tmp_path, allowed):
    asked = transcribe(allowed / "good.wav")
    given = InputFiles((allowed,), 100).copy(asked, tmp_path)
    assert given.input_audio == tmp_path / "input_audio.wav"
    assert given.input_audio.read_text() == "sound"
    assert asked.input_audio == allowed / "good.wav"


def test_copy_of_a_file_that_grows_comes_to_an_end(tmp_path, allowed, monkeypatch):
    class Growing(io.FileIO):
        def read(self, size):
            with (allowed / "good.wav").open("a") as writer:
                writer.write("more")
            return super().read(size)

    monkeypatch.setattr(inputs, "_CHUNK", 2)
    monkeypatch.setattr(InputFiles, "_open", lambda *_: Growing(allowed / "good.wav"))
    given = InputFiles((allowed,), 100).copy(transcribe(allowed / "good.wav"), tmp_path)
    assert given.input_audio.read_text() == "sound"


def test_what_was_opened_is_what_counts(allowed, monkeypatch):
    """Here it is a pipe, which looked like a file a moment before."""
    os.mkfifo(allowed / "pipe.wav")
    monkeypatch.setattr("pathlib.Path.is_file", lambda _: True)
    assert "replaced" in refused(InputFiles((allowed,), 100), allowed / "pipe.wav")
