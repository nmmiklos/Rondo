from importlib.metadata import EntryPoint

import pytest

from local_ai_orchestrator.backends import registry as module
from local_ai_orchestrator.backends.base import Availability, BackendContext
from local_ai_orchestrator.backends.mock import MockImage
from local_ai_orchestrator.backends.registry import BackendRegistry, create
from local_ai_orchestrator.capabilities import Capability
from local_ai_orchestrator.config import BackendConfig
from local_ai_orchestrator.errors import ErrorCode, OrchestratorError
from local_ai_orchestrator.resources.probe import MockGpu


@pytest.fixture
def make(tmp_path):
    context = BackendContext(gpu=MockGpu(), log_dir=tmp_path)
    return lambda name, kind, **options: create(BackendConfig(name=name, kind=kind, options=options), context)


class RealImage(MockImage):
    kind = "real-image"
    simulated = False


class NewImage(RealImage):
    kind = "new-image"

    def availability(self):
        return Availability.UNTRIED, "nobody has seen it work"


def fails_with(code):
    return pytest.raises(OrchestratorError, check=lambda e: e.code is code)


def test_discovery_lists_everything_and_marks_what_works(make):
    r = BackendRegistry([make("img", "mock-image"), make("talk", "speech"), make("music", "music")])
    infos = {i.name: i for i in map(r.info, r)}
    assert infos["img"].availability is Availability.SIMULATED
    assert infos["talk"].availability is Availability.PLANNED
    assert "docs/backends/speech.md" in infos["talk"].reason
    assert infos["talk"].to_dict()["capabilities"] == ["speech.synthesize", "speech.transcribe"]
    assert list(r.usable()) == [Capability.IMAGE_GENERATE]


def test_planned_backends_cannot_be_used(make):
    r = BackendRegistry([make("speech", "speech")])
    with fails_with(ErrorCode.CAPABILITY_UNAVAILABLE) as error:
        r.choose(Capability.SPEECH_SYNTHESIZE)
    assert error.value.details["backends_for_it"][0]["availability"] == "planned"
    with fails_with(ErrorCode.CAPABILITY_UNAVAILABLE):
        r.choose(Capability.SPEECH_SYNTHESIZE, "speech")
    with fails_with(ErrorCode.CAPABILITY_UNAVAILABLE):
        r.get("speech").requirements(Capability.SPEECH_SYNTHESIZE, None)


def test_real_backend_comes_before_a_simulated_one(make, monkeypatch):
    monkeypatch.setitem(module.BUILT_IN, "real-image", RealImage)
    backends = [make("mock", "mock-image"), make("real", "real-image")]
    assert BackendRegistry(backends).choose(Capability.IMAGE_GENERATE).name == "real"
    assert BackendRegistry(backends).choose(Capability.IMAGE_GENERATE, "mock").name == "mock"


def test_backend_that_nobody_has_tried_comes_in_between(make, monkeypatch):
    monkeypatch.setitem(module.BUILT_IN, "real-image", RealImage)
    monkeypatch.setitem(module.BUILT_IN, "new-image", NewImage)
    backends = [make("mock", "mock-image"), make("new", "new-image"), make("real", "real-image")]
    order = BackendRegistry(backends).usable()[Capability.IMAGE_GENERATE]
    assert [backend.name for backend in order] == ["real", "new", "mock"]
    assert BackendRegistry(backends).choose(Capability.IMAGE_GENERATE, "new").name == "new"
    assert BackendRegistry(backends).info(order[1]).to_dict()["reason"] == "nobody has seen it work"


@pytest.mark.parametrize("kind", [RealImage, NewImage])
def test_dry_run_never_picks_a_real_backend(make, monkeypatch, kind):
    monkeypatch.setitem(module.BUILT_IN, "real-image", kind)
    r = BackendRegistry([make("real", "real-image")], simulated_only=True)
    assert r.info(r.get("real")).availability is Availability.UNAVAILABLE
    with fails_with(ErrorCode.CAPABILITY_UNAVAILABLE) as error:
        r.choose(Capability.IMAGE_GENERATE, "real")
    assert "dry-run" in error.value.message


def test_wrong_questions(make):
    r = BackendRegistry([make("img", "mock-image")])
    with fails_with(ErrorCode.UNKNOWN_BACKEND):
        r.choose(Capability.IMAGE_GENERATE, "nope")
    with fails_with(ErrorCode.CAPABILITY_UNAVAILABLE):
        r.choose(Capability.MUSIC_GENERATE)
    with fails_with(ErrorCode.CAPABILITY_UNAVAILABLE):
        r.choose(Capability.MUSIC_GENERATE, "img")
    with fails_with(ErrorCode.INVALID_CONFIG):
        r.register(make("img", "mock-image"))


def test_mistakes_in_the_configuration(make):
    with fails_with(ErrorCode.INVALID_CONFIG) as error:
        make("x", "no-such-kind")
    assert "mock-image" in error.value.details["known"]
    with fails_with(ErrorCode.INVALID_CONFIG) as error:
        make("x", "mock-image", vram="lots")
    assert "options of backend 'x'" in error.value.message


def test_backend_from_another_package(make, monkeypatch):
    """Nothing in the orchestrator has to change for this."""
    entry = EntryPoint("their-image", f"{__name__}:RealImage", module.ENTRY_POINT_GROUP)
    broken = EntryPoint("broken", "os:getcwd", module.ENTRY_POINT_GROUP)
    monkeypatch.setattr(
        module,
        "entry_points",
        lambda group, name=None: [e for e in (entry, broken) if name in (None, e.name)],
    )
    assert isinstance(make("x", "their-image"), RealImage)
    with fails_with(ErrorCode.INVALID_CONFIG):
        make("x", "broken")


def test_broken_adapter_does_not_hide_the_others(make, monkeypatch):
    broken, works = make("broken", "mock-image"), make("works", "mock-image")
    monkeypatch.setattr(broken, "availability", lambda: 1 / 0)
    r = BackendRegistry([broken, works])
    assert r.info(broken).availability is Availability.UNAVAILABLE
    assert "ZeroDivisionError" in r.info(broken).reason
    assert r.choose(Capability.IMAGE_GENERATE) is works
